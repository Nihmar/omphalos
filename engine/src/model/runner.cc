// Runner: load (upload + repack), buffers, KV cache and states, weight
// resolution, the f16 staging path, diagnostics.
#include "model/runner.hh"
#include "model/sampler.hh"

#include "format/repack.hh"
#include "kernels/attn.hh"
#include "kernels/dequant.hh"
#include "kernels/elementwise.hh"
#include "kernels/gdn.hh"
#include "kernels/gemv.hh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace omph::model {

Runner::Runner(const std::string & path, const int64_t max_tokens, const bool use_gemv,
                const omph::runtime::EnvOptions & env, const bool last_logits_only,
                const int64_t kv_capacity, const bool mtp, const std::string & dflash)
    : env_(env), file_(path), h_(read_hparams(file_)), use_gemv_(use_gemv), mtp_(mtp) {
    if (!file_.omph()) {
        throw std::runtime_error(path + " is not an .omph file: convert the GGUF with omph-convert (#178)");
    }
    if (!dflash.empty()) {  // the DFlash2 drafter (#245): its tensors join the weight image
        dft_file_ = std::make_unique<omph::gguf::File>(dflash);
        if (!dft_file_->omph()) {
            throw std::runtime_error(dflash + " is not an .omph file: convert the drafter GGUF with omph-convert");
        }
    }
    // OMPH_TEST_FA_ABL: the prefill attention's phases ablated (#191, #422)
    omph::kernels::attention_set_ablation(env_.test_fa_abl);
    omph::kernels::attention_set_fa_rt1(env_.fa_rt1);
    timer_stage_.enable(env_.phases);
    timer_gemm_.enable(env_.phases);
    timer_gemv_.enable(env_.phases);
    timer_block_.enable(env_.phases);
    if (const int w = omph::kernels::kernel_wave_size(); w != 32) {
        throw std::runtime_error("kernels built for wave size " + std::to_string(w) +
                                 "; they need wave32");
    }
    const int64_t ne = h_.n_embd;
    const int64_t T = max_tokens;
    max_tokens_ = max_tokens;
    const int64_t ssm_q = h_.ssm_n_kh * h_.ssm_s;              // 2048
    const int64_t ssm_v = h_.ssm_n_vh * (h_.ssm_inner / h_.ssm_n_vh);  // 6144
    const int64_t attn_q = h_.n_head * h_.head_dim;            // 6144
    const int64_t attn_kv = h_.n_head_kv * h_.head_dim;        // 1024
    const int64_t ssm_channels = ssm_q * 2 + ssm_v;            // 10240 (gdn qkv)
    const int64_t attn_fused = h_.n_head * 2 * h_.head_dim;    // 12288 (q | gate)
    const int64_t fused = std::max(ssm_channels, attn_fused);

    // The weights come from the .omph file (#178) already in the layouts the
    // kernels read (omph-convert repacked and verified them): one copy of each
    // tensor goes up as it is stored. The token embedding is a row gather, not
    // a matmul: it stays in pinned host memory and the dequant kernel reads
    // the one row a token needs (10 KB at IQ2_S) over PCIe, which keeps 388 MiB
    // out of VRAM (#92).
    {
        struct Place {
            const omph::gguf::File * f;
            const omph::gguf::TensorInfo * t;
            std::string name;
            size_t off;
            bool host = false;
            size_t src = 0;  // the bytes of the tensor it holds (len 0: all of them)
            size_t len = 0;
            // or these experts' slices of pe bytes each, back to back (#512)
            std::vector<int> experts;
            size_t pe = 0;
        };
        std::vector<Place> places;
        std::vector<std::pair<const omph::gguf::File *, const omph::gguf::TensorInfo *>> all;
        for (const omph::gguf::TensorInfo & t : file_.tensors()) {
            all.emplace_back(&file_, &t);
        }
        if (dft_file_ != nullptr) {
            for (const omph::gguf::TensorInfo & t : dft_file_->tensors()) {
                all.emplace_back(dft_file_.get(), &t);
            }
        }
        // Which tensors are a routed expert, and its layer (#495)
        const auto is_expert = [](const std::string & n) {
            return n.find(".ffn_gate_exps.") != std::string::npos ||
                   n.find(".ffn_up_exps.") != std::string::npos ||
                   n.find(".ffn_down_exps.") != std::string::npos;
        };
        const auto aligned = [](const uint64_t bytes) { return ((size_t) bytes + 255) & ~(size_t) 255; };
        // qwen4exp's per-layer embedding table: 10.7 GiB read a few rows at a
        // time, never part of the weight image (#573).
        const auto is_ple_table = [](const std::string & n) {
            return n == "per_layer_token_embd.weight";
        };
        // The residency plan: a MoE model whose experts do not fit keeps a
        // prefix of them in pinned host memory the kernels read over PCIe
        // (#495). OMPH_MOE_HOST_MIB sets the budget; the default is what it
        // takes to fit the card, leaving a margin for the KV, the activations
        // and the runtime's own allocations.
        int64_t host_budget = 0;
        if (h_.moe() && env_.moe_host_mib != 0) {
            int64_t total_bytes = 0;
            int64_t expert_bytes = 0;
            for (const auto & [f, tp] : all) {
                if (f != &file_ || !in_stack(tp->name) || is_ple_table(tp->name)) {
                    continue;
                }
                total_bytes += (int64_t) aligned(tp->stored);
                if (is_expert(tp->name)) {
                    expert_bytes += (int64_t) aligned(tp->stored);
                }
            }
            if (env_.moe_host_mib > 0) {
                host_budget = (int64_t) env_.moe_host_mib << 20;
            } else {
                // the HIP context does not exist yet: without this hipMemGetInfo
                // fails and reports zero free (which would place *every* expert
                // in host memory)
                (void) hipSetDevice(0);
                size_t free_vram = 0;
                size_t total_vram = 0;
                if (hipMemGetInfo(&free_vram, &total_vram) != hipSuccess || free_vram == 0) {
                    throw std::runtime_error(
                        "cannot read the free VRAM for the expert placement: set OMPH_MOE_HOST_MIB");
                }
                const int64_t margin = 768 << 20;
                // The context-sized allocations that follow the weights: the
                // quantized KV of every attention layer (each in its own K
                // format), the MTP block's cache and the attention's work
                // buffer, at the configured context (#516: a 160k --ctx ran
                // out of VRAM at load, the margin alone covers ~8k rows)
                int64_t ctx_bytes = 0;
                {
                    const int64_t kvcap = kv_capacity > 0 ? kv_capacity : T;
                    const int64_t attn_kv = h_.n_head_kv * h_.head_dim;
                    const int64_t sc_row = h_.n_head_kv * (h_.head_dim / 32) * 2;
                    int64_t n_kv = 0;
                    for (int64_t il = 0; il < h_.n_layer; ++il) {
                        if (file_.tensor("blk." + std::to_string(il) + ".attn_q.weight") == nullptr) {
                            continue;
                        }
                        const bool k4 = env_.kv_k4 || (n_kv < 64 && ((env_.kv_k4_layers >> n_kv) & 1));
                        if (env_.kv_f32) {
                            ctx_bytes += kvcap * attn_kv * 8;
                        } else if (!env_.kv_host) {
                            ctx_bytes += kvcap * (attn_kv / (k4 ? 2 : 1) + sc_row + attn_kv / 2 + sc_row);
                        }
                        ++n_kv;
                    }
                    if (mtp) {
                        const bool win = env_.mtp_window > 0 && kMtpSink + 2 * env_.mtp_window < kvcap;
                        const int64_t mtp_cap = win ? kMtpSink + 2 * std::max<int64_t>(env_.mtp_window, T) : kvcap;
                        ctx_bytes += mtp_cap * (attn_kv + sc_row + attn_kv / 2 + sc_row);
                    }
                    ctx_bytes += (int64_t) omph::kernels::attention_gqa_work_bytes(
                        T, h_.n_head, h_.n_head_kv, h_.head_dim, kvcap, omph::kernels::attention_key_chunk(kvcap));
                if (h_.qwen4()) {
                    // QSA (#573): the pooled keys of every full-attention
                    // layer, the per-call raw keys / queries / scores and the
                    // selection masks.
                    int64_t n_qsa = 0;
                    for (int64_t il = 0; il < h_.n_layer; ++il) {
                        if (h_.compress_ratio.size() > (size_t) il && h_.compress_ratio[(size_t) il] > 0) {
                            ++n_qsa;
                        }
                    }
                    const int64_t blocks = (kvcap + 3) / 4 + 1;
                    const int64_t words = (blocks + 63) / 64;
                    ctx_bytes += n_qsa * blocks * 128 * 2 + n_qsa * (T + 3) * 128 * 4 +
                                 T * h_.indexer_n_head * 128 * 4 + std::min(T, kQsaGroup) * blocks * 4 +
                                 (T + (T + 15) / 16) * words * 8;
                }
                }
                // The chunk-sized allocations past a 512 chunk, which the margin
                // was measured with (#525: --chunk 2048 at 160k filled the card
                // and the driver evicted 14 GB to GTT): the same expressions as
                // the allocations below - the activations, the FFN and MoE
                // buffers, the MTP h rows, the delta-net's prefill scratch and
                // the chunked head's f32 logits (tmp_logits_, on first use)
                int64_t act_bytes = 0;
                if (T > 512) {
                    const int64_t topk = h_.n_expert_used;
                    const int64_t ffn_n = std::max(std::max(h_.n_ff, std::max(std::max(h_.n_ff_exp, h_.n_ff_shexp),
                                                                              h_.ssm_inner)),
                                                   topk * h_.n_ff_exp);
                    // a last-row head with a GEMV never takes head_chunked (#578)
                    const omph::gguf::TensorInfo * head = file_.tensor("output.weight");
                    const bool rows_head = use_gemv && last_logits_only && head != nullptr && has_gemv_type(head->type);
                    const int64_t streams = h_.qwen4() ? h_.hc : 1;  // of x_ and the MTP h rows
                    const int64_t mtp_rows = mtp ? streams * ne * 4 : 0;
                    // the experts' output rows, which the attention and the delta-net
                    // borrow when theirs fit (#578)
                    const int64_t rows = topk * ne * 4;
                    const int64_t attn_own = 2 * (attn_q + attn_kv) * 4 <= rows ? 0 : 2 * (attn_q + attn_kv) * 4;
                    const int64_t per_token = (3 + streams) * ne * 4 + 2 * ne * 2 + fused * 4 + ssm_v * 4 + attn_own +
                                              ffn_n * (4 + 4 + 2) + 2 * rows + topk * 12 + h_.n_expert * 4 +
                                              (h_.n_layer + 1) * topk * 4 + mtp_rows +
                                              (rows_head ? 0 : std::min<int64_t>(h_.n_vocab, 32768) * 4);
                    act_bytes = per_token * (T - 512);
                    if (h_.ssm_n_vh > 0) {
                        for (const int64_t gdn : {omph::kernels::gdn_work_floats(T, h_.ssm_n_vh, h_.ssm_n_kh) * 4,
                                                  omph::kernels::gdn_wy_floats(T, h_.ssm_n_vh, h_.ssm_n_kh) * 4}) {
                            act_bytes += gdn <= rows * T ? 0 : gdn / T * (T - 512);
                        }
                    }
                }
                if (env_.timing) {
                    std::fprintf(stderr, "expert budget: margin %lld + context %lld + chunk %lld MiB\n",
                                 (long long) (margin >> 20), (long long) (ctx_bytes >> 20),
                                 (long long) (act_bytes >> 20));
                }
                host_budget = std::max<int64_t>(0, total_bytes + margin + ctx_bytes + act_bytes - (int64_t) free_vram);
            }
            host_budget = std::min(host_budget, expert_bytes);
            // The expert cache (#512): every MoE layer keeps the same number of
            // experts (CAP) in VRAM slots - the budget's share of one expert of
            // every expert tensor - and pinned host copies of the experts from
            // R = CAP - kMoeCacheSlots up. Experts below R never move; the
            // slots R..CAP-1 hold the recently used ones of the rest.
            if (host_budget > 0) {
                int64_t per_set = 0;
                for (const auto & [f, tp] : all) {
                    if (f == &file_ && in_stack(tp->name) && is_expert(tp->name)) {
                        per_set += (int64_t) (tp->stored / (uint64_t) h_.n_expert);
                    }
                }
                moe_cap_ = std::clamp<int64_t>((expert_bytes - host_budget) / per_set, 0, h_.n_expert);
                moe_fixed_ = std::max<int64_t>(0, moe_cap_ - kMoeCacheSlots);
                moe_load_counts(path + ".experts");
            }
        }
        const bool cached = moe_cap_ < h_.n_expert;
        int64_t host_used = 0;
        size_t dev_total = 0;
        size_t host_total = 0;
        for (const auto & [f, tp] : all) {
            const omph::gguf::TensorInfo & t = *tp;
            const std::string name = f == &file_ ? t.name : "dflash." + t.name;
            if (f == &file_ && !in_stack(t.name)) {
                continue;
            }
            if (f == &file_ && t.name == "token_embd.weight") {
                if (t.layout != omph::gguf::kLayoutGguf) {
                    throw std::runtime_error("token_embd.weight is not stored in the GGUF layout");
                }
                embd_host_ = mem_.host((size_t) t.nbytes, "cannot allocate the host embedding");
                file_.read_data(t, 0, embd_host_, (size_t) t.nbytes, true);
                continue;
            }
            if (f == &file_ && is_ple_table(t.name)) {
                // read on demand (see ple_gather): its row bytes are the GGUF's
                if (t.layout != omph::gguf::kLayoutGguf || t.ne.size() != 2) {
                    throw std::runtime_error("per_layer_token_embd.weight is not a 2-D GGUF tensor");
                }
                ple_tb_ = &t;
                ple_type_ = t.type;
                ple_row_bytes_ = (int64_t) (t.nbytes / t.ne[1]);
                file_.advise_random(t);
                continue;
            }
            if (t.layout == omph::gguf::kLayoutGguf && (t.type == 2 || t.type == 8 || t.type == 11 || t.type == 13)) {
                // Q4_0 / Q3_K (and Q8_0 / Q5_K whose rows are not a multiple
                // of 16, #563) keep the GGUF blocks and their GEMV reads them
                // as they are (#492, #541)
                GemvEntry e;
                e.bytes = (size_t) t.nbytes;
                e.rows = omph::format::quant_rows(t.type, (int64_t) t.ne[0], t.nbytes);
                e.k = (int64_t) t.ne[0];
                e.type = t.type;
                e.gguf = true;
                if (e.rows <= 0) {
                    throw std::runtime_error(name + ": cannot count the rows of " + name);
                }
                gems_[name] = e;
            } else if (t.layout != omph::gguf::kLayoutGguf) {
                // the engine's layout of the type (format/repack.hh): IQ3_S tiles, else the repack
                const int64_t k = (int64_t) t.ne[0];
                // the same row count omph-convert computed (#346: ne[1] alone
                // missed the higher dimensions of a 3-D quantized tensor)
                const int64_t rows = omph::format::quant_rows(t.type, k, t.nbytes);
                if (rows == 0 || t.layout != omph::format::engine_layout(t.type, rows) ||
                    t.stored != (uint64_t) omph::format::engine_layout_bytes(t.type, rows, k)) {
                    throw std::runtime_error(name + ": not in this engine's layout (reconvert with omph-convert)");
                }
                GemvEntry e;
                e.bytes = (size_t) t.stored;
                e.rows = rows;
                e.k = (int64_t) t.ne[0];
                e.type = t.type;
                gems_[name] = e;
            }
            if (cached && f == &file_ && is_expert(name)) {
                // the layer's order (the most chosen first, #512): its first
                // CAP in the device pool, from the fixed count on in pinned memory
                const std::vector<int> & order = moe_order(std::stoi(name.substr(4)));
                const size_t pe = (size_t) (t.stored / (uint64_t) h_.n_expert);
                Place dev{f, &t, name, dev_total, false, 0, 0, {}, 0};
                dev.experts.assign(order.begin(), order.begin() + moe_cap_);
                dev.pe = pe;
                Place host{f, &t, name, host_total, true, 0, 0, {}, 0};
                host.experts.assign(order.begin() + moe_fixed_, order.end());
                host.pe = pe;
                dev_total += aligned(dev.experts.size() * pe);
                host_total += aligned(host.experts.size() * pe);
                places.push_back(std::move(dev));
                places.push_back(std::move(host));
                continue;
            }
            const bool host = !cached && f == &file_ && is_expert(name) && host_used < host_budget;
            const size_t bytes = aligned(t.stored);
            Place pl{f, &t, name, host ? host_total : dev_total, host, 0, 0, {}, 0};
            if (host) {
                host_total += bytes;
                host_used += (int64_t) bytes;
            } else {
                dev_total += bytes;
            }
            places.push_back(pl);
        }
        if (dev_total > 0) {
            char what[192];
            std::snprintf(what, sizeof what, "cannot allocate the weight image of %.2f GiB%s",
                          (double) dev_total / 1073741824.0,
                          h_.moe() ? " (raise OMPH_MOE_HOST_MIB)" : "");
            dev_weights_ = mem_.device(dev_total, what);
        }
        if (host_total > 0) {
            host_weights_ = mem_.host(host_total, "cannot allocate the host weight image");
            host_weight_bytes_ = host_total;
        }
        // The device uploads go through a pinned bounce buffer: a hipMemcpy
        // from the mapping itself has the runtime register those pages with
        // the driver, which keeps them resident (and re-faults them after
        // release_data) - 15 GiB of the second model's file stayed mapped (#512)
        // (two of them: the memcpy of one chunk overlaps the DMA of the last)
        constexpr size_t kBounce = 64 << 20;
        void * bounce[2] = {};
        hipEvent_t done[2] = {};
        const auto release = [&]() {
            (void) hipStreamSynchronize(hipStreamPerThread);
            for (int i = 0; i < 2; ++i) {
                if (bounce[i] != nullptr) {
                    (void) hipHostFree(bounce[i]);
                }
                if (done[i] != nullptr) {
                    (void) hipEventDestroy(done[i]);
                }
            }
        };
        for (int i = 0; dev_total > 0 && i < 2; ++i) {
            if (hipHostMalloc(&bounce[i], kBounce) != hipSuccess ||
                hipEventCreateWithFlags(&done[i], hipEventDisableTiming) != hipSuccess) {
                release();
                throw std::runtime_error("cannot allocate the upload buffers");
            }
        }
        // bytes [from, from + n) of what a place holds, into dst: read from
        // the file, not the mapping (#558), so the load's RSS is what it
        // copies into and the file's pages stay reclaimable page cache
        const auto read = [](const Place & p, uint8_t * dst, size_t from, size_t n) {
            if (p.experts.empty()) {
                p.f->read_data(*p.t, p.src + from, dst, n, true);
                return;
            }
            while (n > 0) {
                const size_t o = from % p.pe;
                const size_t m = std::min(n, p.pe - o);
                p.f->read_data(*p.t, (size_t) p.experts[from / p.pe] * p.pe + o, dst, m, true);
                dst += m;
                from += m;
                n -= m;
            }
        };
        int turn = 0;
        for (const Place & p : places) {
            uint8_t * base = p.host ? static_cast<uint8_t *>(host_weights_)
                                    : static_cast<uint8_t *>(dev_weights_);
            const size_t len = !p.experts.empty() ? p.experts.size() * p.pe
                               : p.len > 0      ? p.len
                                                : (size_t) p.t->stored;
            if (p.host) {
                read(p, base + p.off, 0, len);
            } else {
                for (size_t at = 0; at < len; at += kBounce, turn ^= 1) {
                    const size_t n = std::min(kBounce, len - at);
                    if (hipEventSynchronize(done[turn]) != hipSuccess) {
                        release();
                        throw std::runtime_error("cannot upload " + p.name);
                    }
                    read(p, static_cast<uint8_t *>(bounce[turn]), at, n);
                    if (hipMemcpyAsync(base + p.off + at, bounce[turn], n, hipMemcpyHostToDevice,
                                       hipStreamPerThread) != hipSuccess ||
                        hipEventRecord(done[turn], hipStreamPerThread) != hipSuccess) {
                        release();
                        throw std::runtime_error("cannot upload " + p.name);
                    }
                }
            }
            // a cached expert tensor (#512): the pool is the tensor's pointer
            (cached && p.host && is_expert(p.name) ? expert_host_ : weight_ptr_)[p.name] = base + p.off;
        }
        release();
        if (env_.timing && host_total > 0) {
            std::fprintf(stderr, "weights: %.2f GiB device, %.2f GiB host-mapped (OMPH_MOE_HOST_MIB=%lld)\n",
                         (double) dev_total / 1073741824.0, (double) host_total / 1073741824.0,
                         (long long) env_.moe_host_mib);
            if (cached) {
                std::fprintf(stderr, "expert cache: %lld of %lld experts per layer in VRAM, %lld fixed (#512)\n",
                             (long long) moe_cap_, (long long) h_.n_expert, (long long) moe_fixed_);
            }
        }
    }

    resolve_layers();
    if (h_.moe()) {
        moe_router_f16();
        moe_tables();
    }
    if (dft_file_ != nullptr) {
        dflash_load();
    }
    // the weights are all uploaded: the mapping is only the metadata's now
    file_.release_data();
    if (dft_file_ != nullptr) {
        dft_file_->release_data();
    }

    // The f16 staging scratch holds the slice of rows of one weight that a
    // GEMM is about to read (it is reset for every slice: the dequant and the
    // GEMM run in stream order), at most ~OMPH_STAGE_MIB (M8; it held a whole
    // layer, ~770 MiB, #93). A --gemv runner only needs it for long
    // multi-token runs (prefill chunks), so it allocates it on first use.
    size_t scratch_bytes = 1 << 20;
    const auto account = [&](const omph::gguf::File & f, const bool drafter) {
        for (const omph::gguf::TensorInfo & t : f.tensors()) {
            if (t.ne.size() < 2 || t.type == 0) {
                continue;  // f32 vectors, embedding / head
            }
            if (!drafter && (t.name.rfind("blk.", 0) != 0 || !in_stack(t.name))) {
                continue;
            }
            const int64_t rows = stage_rows((int64_t) t.ne[1], (int64_t) t.ne[0]);
            scratch_bytes = std::max(scratch_bytes, (((size_t) rows * t.ne[0] * 2) + 255) & ~(size_t) 255);
        }
    };
    account(file_, false);
    if (dft_file_ != nullptr) {
        account(*dft_file_, true);  // its fc / gate / blk tensors are staged too (#341)
    }
    // Allocated on first use: with the fused GEMM (#141) only a weight of a
    // type without a decoder ever needs it.
    scratch_bytes_ = scratch_bytes;
    const auto alloc = [&](void ** p, const size_t bytes) { *p = mem_.device(bytes); };
    alloc(&x_, T * ne * (h_.qwen4() ? h_.hc : 1) * 4);
    alloc(&cur_, T * ne * 4);
    alloc(&resid_, T * ne * 4);
    alloc(&blk_, T * ne * 4);
    alloc(&h16_, T * ne * 2);
    if (h_.qwen4()) {
        // Hyper-connections (#573): the grouped norm's f16 input, the up
        // projection's gate, the low-rank pair's input and the scatter weights.
        const int64_t R = std::min(T, kHcRows);
        ple_hist_ = (h_.ple_conv_kernel - 1) * h_.ple_ngram;
        alloc(&xn_, (ple_hist_ + R) * h_.hc * ne * 4);
        alloc(&hcg_, R * h_.hc * ne * 4);
        alloc(&hclo_, R * h_.hc_low_rank * 4);
        alloc(&hcinj_, T * h_.hc * 4);
        alloc(&hcx16_, R * h_.hc * ne * 2);
        // a verification's per-layer embedding conv input, kept until commit()
        alloc(&ple_pad_, (ple_hist_ + std::min(T, kQsaSpecRows)) * h_.hc * ne * 4);
        alloc(&ple_state_, ple_hist_ * h_.hc * ne * 4);
        if (hipMemset(ple_state_, 0, (size_t) ple_hist_ * h_.hc * ne * 4) != hipSuccess) {
            throw std::runtime_error("cannot zero the per-layer embedding state");
        }
        ple_cap_rows_ = T * h_.ple_n_heads;
        ple_rows_.assign((size_t) ple_cap_rows_, 0);
        ple_host_ = mem_.host((size_t) std::max<int64_t>(ple_cap_rows_, 1) * (size_t) ple_row_bytes_,
                              "cannot allocate the PLE gather buffer");
        ple_allocated_ = true;
    }
    alloc(&fused_, T * fused * 4);
    alloc(&z_, T * ssm_v * 4);
    // The FFN scratch: the dense width, or on an expert model (#493, where
    // n_ff is 0) the widest of the expert / shared FFN and the delta-net's
    // output, which the GDN writes into the same buffer (out16, ssm_inner per
    // token: 4096 for the second model against n_ff_exp 512).
    ffn_n_ = std::max(h_.n_ff, std::max(std::max(h_.n_ff_exp, h_.n_ff_shexp), h_.ssm_inner));
    if (h_.moe()) {
        // the batched MoE keeps every selected expert's rows at once (#494)
        ffn_n_ = std::max(ffn_n_, h_.n_expert_used * h_.n_ff_exp);
    }
    alloc(&ffn1_, T * ffn_n_ * 4);
    alloc(&ffn2_, T * ffn_n_ * 4);
    alloc(&ffn16_, T * ffn_n_ * 2);
    const size_t moe_rows = h_.moe() ? (size_t) T * h_.n_expert_used * ne * 4 : 0;  // moe_down_, moe_xo_
    if (h_.moe()) {
        moe_ids_stride_ = T * h_.n_expert_used;
        alloc(&moe_ids_, (size_t) moe_eptr_host_.size() / 3 / (size_t) h_.n_expert * (size_t) moe_ids_stride_ *
                             sizeof(int));
        alloc(&moe_w_, (size_t) T * h_.n_expert_used * sizeof(float));
        // the batched path keeps one down output per gathered row (#494)
        alloc(&moe_down_, (size_t) T * h_.n_expert_used * ne * 4);
        alloc(&moe_xo_, (size_t) T * h_.n_expert_used * ne * 4);
        moe_xg_ = moe_xo_;  // read by gate / up, before the first write of xo (#578)
        alloc(&moe_xgi_, (size_t) T * h_.n_expert_used * sizeof(int));
        alloc(&moe_slot_, (size_t) T * h_.n_expert_used * sizeof(int));
        alloc(&moe_off_, ((size_t) h_.n_expert + 1) * sizeof(int));
        alloc(&moe_cnt_, (size_t) h_.n_expert * sizeof(int));
        alloc(&moe_logits_, (size_t) 2 * T * h_.n_expert * 4);
        alloc(&h16lo_, (size_t) T * ne * 2);
        alloc(&moe_cnt_max_, sizeof(int));
        alloc(&moe_act_, ((size_t) h_.n_expert + 1) * sizeof(int));
        moe_host_ids_.resize((size_t) T * h_.n_expert_used);
        moe_counts_.resize((size_t) h_.n_expert);
    }
    // Attention only (the delta-net reads qkv itself): an expert model's live in
    // the experts' output rows, which a layer writes after its attention (#578).
    {
        const size_t q_row = (size_t) T * attn_q * 4;
        const size_t kv_row = (size_t) T * attn_kv * 4;
        if (2 * (q_row + kv_row) <= moe_rows) {
            q_ = moe_down_;
            gate_ = static_cast<uint8_t *>(q_) + q_row;
            k_ = static_cast<uint8_t *>(gate_) + q_row;
            v_ = static_cast<uint8_t *>(k_) + kv_row;
        } else {
            alloc(&q_, q_row);
            alloc(&gate_, q_row);
            alloc(&k_, kv_row);
            alloc(&v_, kv_row);
        }
    }
    last_logits_only_ = last_logits_only;
    // The head's rows go to the host in batches of kHeadRows: a whole chunk
    // of f32 logits would be T x 248320 x 4 = 508 MB at T = 512 (#93).
    alloc(&logits_, (size_t) (last_logits_only ? 1 : std::min<int64_t>(T, kHeadRows)) *
                         h_.n_vocab * 4);
    alloc(&argmax_key_, sizeof(unsigned long long));
    // tmp_logits_ and head16_ (the vocab-chunked f16 lm_head) are allocated
    // on first use: the GEMV decode never touches them (#86).
    tmp_logits_bytes_ = (size_t) T * std::min<int64_t>(h_.n_vocab, 32768) * 4;
    head16_bytes_ = (size_t) std::min<int64_t>(h_.n_vocab, 32768) * ne * 2;
    const int64_t kvcap = kv_capacity > 0 ? kv_capacity : T;
    max_seq_ = kvcap;
    if (h_.qwen4()) {
        // QSA (#573): one pooled key per block of every full-attention layer,
        // the incomplete block's raw keys, and this call's queries, scores and
        // selection masks. The pooled keys are the cache; the rest is scratch.
        qsa_enabled_ = true;
        qsa_blocks_ = ((max_seq_ + 3) / 4 + 1 + 3) / 4 * 4;  // score rows are read 4 at a time
        qsa_stride_ = (qsa_blocks_ + 63) / 64;
        qsa_slot_.assign((size_t) h_.n_layer, -1);
        for (int64_t il = 0; il < h_.n_layer; ++il) {
            if (h_.compress_ratio.size() > (size_t) il && h_.compress_ratio[(size_t) il] > 0 &&
                layers_[(size_t) il].index_q.t != nullptr) {
                qsa_slot_[(size_t) il] = qsa_layers_++;
                if (qsa_kpool_ == 0) qsa_kpool_ = h_.compress_ratio[(size_t) il];
            }
        }
        alloc(&qsa_pool_, (size_t) qsa_layers_ * qsa_blocks_ * 128 * 2);
        // one raw-key history per QSA layer: the chunk's keys are written after
        // its own history rows, which differ per layer (#573)
        alloc(&qsa_raw_, (size_t) qsa_layers_ * (T + 3) * 128 * 4);
        alloc(&qsa_q_, (size_t) T * h_.indexer_n_head * 128 * 4);
        alloc(&qsa_scores_, (size_t) std::min(T, kQsaGroup) * qsa_blocks_ * 4);
        alloc(&qsa_mask_, (size_t) T * qsa_stride_ * 8);
        alloc(&qsa_union_, (size_t) ((T + 15) / 16) * qsa_stride_ * 8);
        alloc(&qsa_bak_, (size_t) qsa_layers_ * (3 + kQsaSpecRows) * 128 * 4);
    }
    int64_t n_kv = 0;
    for (int64_t il = 0; il < h_.n_layer; ++il) {
        kv_index_.push_back(layers_[(size_t) il].recurrent ? -1 : n_kv++);
    }
    // The KV cache is sized by the whole sequence, the activations by the
    // chunk: that is what lets a long prompt run in pieces.
    // Q8/Q4 by default (#69): validated to 32k under llama.cpp's q8_0/q4_0
    // budget at 4.9x less VRAM than f32 (#58, #61).
    kv_host_ = env_.kv_host;
    kv_q8q4_ = !kv_host_ && !env_.kv_f32;
    if (env_.kv_stream && !kv_q8q4_) {
        throw std::runtime_error(
            "OMPH_KV_STREAM needs the quantized KV cache (not OMPH_KV_F32 / OMPH_KV_HOST)");
    }
    if (kv_host_) {
        // Validation reference only: the exact f32 cache in pinned host RAM
        // (4.29 GB at 32k does not fit beside the weights), and one layer's
        // worth of it staged into VRAM before each attention. The shared pair
        // is allocated lazily, by a layer that gets no pair of its own (#342).
        const size_t bytes = (size_t) n_kv * kvcap * attn_kv * 4;
        kv_k_ = mem_.host(bytes, "cannot allocate the host KV cache");
        kv_v_ = mem_.host(bytes, "cannot allocate the host KV cache");
        kv_stage_.assign((size_t) h_.n_layer, HostStage{});
    } else if (!kv_q8q4_) {
        alloc(&kv_k_, (size_t) n_kv * kvcap * attn_kv * 4);
        alloc(&kv_v_, (size_t) n_kv * kvcap * attn_kv * 4);
    } else {
        // K Q8 + V Q4 with 32-element blocks: 272 B and 144 B per head per
        // token, against 1024 B each in f32 (PLAN.md §13).
        const int64_t nblk = h_.head_dim / 32;
        const size_t sc_row = (size_t) h_.n_head_kv * nblk * 2;
        // OMPH_KV_K4=1: K in V's Q4 format too (#81, experiment); or only on the
        // attention layers of OMPH_KV_K4_LAYERS (#175).
        kv_k4_.assign((size_t) n_kv, 0);
        for (int64_t i = 0; i < n_kv; ++i) {
            kv_k4_[(size_t) i] = env_.kv_k4 || (i < 64 && ((env_.kv_k4_layers >> i) & 1));
        }
        // #409 step 3: how much of the context stays on the device. The budget
        // is rounded down to whole key chunks, so every fixed split is wholly
        // resident or wholly streamed and no group straddles the border.
        int64_t rows = kvcap;
        if (env_.kv_stream && env_.kv_stream_mib > 0) {
            const int64_t chunk = omph::kernels::attention_key_chunk(kvcap);
            size_t per_row = 0;  // the stack's bytes per row of history
            for (int64_t i = 0; i < n_kv; ++i) {
                per_row += (size_t) attn_kv / (kv_k4_[(size_t) i] ? 2 : 1) + sc_row +
                           (size_t) attn_kv / 2 + sc_row;
            }
            const int64_t r = (int64_t) (((size_t) env_.kv_stream_mib << 20) / per_row);
            rows = std::min<int64_t>(r, kvcap) / chunk * chunk;
            rows = std::max<int64_t>(rows, std::min<int64_t>(chunk, kvcap));
        }
        kv_rows_ = rows;
        kv_split_ = rows < kvcap ? rows : 0;
        kv_kq_off_.assign((size_t) n_kv, 0);
        size_t kq_bytes = 0;
        for (int64_t i = 0; i < n_kv; ++i) {
            kv_kq_off_[(size_t) i] = kq_bytes;
            kq_bytes += (size_t) kv_rows_ * attn_kv / (kv_k4_[(size_t) i] ? 2 : 1);
        }
        alloc(&kv_kq_, kq_bytes);
        alloc(&kv_ks_, (size_t) n_kv * kv_rows_ * sc_row);
        alloc(&kv_vq_, (size_t) n_kv * kv_rows_ * attn_kv / 2);
        alloc(&kv_vs_, (size_t) n_kv * kv_rows_ * sc_row);
        // FP16 window: the last `kv_window_` tokens exactly, in the same
        // rotated basis, in a ring (PLAN §13.4). 512 since #318: at 16k it
        // halves the mixed K4/K8 KL for ~25 MiB (the ring; the speculation
        // backup is spec_max rows since #342); OMPH_KV_WINDOW=0 turns it off.
        kv_window_ = env_.kv_window;
        // kKvRingExtra slots more: every query of a short chunk (a
        // verification) reads its own last kv_window_ keys exactly (#161)
        kv_ring_ = kv_window_ > 0 ? kv_window_ + omph::kernels::kKvRingExtra : 0;
        alloc(&kv_k16_, (size_t) n_kv * kv_ring_ * attn_kv * 2);
        alloc(&kv_v16_, (size_t) n_kv * kv_ring_ * attn_kv * 2);
        if (env_.kv_stream) {
            // #409 step 1/3: the authoritative store in pinned host RAM. It
            // spans the whole context, unlike the device cache: the rows past
            // the resident prefix live only here.
            kv_sh_kq_off_.assign((size_t) n_kv, 0);
            size_t sh_kq = 0;
            for (int64_t i = 0; i < n_kv; ++i) {
                kv_sh_kq_off_[(size_t) i] = sh_kq;
                sh_kq += (size_t) kvcap * attn_kv / (kv_k4_[(size_t) i] ? 2 : 1);
            }
            const char * what = "cannot allocate the host KV mirror (OMPH_KV_STREAM)";
            kv_sh_kq_ = mem_.host(sh_kq, what);
            kv_sh_ks_ = mem_.host((size_t) n_kv * kvcap * sc_row, what);
            kv_sh_vq_ = mem_.host((size_t) n_kv * kvcap * attn_kv / 2, what);
            kv_sh_vs_ = mem_.host((size_t) n_kv * kvcap * sc_row, what);
            kv_sh_bytes_ = sh_kq + 2 * (size_t) n_kv * kvcap * sc_row +
                           (size_t) n_kv * kvcap * attn_kv / 2;
            kv_stream_ = true;
            if (env_.kv_stream_check) {
                // One chunk of the widest row: K Q8 (attn_kv bytes) or its
                // scales (64), V Q4 (attn_kv/2).
                kv_sh_scratch_bytes_ = (size_t) T * attn_kv;
                kv_sh_scratch_ = mem_.host(kv_sh_scratch_bytes_, what);
            }
            if (kv_split_ > 0) {
                // The write staging: one call's rows at or beyond the split, by
                // token index (the group staging reads it for the newest rows).
                kv_wstg_rows_ = T;
                kv_wstg_k_ = mem_.device((size_t) T * attn_kv);
                kv_wstg_ks_ = mem_.device((size_t) T * sc_row);
                kv_wstg_vq_ = mem_.device((size_t) T * attn_kv / 2);
                kv_wstg_vs_ = mem_.device((size_t) T * sc_row);
            }
        }
    }
    // Off by default (#189): with the persistent-warp GEMVs (#63) one GEMV
    // fills the GPU, and the measured step is 0.7 ms faster in order (44.2 vs
    // 44.9 ms), while a side stream the calibration keeps can still cost
    // ~9 ms per step (53.6) below the watchdog's threshold. OMPH_OVERLAP=1
    // brings it back, with the calibration and the watchdog.
    overlap_ = use_gemv_ && env_.overlap && !h_.moe();
    // A MoE model keeps everything on one stream (#493): the FFN mixes the
    // staged f16 path (the null stream) with the fused GEMVs, and the overlap's
    // non-blocking side stream would race with it. The dense model is
    // unaffected (h_.moe() is false there).
    if (overlap_ && (hipStreamCreateWithFlags(&side_, hipStreamNonBlocking) != hipSuccess ||
                     hipEventCreateWithFlags(&ev_fork_, hipEventDisableTiming) != hipSuccess ||
                     hipEventCreateWithFlags(&ev_join_, hipEventDisableTiming) != hipSuccess)) {
        throw std::runtime_error("cannot create the side stream");
    }
    key_chunk_ = omph::kernels::attention_key_chunk(max_seq_);
    attn_work_bytes_ = omph::kernels::attention_gqa_work_bytes(T, h_.n_head, h_.n_head_kv,
                                                               h_.head_dim, max_seq_, key_chunk_);
    alloc(&attn_work_, attn_work_bytes_);
    if (kv_q8q4_ && key_chunk_ > 0) {
        // #409 step 2's diagnostics switch, or step 3's streaming (whose
        // default is 8 groups: the knee between the group-buffer size and the
        // per-group overhead measured in bench/results/kv-stream-409-splits.txt,
        // +3-7 % at 4 groups against +51 % at 128).
        const int64_t groups_want = env_.attn_split_groups > 1 ? env_.attn_split_groups
                                      : (kv_split_ > 0       ? 8
                                                             : 0);
        const omph::kernels::AttentionSplits sp =
            omph::kernels::attention_dec_splits(max_seq_, key_chunk_);
        if (groups_want > 1 && sp.splits > 1) {
            kv_groups_ = std::min(groups_want, sp.splits);
            const int64_t per_group = (sp.splits + kv_groups_ - 1) / kv_groups_;
            const size_t rows = (size_t) per_group * (size_t) sp.keys;
            const size_t attn_kv = (size_t) h_.n_head_kv * h_.head_dim;
            const size_t sc = (size_t) h_.n_head_kv * (h_.head_dim / 32) * 2;
            alloc(&kv_g_k_, rows * attn_kv);
            alloc(&kv_g_ks_, rows * sc);
            alloc(&kv_g_vq_, rows * attn_kv / 2);
            alloc(&kv_g_vs_, rows * sc);
        }
    }
    // MTP (#124): the block's own cache (Q8/Q4, no ring) and its h buffers.
    if (mtp_) {
        const int64_t nblk = h_.head_dim / 32;
        // two windows of rows (#171), or the whole context
        mtp_window_ = env_.mtp_window > 0 && kMtpSink + 2 * env_.mtp_window < kvcap ? std::max<int64_t>(env_.mtp_window, T) : 0;
        mtp_cap_ = mtp_window_ > 0 ? kMtpSink + 2 * mtp_window_ : kvcap;
        mtp_base_ = mtp_window_ > 0 ? kMtpSink : 0;
        alloc(&mtp_kq_, (size_t) mtp_cap_ * attn_kv);
        alloc(&mtp_ks_, (size_t) mtp_cap_ * h_.n_head_kv * nblk * 2);
        alloc(&mtp_vq_, (size_t) mtp_cap_ * attn_kv / 2);
        alloc(&mtp_vs_, (size_t) mtp_cap_ * h_.n_head_kv * nblk * 2);
        const int64_t hs = mtp_h_size();
        alloc(&mtp_h_, (size_t) (T + 1) * hs * 4);
        alloc(&mtp_pending_, (size_t) hs * 4);
        alloc(&mtp_g_, (size_t) hs * 4);
        if (h_.qwen4()) {
            // hc rows of [e_norm; h_norm] per token, f16
            alloc(&mtp_cat_, (size_t) std::min(T, kHcRows) * h_.hc * 2 * ne * 2);
            // The MTP indexer only works while its cache maps positions to
            // rows one to one (mtp_window_ == 0, contexts <= 2*window + sinks).
            mtp_qsa_ = env_.mtp_qsa && mtp_window_ == 0 && mtp_L_.index_q.t != nullptr &&
                       mtp_L_.index_k.t != nullptr && mtp_L_.index_q_norm != nullptr &&
                       mtp_L_.index_k_norm != nullptr && h_.indexer_n_head > 0 &&
                       h_.compress_ratio.size() > (size_t) h_.n_layer &&
                       h_.compress_ratio[(size_t) h_.n_layer] > 1;
            if (mtp_qsa_) {
                const int64_t kpool = h_.compress_ratio[(size_t) h_.n_layer];
                mtp_qsa_blocks_ = ((kvcap + kpool - 1) / kpool + 1 + 3) / 4 * 4;
                mtp_qsa_stride_ = (mtp_qsa_blocks_ + 63) / 64;
                alloc(&mtp_qsa_pool_, (size_t) mtp_qsa_blocks_ * 128 * 2);
                alloc(&mtp_qsa_raw_, (size_t) (T + 3) * 128 * 4);
                alloc(&mtp_qsa_q_, (size_t) T * h_.indexer_n_head * 128 * 4);
                alloc(&mtp_qsa_scores_, (size_t) T * mtp_qsa_blocks_ * 4);
                alloc(&mtp_qsa_mask_, (size_t) T * mtp_qsa_stride_ * 8);
                alloc(&mtp_qsa_bak_, (size_t) (3 + kQsaSpecRows) * 128 * 4);
            }
        }
        if (hipMemset(mtp_pending_, 0, (size_t) hs * 4) != hipSuccess) {
            throw std::runtime_error("cannot clear the MTP h");
        }
    }
    // The delta-net's prefill scratch, when the FFN scratch cannot hold it
    // (#494: the expert models' FFN scratch is the experts' width)
    if (h_.moe() && h_.ssm_n_vh > 0) {
        const int64_t work = omph::kernels::gdn_work_floats(T, h_.ssm_n_vh, h_.ssm_n_kh);
        const int64_t wy = omph::kernels::gdn_wy_floats(T, h_.ssm_n_vh, h_.ssm_n_kh);
        // ... in the experts' output rows, like the attention's buffers (#578)
        if (work > T * ffn_n_) {
            gdn_work_ = (size_t) work * 4 <= moe_rows ? moe_down_ : mem_.device((size_t) work * 4);
        }
        if (wy > T * ffn_n_) {
            gdn_wy_ = (size_t) wy * 4 <= moe_rows ? moe_xo_ : mem_.device((size_t) wy * 4);
        }
    }
    // Delta-net state + the two conv tails, for the recurrent layers only
    // (the attention layers have none), in one allocation (#92).
    conv_flip_.assign((size_t) h_.n_layer, 0);
    {
        const int64_t n_state = h_.ssm_n_vh * h_.ssm_s * h_.ssm_s;
        const int64_t n_conv = (h_.ssm_conv_k - 1) * ssm_channels;
        const size_t per_layer = (((size_t) n_state * 2 + (size_t) 2 * n_conv * 4) + 255) & ~(size_t) 255;
        const size_t n_rec = (size_t) std::count(kv_index_.begin(), kv_index_.end(), -1);
        alloc(&state_pool_, std::max<size_t>(n_rec, 1) * per_layer);
        if (hipMemset(state_pool_, 0, std::max<size_t>(n_rec, 1) * per_layer) != hipSuccess) {
            throw std::runtime_error("cannot clear the delta-net state");
        }
        size_t at = 0;
        for (int64_t il = 0; il < h_.n_layer; ++il) {
            if (kv_index_[il] >= 0) {
                states_.push_back(nullptr);
                continue;
            }
            states_.push_back(static_cast<uint8_t *>(state_pool_) + at);
            at += per_layer;
        }
        // The recurrent state proper sits after the two conv tails; speculation
        // swaps it with a second buffer (#122).
        state_cur_.assign((size_t) h_.n_layer, nullptr);
        state_alt_.assign((size_t) h_.n_layer, nullptr);
        for (int64_t il = 0; il < h_.n_layer; ++il) {
            if (states_[(size_t) il] != nullptr) {
                state_cur_[(size_t) il] = reinterpret_cast<__half *>(
                    static_cast<uint8_t *>(states_[(size_t) il]) + 2 * n_conv * 4);
            }
        }
    }
    gemm_min_ = env_.gemm_min;
    if (overlap_) {
        calibrate_overlap();
    }
    if (env_.timing) {
        size_t free_b = 0;
        size_t total_b = 0;
        (void) hipMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "vram: %zu MiB used of %zu MiB after load\n",
                     (total_b - free_b) >> 20, total_b >> 20);
        if (kv_stream_) {
            std::fprintf(stderr, "kv stream: %zu MiB of pinned host KV, %lld of %lld rows resident "
                                 "on the device (#409)\n",
                         kv_sh_bytes_ >> 20, (long long) kv_rows_, (long long) kvcap);
        }
        if (kv_groups_ > 1) {
            std::fprintf(stderr, "attn splits: %lld groups per decode / verification call "
                                 "(#409 step 2)\n",
                         (long long) kv_groups_);
        }
    }
}

// Memory is owned by mem_; the stream and the events are released here.
Runner::~Runner() {
    if (moe_trace_ != nullptr) {
        std::fclose(moe_trace_);
    }
    if (side_ != nullptr) {
        (void) hipStreamDestroy(side_);
        (void) hipEventDestroy(ev_fork_);
        (void) hipEventDestroy(ev_join_);
    }
    if (moe_ev_log_ != nullptr) {
        if (env_.timing && moe_selects_ > 0) {
            std::fprintf(stderr, "expert cache: %lld of %lld logged selections read from host (%.2f %%)\n",
                         (long long) moe_misses_, (long long) moe_selects_,
                         100.0 * (double) moe_misses_ / (double) moe_selects_);
        }
        (void) hipDeviceSynchronize();
        (void) hipEventDestroy(moe_ev_log_);
        (void) hipEventDestroy(moe_ev_up_);
    }
}

// OMPH_PHASES: GPU time per phase since the last report. Each GEMV is timed
// on its own stream, so GEMVs overlapped on the side stream count in full
// and the gemv total can exceed the step.
void Runner::report_phases() {
    if (!env_.phases) {
        return;
    }
    (void) hipDeviceSynchronize();
    const size_t n_stage = t_stage_.size();
    const size_t n_gemm = t_gemm_.size();
    const size_t n_gemv = t_gemv_.size();
    const size_t n_block = t_block_.size();
    const double ms_stage = PhaseTimer::total_ms(t_stage_);
    const double ms_gemm = PhaseTimer::total_ms(t_gemm_);
    const double ms_gemv = PhaseTimer::total_ms(t_gemv_);
    const double ms_block = PhaseTimer::total_ms(t_block_);
    std::fprintf(stderr,
                 "phases: stage_w %.1f ms  gemm(f16) %.1f ms  gemv %.1f ms  blocks %.1f ms "
                 "| calls %zu/%zu/%zu/%zu\n",
                 ms_stage, ms_gemm, ms_gemv, ms_block, n_stage, n_gemm, n_gemv, n_block);
}

void Runner::step_event(hipEvent_t a, hipEvent_t b) {
    (void) hipEventRecord(b, nullptr);
    (void) hipEventSynchronize(b);
    float ms = 0.0f;
    (void) hipEventElapsedTime(&ms, a, b);
    std::fprintf(stderr, "step gpu %.2f ms\n", ms);
    if (kv_stream_) {
        // #409 step 4: the rows the staged attention copied for this step - the
        // one number that says whether the residency budget is biting.
        const int64_t rows = kv_stage_rows_ - kv_stage_rows_shown_;
        const int64_t bytes = kv_stage_bytes_ - kv_stage_bytes_shown_;
        const int64_t groups = kv_stage_groups_ - kv_stage_groups_shown_;
        kv_stage_rows_shown_ = kv_stage_rows_;
        kv_stage_bytes_shown_ = kv_stage_bytes_;
        kv_stage_groups_shown_ = kv_stage_groups_;
        std::fprintf(stderr, "kv stream: staged %lld rows / %.1f MiB in %lld group calls\n",
                     (long long) rows, (double) bytes / 1048576.0, (long long) groups);
    }
    (void) hipEventDestroy(a);
    (void) hipEventDestroy(b);
}

// Returns false: every caller is a bool function that reports failure.
bool Runner::fail(const char * msg) {
    // The pending HIP error (if any) is usually the actual cause.
    const hipError_t err = hipGetLastError();
    std::fprintf(stderr, "%s%s%s\n", msg, err != hipSuccess ? ": " : "",
                 err != hipSuccess ? hipGetErrorString(err) : "");
    return false;
}

// False for the tensors of the blocks past the stack (the MTP block).
bool Runner::in_stack(const std::string & name) const {
    if (name.rfind("blk.", 0) != 0) {
        return true;
    }
    // with MTP on, its block (blk.<n_layer>) is loaded too (#124)
    return std::atoll(name.c_str() + 4) < h_.n_layer + (mtp_ ? 1 : 0);
}

// The side stream overlaps sibling GEMVs (#71), ~0.9 ms of a 46 ms step. But
// whether two of the process's hardware queues really run side by side is
// decided when the queues are created, by the driver's queue scheduler, and
// varies from run to run: on a bad pair every small kernel after a join waited
// ~15 us and the step took 72 ms instead of 46.7 without overlap (#132; it
// had been hidden by hipBLASLt taking a queue first). So the pattern of a
// decode step's FFN is timed both ways at load; a losing side stream is
// replaced by a new one (the next hardware queue), and after three tries the
// overlap is turned off.
void Runner::calibrate_overlap() {
    const LayerWeights & L = layers_.front();
    const int64_t ne = h_.n_embd;
    const auto pattern = [&]() {
        for (int i = 0; i < 16; ++i) {
            if (!omph::kernels::add_rms_norm_f16(static_cast<const float *>(blk_),
                                                 static_cast<const float *>(x_),
                                                 static_cast<float *>(resid_), L.post_norm,
                                                 h16_, 1, ne, (float) h_.eps, nullptr) ||
                !fork_join(
                    1,
                    [&] {
                        return matmul(L.ffn_up, h16_, static_cast<float *>(ffn2_), h_.n_ff, ne, 1);
                    },
                    [&] {
                        return matmul(L.ffn_gate, h16_, static_cast<float *>(ffn1_), h_.n_ff, ne,
                                      1);
                    }) ||
                !omph::kernels::swiglu_f16(static_cast<const float *>(ffn1_),
                                           static_cast<const float *>(ffn2_), ffn16_, h_.n_ff,
                                           nullptr)) {
                return false;
            }
        }
        return true;
    };
    hipEvent_t e0 = nullptr;
    hipEvent_t e1 = nullptr;
    if (hipEventCreate(&e0) != hipSuccess || hipEventCreate(&e1) != hipSuccess) {
        throw std::runtime_error("cannot create the calibration events");
    }
    // the median of five timings of the pattern, overlapped or not
    const auto time = [&](const bool overlap) {
        overlap_ = overlap;
        std::vector<float> ms;
        for (int rep = 0; rep < 6; ++rep) {
            float t = 0.0f;
            if (hipEventRecord(e0, nullptr) != hipSuccess || !pattern() ||
                hipEventRecord(e1, nullptr) != hipSuccess || hipEventSynchronize(e1) != hipSuccess ||
                hipEventElapsedTime(&t, e0, e1) != hipSuccess) {
                throw std::runtime_error("overlap calibration failed");
            }
            if (rep > 0) {  // the first one warms up
                ms.push_back(t);
            }
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    };
    const float serial = time(false);
    bool keep = false;
    for (int attempt = 0; attempt < 3 && !keep; ++attempt) {
        if (attempt > 0) {
            hipStream_t fresh = nullptr;
            if (hipStreamCreateWithFlags(&fresh, hipStreamNonBlocking) != hipSuccess) {
                break;
            }
            if (env_.test_bad_side > 0 && test_bad_side_ == nullptr) {
                test_bad_side_ = side_;  // kept for the watchdog's test hook
            } else {
                (void) hipStreamDestroy(side_);
            }
            side_ = fresh;
        }
        const float overlapped = time(true);
        keep = overlapped < serial;
        if (env_.timing) {
            std::fprintf(stderr, "overlap calibration: serial %.3f ms, side stream %d %.3f ms%s\n",
                         serial, attempt, overlapped, keep ? " (kept)" : "");
        }
    }
    overlap_ = keep;
    (void) hipEventDestroy(e0);
    (void) hipEventDestroy(e1);
}

// The side stream can turn bad during a run, after a calibration that kept a
// good one (#144: twice, ~72 ms per step instead of 45.8). Every
// single-token step is timed; three in a row at 1.35x a slow average of the
// normal ones re-run the calibration at the start of the next step, when the
// activation buffers it uses are free. A step's time grows only slowly with
// the context, so this does not fire on long runs.
void Runner::watch_step_begin(const int64_t T) {
    if (T != 1 || side_ == nullptr || !env_.overlap) {
        return;
    }
    if (recal_pending_ && recalibrations_ < kMaxRecalibrations) {
        recal_pending_ = false;
        ++recalibrations_;
        if (env_.timing) {
            std::fprintf(stderr, "side stream: steps %.1fx slower than %.2f ms, recalibrating\n",
                         kSlowStep, step_ref_);
        }
        calibrate_overlap();
    }
    if (env_.test_bad_side > 0 && ++watched_steps_ == env_.test_bad_side &&
        test_bad_side_ != nullptr) {
        side_ = test_bad_side_;  // test hook: the stream the calibration rejected
        test_bad_side_ = nullptr;
        overlap_ = true;
        if (env_.timing) {
            std::fprintf(stderr, "side stream: test hook, rejected stream back in\n");
        }
    }
    if (mon_a_ == nullptr && (hipEventCreate(&mon_a_) != hipSuccess ||
                              hipEventCreate(&mon_b_) != hipSuccess)) {
        return;
    }
    (void) hipEventRecord(mon_a_, nullptr);
    mon_open_ = true;
}

void Runner::watch_step_end() {
    if (!mon_open_) {
        return;
    }
    mon_open_ = false;
    float ms = 0.0f;
    if (hipEventRecord(mon_b_, nullptr) != hipSuccess || hipEventSynchronize(mon_b_) != hipSuccess ||
        hipEventElapsedTime(&ms, mon_a_, mon_b_) != hipSuccess) {
        return;
    }
    if (step_ref_ <= 0.0) {
        step_ref_ = ms;
    } else if (ms > kSlowStep * step_ref_) {
        if (++slow_steps_ >= 3) {
            slow_steps_ = 0;
            recal_pending_ = true;
        }
    } else {
        slow_steps_ = 0;
        step_ref_ = 0.9 * step_ref_ + 0.1 * ms;
    }
}

// The shared staging pair of OMPH_KV_HOST (#316): a layer whose own pair did
// not fit uploads its whole f32 cache through these, refilled from row 0 on
// every call. Allocated at the first such layer (#342: 256 MiB at 32k was held
// from load even when every layer had a pair of its own).
void * Runner::kv_shared_stage(const size_t bytes) {
    if (kv_stage_k_ == nullptr) {
        kv_stage_k_ = mem_.device(bytes, "out of VRAM (host KV staging)");
        kv_stage_v_ = mem_.device(bytes, "out of VRAM (host KV staging)");
    }
    return kv_stage_k_;
}

// OMPH_KV_HOST's staging decision for one layer (#316). Called at a layer's first
// attention, so every other buffer (weights, activations, scratch) is already
// allocated and `hipMemGetInfo` says what is really free. One pair of buffers per
// layer, holding its whole f32 cache: then a call uploads only the rows it adds.
// A layer that does not get one keeps the shared buffers, which are refilled from
// row 0 on every call -- correct, just slower (see layers.cc's comment).
Runner::HostStage * Runner::host_stage(const int64_t il) {
    if (!kv_host_ || il < 0 || (size_t) il >= kv_stage_.size()) {
        return nullptr;
    }
    HostStage & s = kv_stage_[(size_t) il];
    if (!s.tried) {
        s.tried = true;
        if (!kv_stage_budget_set_) {
            kv_stage_budget_set_ = true;
            if (env_.host_stage_mib < 0) {
                kv_stage_budget_ = 0;  // staging off
            } else {
                size_t free_bytes = 0;
                size_t total_bytes = 0;
                if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
                    (void) hipGetLastError();
                    free_bytes = 0;
                }
                const size_t margin = (size_t) 512 << 20;  // the lazily allocated buffers
                const size_t fits = free_bytes > margin ? free_bytes - margin : 0;
                const size_t want = (size_t) env_.host_stage_mib << 20;
                kv_stage_budget_ = want > 0 ? std::min(want, fits) : fits;
            }
        }
        const size_t bytes = (size_t) max_seq_ * h_.n_head_kv * h_.head_dim * 4;
        if (bytes > 0 && kv_stage_budget_ >= 2 * bytes) {
            // one allocation for both: a partial pair would be VRAM held until the
            // runner dies (and the shared buffers still work)
            void * pair = mem_.try_device(2 * bytes);
            if (pair != nullptr) {
                s.k = static_cast<float *>(pair);
                s.v = static_cast<float *>(pair) + bytes / 4;
                kv_stage_budget_ -= 2 * bytes;
            }
        }
        // Which layers got a pair decides the fallback's PCIe cost (#316): one
        // line per layer at its first attention, under the diagnostics switch.
        if (env_.timing) {
            std::fprintf(stderr, "host staging: layer %lld %s, %.0f MiB of the budget left\n",
                         (long long) il, s.k != nullptr ? "pair" : "shared", kv_stage_budget_ / 1048576.0);
        }
    }
    return s.k != nullptr ? &s : nullptr;
}

bool Runner::reset_sequence() {
    if (h_.qwen4()) {
        ple_reset();
        qsa_reset();
        mtp_qsa_reset();
    }
    if (dfl_tags_ != nullptr && hipMemsetAsync(dfl_tags_, 0xFF, (size_t) dfl_swa_ * 4, nullptr) != hipSuccess) {
        return fail("reset: drafter ring failed");
    }
    const int64_t ssm_q = h_.ssm_n_kh * h_.ssm_s;
    const int64_t ssm_channels = 2 * ssm_q + h_.ssm_inner;
    const size_t n_state = (size_t) h_.ssm_n_vh * h_.ssm_s * h_.ssm_s;
    const size_t n_conv = (size_t) (h_.ssm_conv_k - 1) * ssm_channels;
    for (int64_t il = 0; il < h_.n_layer; ++il) {
        if (states_[(size_t) il] == nullptr) {
            continue;
        }
        // the two conv tails sit at the start of the layer's block; the state
        // in use may be the alternate buffer after a speculative commit
        if (hipMemsetAsync(states_[(size_t) il], 0, 2 * n_conv * 4, nullptr) != hipSuccess ||
            hipMemsetAsync(state_cur_[(size_t) il], 0, n_state * 2, nullptr) != hipSuccess) {
            return fail("reset: cannot clear the delta-net state");
        }
    }
    conv_flip_.assign((size_t) h_.n_layer, 0);
    if (mtp_pending_ != nullptr &&
        hipMemsetAsync(mtp_pending_, 0, (size_t) mtp_h_size() * 4, nullptr) != hipSuccess) {
        return fail("reset: cannot clear the MTP h");
    }
    last_toks_.clear();
    last_pos0_ = 0;
    mtp_base_ = mtp_window_ > 0 ? kMtpSink : 0;
    mtp_next_ = 0;
    rope_delta_ = 0;
    return hipDeviceSynchronize() == hipSuccess || fail("reset failed");
}

size_t Runner::checkpoint_bytes() const {
    const int64_t channels = 2 * h_.ssm_n_kh * h_.ssm_s + h_.ssm_inner;
    const size_t per_layer = (size_t) (h_.ssm_conv_k - 1) * channels * 4 + (size_t) h_.ssm_n_vh * h_.ssm_s * h_.ssm_s * 2;
    size_t bytes = 0;
    for (int64_t il = 0; il < h_.n_layer; ++il) {
        if (states_[(size_t) il] != nullptr) bytes += per_layer;
    }
    if (kv_k16_ != nullptr) {
        const int64_t n_kv = (int64_t) std::count_if(kv_index_.begin(), kv_index_.end(),
                                                     [](int64_t k) { return k >= 0; });
        bytes += 2 * (size_t) n_kv * kv_ring_ * h_.n_head_kv * h_.head_dim * 2;
    }
    if (mtp_pending_ != nullptr) bytes += (size_t) mtp_h_size() * 4;
    if (qsa_enabled_) {
        // the incomplete block's raw keys, per indexer layer (#573), and the
        // sequence positions they belong to
        bytes += (size_t) qsa_layers_ * 3 * 128 * 4 + 2 * sizeof(int64_t);
    }
    if (ple_allocated_) {
        // the per-layer embedding's conv history and its n-gram predecessors
        bytes += (size_t) ple_hist_ * h_.hc * h_.n_embd * 4;
        bytes += (size_t) (h_.ple_ngram - 1) * sizeof(int32_t) + sizeof(int64_t);
    }
    return bytes;
}

void * Runner::checkpoint_alloc() {
    return mem_.host(checkpoint_bytes(), "out of pinned host memory (checkpoint)");
}

// The checkpoint's parts in order: per recurrent layer the current conv tail
// and state, then the K and V rings, then the MTP h. `save` copies them to
// the host buffer, else from it (into the first conv slot).
bool Runner::checkpoint_copy(void * host, const bool save) {
    const int64_t channels = 2 * h_.ssm_n_kh * h_.ssm_s + h_.ssm_inner;
    const size_t conv_bytes = (size_t) (h_.ssm_conv_k - 1) * channels * 4;
    const size_t state_bytes = (size_t) h_.ssm_n_vh * h_.ssm_s * h_.ssm_s * 2;  // f16 (#273)
    auto * at = static_cast<uint8_t *>(host);
    const auto copy = [&](void * dev, const size_t bytes) {
        const hipError_t e = save ? hipMemcpyAsync(at, dev, bytes, hipMemcpyDeviceToHost, nullptr)
                                  : hipMemcpyAsync(dev, at, bytes, hipMemcpyHostToDevice, nullptr);
        at += bytes;
        return e == hipSuccess;
    };
    if (hipDeviceSynchronize() != hipSuccess) {
        return fail("checkpoint: device error");
    }
    bool ok = true;
    for (int64_t il = 0; il < h_.n_layer && ok; ++il) {
        if (states_[(size_t) il] == nullptr) continue;
        auto * conv = static_cast<uint8_t *>(states_[(size_t) il]);
        ok = copy(conv + (save && conv_flip_[(size_t) il] ? conv_bytes : 0), conv_bytes) &&
             copy(state_cur_[(size_t) il], state_bytes);
    }
    if (ok && kv_k16_ != nullptr) {
        const int64_t n_kv = (int64_t) std::count_if(kv_index_.begin(), kv_index_.end(),
                                                     [](int64_t k) { return k >= 0; });
        const size_t ring = (size_t) n_kv * kv_ring_ * h_.n_head_kv * h_.head_dim * 2;
        ok = copy(kv_k16_, ring) && copy(kv_v16_, ring);
    }
    if (ok && mtp_pending_ != nullptr) {
        ok = copy(mtp_pending_, (size_t) mtp_h_size() * 4);
    }
    if (ok && qsa_enabled_) {
        // each indexer layer's incomplete block (three rows; hist says how many
        // are live), then the positions, once for all layers
        for (int64_t il = 0; il < h_.n_layer && ok; ++il) {
            if (qsa_slot_.size() <= (size_t) il || qsa_slot_[(size_t) il] < 0) {
                continue;
            }
            auto * raw = static_cast<uint8_t *>(qsa_raw_) +
                         qsa_slot_[(size_t) il] * (max_tokens_ + 3) * 128 * 4;
            ok = copy(raw, (size_t) 3 * 128 * 4);
        }
        if (ok) {
            if (save) {
                std::memcpy(at, &qsa_raw_pos0_, sizeof(int64_t));
                std::memcpy(at + sizeof(int64_t), &qsa_hist_, sizeof(int64_t));
            } else {
                std::memcpy(&qsa_raw_pos0_, at, sizeof(int64_t));
                std::memcpy(&qsa_hist_, at + sizeof(int64_t), sizeof(int64_t));
                qsa_fwd_pos0_ = qsa_raw_pos0_;
                qsa_fwd_hist_ = qsa_hist_;
                qsa_cur_ = nullptr;
                qsa_cur_stride_ = 0;
                qsa_bak_valid_ = false;
            }
            at += 2 * sizeof(int64_t);
        }
    }
    if (ok && ple_allocated_) {
        ok = copy(ple_state_, (size_t) ple_hist_ * h_.hc * h_.n_embd * 4);
        const int64_t nprev = h_.ple_ngram - 1;
        std::vector<int32_t> prev((size_t) nprev, 0);
        if (ok && save) {
            for (int64_t i = 0; i < nprev && i < (int64_t) ple_prev_.size(); ++i) {
                prev[(size_t) i] = ple_prev_[(size_t) i];
            }
            std::memcpy(at, prev.data(), (size_t) nprev * sizeof(int32_t));
            at += (size_t) nprev * sizeof(int32_t);
            std::memcpy(at, &ple_prev_pos_, sizeof(int64_t));
            at += sizeof(int64_t);
        } else if (ok) {
            std::memcpy(prev.data(), at, (size_t) nprev * sizeof(int32_t));
            at += (size_t) nprev * sizeof(int32_t);
            std::memcpy(&ple_prev_pos_, at, sizeof(int64_t));
            at += sizeof(int64_t);
            ple_prev_.assign(prev.begin(), prev.end());
            ple_pending_ = false;
        }
    }
    if (!ok || hipDeviceSynchronize() != hipSuccess) {
        return fail("checkpoint: copy failed");
    }
    if (!save) {
        conv_flip_.assign((size_t) h_.n_layer, 0);
        last_toks_.clear();
        last_pos0_ = 0;
    }
    return true;
}

bool Runner::checkpoint_save(void * host) { return checkpoint_copy(host, true); }

bool Runner::checkpoint_restore(const void * host) { return checkpoint_copy(const_cast<void *>(host), false); }

// The parts of a saved KV prefix of n positions: per attention layer K (Q8
// or Q4), its scales, V (Q4) and its scales -- each cache is position-major,
// so a prefix is one contiguous piece -- then the MTP block's, then the
// drafter's ring and its position tags. A restore copies the first m rows of
// each part (and the whole ring).
size_t Runner::kv_prefix_bytes(const int64_t n) const {
    if (kv_kq_ == nullptr || n <= 0 || n > max_seq_) return 0;
    const size_t attn_kv = (size_t) h_.n_head_kv * h_.head_dim;
    const size_t scales = (size_t) h_.n_head_kv * (h_.head_dim / 32) * 2;
    size_t bytes = 0;
    for (const uint8_t k4 : kv_k4_) {
        bytes += (size_t) n * (attn_kv / (k4 ? 2 : 1) + scales + attn_kv / 2 + scales);
    }
    if (mtp_kq_ != nullptr) bytes += kMtpHeader + (size_t) mtp_saved_rows(n) * (attn_kv + scales + attn_kv / 2 + scales);
    if (dfl_tags_ != nullptr) bytes += 2 * dfl_ring_bytes_ + (size_t) dfl_swa_ * 4;
    if (qsa_enabled_) {
        // the pooled key of every complete block of the prefix (#573); the
        // incomplete block's raw keys live in the checkpoint at the point
        const int64_t kpool = qsa_kpool_ > 0 ? qsa_kpool_ : 1;
        bytes += (size_t) qsa_layers_ * (n / kpool) * 128 * 2;
    }
    return bytes;
}

bool Runner::kv_prefix_copy(void * host, const int64_t n, const int64_t m, const bool save) {
    if (kv_prefix_bytes(n) == 0 || m <= 0 || m > n) {
        return fail("saved conversation: needs the quantized KV cache and 0 < m <= n <= the context");
    }
    const size_t attn_kv = (size_t) h_.n_head_kv * h_.head_dim;
    const size_t scales = (size_t) h_.n_head_kv * (h_.head_dim / 32) * 2;
    // #409 step 3: with the streaming working set the store is the authority,
    // so the blob is filled from (and emptied into) the store, host to host,
    // and the resident prefix of the device cache is brought back from it.
    const bool stream = kv_split_ > 0;
    auto * at = static_cast<uint8_t *>(host);
    // a part of `row` bytes per position: m rows, then skip to the next part
    const auto copy = [&](void * dev, const size_t row) {
        const size_t bytes = (size_t) m * row;
        hipError_t e = hipSuccess;
        if (stream) {
            if (save) {
                std::memcpy(at, dev, bytes);
            } else {
                std::memcpy(dev, at, bytes);
            }
        } else {
            e = save ? hipMemcpyAsync(at, dev, bytes, hipMemcpyDeviceToHost, nullptr)
                     : hipMemcpyAsync(dev, at, bytes, hipMemcpyHostToDevice, nullptr);
        }
        at += (size_t) n * row;
        return e == hipSuccess;
    };
    if (hipDeviceSynchronize() != hipSuccess) {
        return fail("saved conversation: device error");
    }
    auto * kq = static_cast<uint8_t *>(stream ? kv_sh_kq_ : kv_kq_);
    auto * ks = static_cast<uint8_t *>(stream ? kv_sh_ks_ : kv_ks_);
    auto * vq = static_cast<uint8_t *>(stream ? kv_sh_vq_ : kv_vq_);
    auto * vs = static_cast<uint8_t *>(stream ? kv_sh_vs_ : kv_vs_);
    const int64_t stride_rows = stream ? max_seq_ : kv_rows_;
    bool ok = true;
    for (size_t i = 0; i < kv_k4_.size() && ok; ++i) {
        const size_t koff = stream ? kv_sh_kq_off_[i] : kv_kq_off_[i];
        ok = copy(kq + koff, attn_kv / (kv_k4_[i] ? 2 : 1)) &&
             copy(ks + i * stride_rows * scales, scales) &&
             copy(vq + i * stride_rows * attn_kv / 2, attn_kv / 2) &&
             copy(vs + i * stride_rows * scales, scales);
    }
    if (ok && stream && !save) {
        // the device holds the resident prefix: it comes back from the store
        const size_t rows = (size_t) std::min<int64_t>(m, kv_rows_);
        for (size_t i = 0; i < kv_k4_.size() && ok; ++i) {
            const size_t krow = attn_kv / (kv_k4_[i] ? 2 : 1);
            ok = hipMemcpyAsync(static_cast<uint8_t *>(kv_kq_) + kv_kq_off_[i],
                                static_cast<const uint8_t *>(kv_sh_kq_) + kv_sh_kq_off_[i],
                                rows * krow, hipMemcpyHostToDevice, nullptr) == hipSuccess &&
                 hipMemcpyAsync(static_cast<uint8_t *>(kv_ks_) + i * kv_rows_ * scales,
                                static_cast<const uint8_t *>(kv_sh_ks_) + i * max_seq_ * scales,
                                rows * scales, hipMemcpyHostToDevice, nullptr) == hipSuccess &&
                 hipMemcpyAsync(static_cast<uint8_t *>(kv_vq_) + i * kv_rows_ * attn_kv / 2,
                                static_cast<const uint8_t *>(kv_sh_vq_) + i * max_seq_ * attn_kv / 2,
                                rows * attn_kv / 2, hipMemcpyHostToDevice, nullptr) == hipSuccess &&
                 hipMemcpyAsync(static_cast<uint8_t *>(kv_vs_) + i * kv_rows_ * scales,
                                static_cast<const uint8_t *>(kv_sh_vs_) + i * max_seq_ * scales,
                                rows * scales, hipMemcpyHostToDevice, nullptr) == hipSuccess;
        }
    }
    if (ok && mtp_kq_ != nullptr) {
        // a header (window base, its end, the rows saved), then the rows: the
        // whole window (#171), or the first n positions
        int64_t hdr[3] = {mtp_base_, mtp_next_, mtp_saved_rows(n)};
        if (save) {
            std::memcpy(at, hdr, sizeof(hdr));
        } else {
            std::memcpy(hdr, at, sizeof(hdr));
        }
        at += kMtpHeader;
        const int64_t rows = hdr[2];
        const int64_t take = mtp_window_ > 0 ? rows : std::min(rows, m);
        const auto part = [&](void * dev, const size_t row) {
            const size_t bytes = (size_t) take * row;
            const hipError_t e = save ? hipMemcpyAsync(at, dev, bytes, hipMemcpyDeviceToHost, nullptr)
                                      : hipMemcpyAsync(dev, at, bytes, hipMemcpyHostToDevice, nullptr);
            at += (size_t) rows * row;
            return e == hipSuccess;
        };
        ok = part(mtp_kq_, attn_kv) && part(mtp_ks_, scales) && part(mtp_vq_, attn_kv / 2) && part(mtp_vs_, scales);
        if (!save) {
            mtp_base_ = hdr[0];
            mtp_next_ = hdr[1];
            mtp_rewind(m);
        }
    }
    if (ok && dfl_tags_ != nullptr) {
        const auto whole = [&](void * dev, const size_t bytes) {
            const hipError_t e = save ? hipMemcpyAsync(at, dev, bytes, hipMemcpyDeviceToHost, nullptr)
                                      : hipMemcpyAsync(dev, at, bytes, hipMemcpyHostToDevice, nullptr);
            at += bytes;
            return e == hipSuccess;
        };
        ok = whole(dfl_ring_k_, dfl_ring_bytes_) && whole(dfl_ring_v_, dfl_ring_bytes_) &&
             whole(dfl_tags_, (size_t) dfl_swa_ * 4);
    }
    if (ok && qsa_enabled_) {
        // the pooled blocks of the prefix, per indexer layer; a restore to m
        // copies the first m/kpool blocks and leaves the rest stale (the
        // checkpoint at m brings the incomplete block's raw keys)
        const int64_t kpool = qsa_kpool_ > 0 ? qsa_kpool_ : 1;
        const int64_t nblocks = n / kpool;
        const int64_t mblocks = save ? nblocks : std::min(m / kpool, nblocks);
        const size_t row = 128 * 2;
        for (int64_t il = 0; il < h_.n_layer && ok; ++il) {
            if (qsa_slot_.size() <= (size_t) il || qsa_slot_[(size_t) il] < 0) {
                continue;
            }
            void * pool = static_cast<uint8_t *>(qsa_pool_) +
                          qsa_slot_[(size_t) il] * qsa_blocks_ * 128 * 2;
            const hipError_t e =
                save ? hipMemcpyAsync(at, pool, (size_t) mblocks * row, hipMemcpyDeviceToHost, nullptr)
                     : hipMemcpyAsync(pool, at, (size_t) mblocks * row, hipMemcpyHostToDevice, nullptr);
            ok = e == hipSuccess;
            at += (size_t) nblocks * row;
        }
        if (ok && !save) {
            qsa_raw_pos0_ = (m / kpool) * kpool;
            qsa_hist_ = m - qsa_raw_pos0_;
            qsa_fwd_pos0_ = qsa_raw_pos0_;
            qsa_fwd_hist_ = qsa_hist_;
            qsa_cur_ = nullptr;
            qsa_cur_stride_ = 0;
            qsa_bak_valid_ = false;
        }
    }
    if (!ok || hipDeviceSynchronize() != hipSuccess) {
        return fail("saved conversation: copy failed");
    }
    return true;
}

bool Runner::kv_prefix_save(void * host, const int64_t n) { return kv_prefix_copy(host, n, n, true); }

bool Runner::kv_prefix_restore(const void * host, const int64_t n, const int64_t m) {
    return kv_prefix_copy(const_cast<void *>(host), n, m, false);
}

// Allocates *p on first use (the f16-path buffers, #86).
void * Runner::lazy(void ** p, const size_t bytes) {
    if (*p == nullptr) {
        char msg[64];
        std::snprintf(msg, sizeof(msg), "out of VRAM (f16-path buffer, %.0f MiB)", bytes / 1048576.0);
        *p = mem_.device(bytes, msg);
    }
    return *p;
}

const void * Runner::q8_input(const void * x16, const int64_t k, const int64_t T) {
    constexpr int64_t kMaxK = 32768;
    if (env_.test_q8act <= 0) {
        return x16;
    }
    if (k > kMaxK || T > max_tokens_) {
        throw std::runtime_error("OMPH_TEST_Q8ACT: input larger than its buffer");
    }
    void * q = lazy(&q8x_, (size_t) max_tokens_ * kMaxK * 2);
    if (!omph::kernels::q8_roundtrip_f16(x16, q, T, k, env_.test_q8act, hipStreamPerThread)) {
        throw std::runtime_error("OMPH_TEST_Q8ACT: bad block size");
    }
    return q;
}

// Device pointer to the original GGUF bytes of a tensor that was not repacked.
const void * Runner::raw_bytes(const std::string & name) {
    const auto g = gems_.find(name);
    if (g != gems_.end() && !g->second.gguf) {  // the legacy types keep them (#492)
        throw std::runtime_error("raw bytes of the repacked " + name + " are not kept");
    }
    return static_cast<const uint8_t *>(weight_ptr_.at(name));
}

// Types that have a fused GEMV kernel: for these the f16 form is never worth
// keeping (it would be two to four times the quantized size, and they are the
// bulk of the model). Q3_K is not one of them: its GEMV (#541) is the
// decode's, and a prefill's per-expert matmuls of a few tokens each keep the
// dequant + GEMM rather than one GEMV launch per token.
bool Runner::has_gemv_type(const uint32_t type) {
    switch (type) {
        case 2:
        case 8:
        case 10:
        case 12:
        case 13:
        case 14:
        case 16:
        case 17:
        case 18:
        case 21:
        case 22:
        case 23:
        case 29:
        case 30: return true;
        default: return false;
    }
}

// The f16 scratch for one weight slice. It holds one slice at a time: the
// GEMM that reads it runs, in stream order, before the next dequant
// overwrites it.
// An expert's slice of a quantized tensor, dequantized into the f16 staging
// buffer (#493). stage_w resolves the tensor by name and could only ever stage
// the whole tensor: a slice's weights are at its own `dev` (the tile layout)
// or at a row offset inside it (the GGUF layout).
void * Runner::stage_slice(const Mat & m, const int64_t row0, const int64_t nrows) {
    const omph::gguf::TensorInfo * t = m.t;
    if (t == nullptr) {
        throw std::runtime_error("missing tensor " + m.name);
    }
    const int64_t k = (int64_t) t->ne[0];
    const int64_t n = nrows * k;
    void * dst = stage_scratch((size_t) n * 2);
    timer_stage_.start();
    bool ok = false;
    if (m.gemv != nullptr && !m.gemv->gguf) {
        // the slice's own rows/k describe its layout (the tile / repack
        // offsets are a function of the tile and block index alone)
        ok = omph::kernels::dequant_repacked(m.gemv->type, m.dev, dst, m.gemv->rows, m.gemv->k,
                                             nullptr, row0, nrows);
    } else {
        int64_t rows_all = 1;
        for (size_t i = 1; i < t->ne.size(); ++i) {
            rows_all *= (int64_t) t->ne[i];
        }
        const int64_t row_bytes = (int64_t) (t->nbytes / (uint64_t) rows_all);
        ok = omph::kernels::dequantize(t->type,
                                       static_cast<const uint8_t *>(m.dev) + row0 * row_bytes, dst, n,
                                       true, nullptr);
    }
    timer_stage_.stop(t_stage_);
    if (!ok) {
        throw std::runtime_error("dequant failed for " + m.name);
    }
    return dst;
}

void * Runner::stage_scratch(const size_t bytes) {
    if (!scratch_ready_) {
        scratch_.init(mem_.device(scratch_bytes_, "out of VRAM (weight scratch)"), scratch_bytes_,
                      env_.trace_alloc);
        scratch_ready_ = true;
    }
    scratch_.reset();
    return scratch_.alloc(bytes);
}

// Rows per f16 slice of an (n_out x k) weight: the whole weight if it fits
// the OMPH_STAGE_MIB budget, else equal slices (multiples of 256 rows) of
// about that size. A slice's GEMM writes its columns of y in place.
int64_t Runner::stage_rows(const int64_t n_out, const int64_t k) const {
    const int64_t budget = (int64_t) env_.stage_mib << 20;
    const int64_t bytes = n_out * k * 2;
    if (budget <= 0 || bytes <= budget) {
        return n_out;
    }
    const int64_t n = (bytes + budget - 1) / budget;
    return std::min(n_out, ((n_out + n - 1) / n + 255) & ~(int64_t) 255);
}

void * Runner::stage_w(const std::string & name, const int64_t row0, int64_t nrows) {
    // The drafter's tensors live in the drafter file, under their dflash. name
    // (#341): resolve() is the one place that knows both files.
    const omph::gguf::TensorInfo * t = resolve(name).t;
    if (t == nullptr) {
        throw std::runtime_error("missing tensor " + name);
    }
    // Tensors of a type without a fused GEMV were converted to f16 on every
    // call (1.6 ms of every decode step for the 18.6 MiB IQ1_M tensor before
    // it got one). Convert once and keep it, up to 256 MiB of f16 per
    // tensor; the big GEMV types (whose f16 form would not fit VRAM) never
    // take this path.
    const int64_t n_elems = numel(*t);
    const int64_t k = (int64_t) t->ne[0];
    const int64_t n_rows = n_elems / k;
    if (nrows < 0) {
        nrows = n_rows - row0;
    }
    bool cacheable = row0 == 0 && nrows == n_rows && !env_.no_f16_cache &&
                     !has_gemv_type(t->type) && n_elems * 2 <= (256 << 20);
    if (cacheable) {
        const auto it = f16_cache_.find(name);
        if (it != f16_cache_.end()) {
            if (env_.trace_stage) {
                std::fprintf(stderr, "stage %-40s CACHED\n", name.c_str());
            }
            return it->second;
        }
    }
    if (env_.trace_stage) {
        std::fprintf(stderr, "stage %-40s type %u %lld B cacheable %d\n", name.c_str(),
                     (unsigned) t->type, (long long) t->nbytes, cacheable ? 1 : 0);
    }
    timer_stage_.start();
    const int64_t n = nrows * k;
    void * dst = nullptr;
    if (cacheable) {
        // Long contexts fill VRAM: caching is an optimization, never a
        // reason to fail. Fall back to the per-call staging buffer
        // (try_device clears the out-of-memory error, which the next kernel
        // wrapper's hipGetLastError() would otherwise report as its own).
        dst = mem_.try_device((size_t) n * 2);
        if (dst == nullptr) {
            cacheable = false;
            dst = stage_scratch((size_t) n * 2);
        }
    } else {
        dst = stage_scratch((size_t) n * 2);
    }
    if (env_.trace_alloc) {
        std::fprintf(stderr, "stage %-40s %10lld elems  ne=[", name.c_str(), (long long) n);
        for (const uint64_t d : t->ne) {
            std::fprintf(stderr, "%llu,", (unsigned long long) d);
        }
        std::fprintf(stderr, "] type=%u\n", t->type);
    }
    // Repacked weights straight from their layout, at the bandwidth bound.
    // IQ1_M is repacked too since #275: the GGUF-block dequant this used to
    // run on its tile bytes decoded garbage (#341). The GGUF path is only for
    // a tensor without a repacked layout.
    const auto g = gems_.find(name);
    const bool ok = g != gems_.end() && !g->second.gguf
                        ? omph::kernels::dequant_repacked(g->second.type,
                                                          static_cast<const uint8_t *>(weight_ptr_.at(name)),
                                                          dst, g->second.rows, g->second.k, nullptr,
                                                          row0, nrows)
                        : omph::kernels::dequantize(t->type,
                                                    static_cast<const uint8_t *>(raw_bytes(name)) +
                                                        row0 * (int64_t) (t->nbytes / n_rows),
                                                    dst, n, true, nullptr);
    if (!ok) {
        throw std::runtime_error("dequant failed for " + name);
    }
    timer_stage_.stop(t_stage_);
    if (cacheable) {
        f16_cache_[name] = dst;
    }
    return dst;
}

Runner::Mat Runner::resolve(const std::string & name) const {
    Mat m;
    m.name = name;
    const bool dft = name.rfind("dflash.", 0) == 0;
    m.t = dft ? (dft_file_ != nullptr ? dft_file_->tensor(name.substr(7)) : nullptr) : file_.tensor(name);
    const auto at = weight_ptr_.find(name);
    if (m.t != nullptr && at != weight_ptr_.end()) {
        m.dev = at->second;
    }
    const auto g = gems_.find(name);
    if (g != gems_.end()) {
        m.gemv = &g->second;
    }
    return m;
}

// An f32 vector in the image, or null when the file does not have it.
const float * Runner::resolve_f32(const std::string & name) const {
    return static_cast<const float *>(resolve(name).dev);
}

void Runner::resolve_layers() {
    layers_.resize((size_t) h_.n_layer);
    for (int64_t il = 0; il < h_.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        LayerWeights & L = layers_[(size_t) il];
        L.recurrent = file_.tensor(p + "ssm_a") != nullptr;
        if (h_.qwen4()) {
            // qwen4exp has no layer norms: hyper-connections wrap every
            // sub-layer and the final head (#573).
            L.hc_attn_norm = resolve_f32(p + "hc_attn_norm.weight");
            L.hc_ffn_norm = resolve_f32(p + "hc_ffn_norm.weight");
            L.hc_attn_down = resolve(p + "hc_attn_down.weight");
            L.hc_attn_up = resolve(p + "hc_attn_up.weight");
            L.hc_ffn_down = resolve(p + "hc_ffn_down.weight");
            L.hc_ffn_up = resolve(p + "hc_ffn_up.weight");
            const Mat ai = resolve(p + "hc_attn_inject.weight");
            const Mat fi = resolve(p + "hc_ffn_inject.weight");
            // The inject rows are dequantized to f32 once: 4 rows is below the
            // tile GEMM's minimum (#573).
            const auto inject_f32 = [&](const Mat & m) -> const float * {
                if (m.t->type == 0) {
                    return static_cast<const float *>(m.dev);
                }
                float * w = static_cast<float *>(mem_.device((size_t) numel(*m.t) * 4));
                if (!omph::kernels::dequantize(m.t->type, m.dev, w, numel(*m.t), false, nullptr)) {
                    throw std::runtime_error("cannot dequantize the inject rows in " + p);
                }
                return w;
            };
            if (L.hc_attn_norm == nullptr || L.hc_ffn_norm == nullptr ||
                L.hc_attn_down.t == nullptr || L.hc_attn_up.t == nullptr ||
                L.hc_ffn_down.t == nullptr || L.hc_ffn_up.t == nullptr ||
                ai.t == nullptr || fi.t == nullptr) {
                throw std::runtime_error("hyper-connection tensors missing in " + p);
            }
            L.hc_attn_inject = inject_f32(ai);
            L.hc_ffn_inject = inject_f32(fi);
            if (h_.is_ple(il)) {
                L.ple_key = resolve(p + "ple_key.weight");
                L.ple_value = resolve(p + "ple_value.weight");
                L.ple_norm_key = resolve_f32(p + "ple_norm_key.weight");
                L.ple_norm_query = resolve_f32(p + "ple_norm_query.weight");
                L.ple_norm_conv = resolve_f32(p + "ple_norm_conv.weight");
                const Mat conv = resolve(p + "ple_conv1d.weight");
                if (L.ple_key.t == nullptr || L.ple_value.t == nullptr ||
                    L.ple_norm_key == nullptr || L.ple_norm_query == nullptr ||
                    L.ple_norm_conv == nullptr || conv.t == nullptr || ple_tb_ == nullptr) {
                    throw std::runtime_error("per-layer embedding tensors missing in " + p);
                }
                if (conv.t->type == 0) {
                    L.ple_conv_w = static_cast<const float *>(conv.dev);
                } else {
                    // the GGUF keeps the conv kernel as F16; the kernel reads f32,
                    // and f16 -> f32 is exact (#573)
                    float * wf = static_cast<float *>(mem_.device((size_t) numel(*conv.t) * 4));
                    if (!omph::kernels::dequantize(conv.t->type, conv.dev, wf, numel(*conv.t), false,
                                                   nullptr)) {
                        throw std::runtime_error("cannot dequantize " + p + "ple_conv1d.weight");
                    }
                    L.ple_conv_w = wf;
                }
            }
            if (!L.recurrent && il < (int64_t) h_.compress_ratio.size() && h_.compress_ratio[(size_t) il] > 0) {
                L.index_q = resolve(p + "indexer.q_proj.weight");
                L.index_k = resolve(p + "indexer.k_proj.weight");
                L.index_q_norm = resolve_f32(p + "indexer.q_norm.weight");
                L.index_k_norm = resolve_f32(p + "indexer.k_norm.weight");
                if (L.index_q.t == nullptr || L.index_k.t == nullptr ||
                    L.index_q_norm == nullptr || L.index_k_norm == nullptr) {
                    throw std::runtime_error("QSA indexer tensors missing in " + p);
                }
            }
        } else {
            L.attn_norm = resolve_f32(p + "attn_norm.weight");
            L.post_norm = resolve_f32(p + "post_attention_norm.weight");
            if (L.attn_norm == nullptr || L.post_norm == nullptr) {
                throw std::runtime_error("missing layer norms in " + p);
            }
        }
        if (h_.moe()) {
            // The routed experts' weights are a flat block array per tensor
            // (the expert is the outermost dimension: quant_rows counts
            // ne[1] x ne[2] rows, #491).
            L.ffn_gate_inp = resolve(p + "ffn_gate_inp.weight");
            L.ffn_gate_exps = resolve(p + "ffn_gate_exps.weight");
            L.ffn_up_exps = resolve(p + "ffn_up_exps.weight");
            L.ffn_down_exps = resolve(p + "ffn_down_exps.weight");
            L.ffn_gate_inp_shexp = resolve_f32(p + "ffn_gate_inp_shexp.weight");
            L.ffn_gate_shexp = resolve(p + "ffn_gate_shexp.weight");
            L.ffn_up_shexp = resolve(p + "ffn_up_shexp.weight");
            L.ffn_down_shexp = resolve(p + "ffn_down_shexp.weight");
            if (L.ffn_gate_inp.t == nullptr || L.ffn_gate_exps.t == nullptr ||
                L.ffn_up_exps.t == nullptr || L.ffn_down_exps.t == nullptr ||
                L.ffn_gate_inp_shexp == nullptr || L.ffn_gate_shexp.t == nullptr ||
                L.ffn_up_shexp.t == nullptr || L.ffn_down_shexp.t == nullptr) {
                throw std::runtime_error("MoE FFN tensors missing in " + p);
            }
        } else {
            L.ffn_up = resolve(p + "ffn_up.weight");
            L.ffn_gate = resolve(p + "ffn_gate.weight");
            L.ffn_down = resolve(p + "ffn_down.weight");
        }
        if (L.recurrent) {
            L.dt_bias = resolve_f32(p + "ssm_dt.bias");
            L.ssm_a = resolve_f32(p + "ssm_a");
            L.ssm_norm = resolve_f32(p + "ssm_norm.weight");
            L.conv_w = resolve_f32(p + "ssm_conv1d.weight");
            const Mat wb = resolve(p + "ssm_beta.weight");
            const Mat wa = resolve(p + "ssm_alpha.weight");
            if (L.dt_bias == nullptr || L.ssm_a == nullptr || L.ssm_norm == nullptr ||
                L.conv_w == nullptr || wb.t == nullptr || wa.t == nullptr ||
                wb.t->type != wa.t->type) {
                throw std::runtime_error("delta-net tensors missing in " + p +
                                         " (ssm_beta / ssm_alpha)");
            }
            if (wb.t->type == 0 || wb.t->type == 30) {
                L.w_beta = static_cast<const uint16_t *>(wb.dev);
                L.w_alpha = static_cast<const uint16_t *>(wa.dev);
                L.ssm_ab_f32 = wb.t->type == 0;
            } else {
                // qwen4exp's pair is Q8_0 (#573): the delta rule reads f32, so
                // dequantize both once at load, exactly (Q8_0 -> f32 is lossless)
                const int64_t nb = numel(*wb.t);
                const int64_t na = numel(*wa.t);
                float * b = static_cast<float *>(mem_.device((size_t) nb * 4));
                float * a = static_cast<float *>(mem_.device((size_t) na * 4));
                if (!omph::kernels::dequantize(wb.t->type, wb.dev, b, nb, false, nullptr) ||
                    !omph::kernels::dequantize(wa.t->type, wa.dev, a, na, false, nullptr) ||
                    hipDeviceSynchronize() != hipSuccess) {
                    throw std::runtime_error("cannot dequantize ssm_beta / ssm_alpha in " + p);
                }
                L.w_beta = reinterpret_cast<const uint16_t *>(b);
                L.w_alpha = reinterpret_cast<const uint16_t *>(a);
                L.ssm_ab_f32 = true;
            }
            L.attn_qkv = resolve(p + "attn_qkv.weight");
            L.attn_gate = resolve(p + "attn_gate.weight");
            L.ssm_out = resolve(p + "ssm_out.weight");
        } else {
            L.q_norm = resolve_f32(p + "attn_q_norm.weight");
            L.k_norm = resolve_f32(p + "attn_k_norm.weight");
            if (L.q_norm == nullptr || L.k_norm == nullptr) {
                throw std::runtime_error("QK norms missing in " + p);
            }
            L.attn_q = resolve(p + "attn_q.weight");
            L.attn_k = resolve(p + "attn_k.weight");
            L.attn_v = resolve(p + "attn_v.weight");
            L.attn_output = resolve(p + "attn_output.weight");
        }
    }
    if (mtp_) {
        const std::string p = "blk." + std::to_string(h_.n_layer) + ".";
        LayerWeights & L = mtp_L_;
        if (h_.qwen4()) {
            // the MTP block is a hyper-connection block too (#573)
            L.hc_attn_norm = resolve_f32(p + "hc_attn_norm.weight");
            L.hc_ffn_norm = resolve_f32(p + "hc_ffn_norm.weight");
            L.hc_attn_down = resolve(p + "hc_attn_down.weight");
            L.hc_attn_up = resolve(p + "hc_attn_up.weight");
            L.hc_ffn_down = resolve(p + "hc_ffn_down.weight");
            L.hc_ffn_up = resolve(p + "hc_ffn_up.weight");
            const Mat ai = resolve(p + "hc_attn_inject.weight");
            const Mat fi = resolve(p + "hc_ffn_inject.weight");
            const auto inject_f32 = [&](const Mat & m) -> const float * {
                if (m.t->type == 0) {
                    return static_cast<const float *>(m.dev);
                }
                float * w = static_cast<float *>(mem_.device((size_t) numel(*m.t) * 4));
                if (!omph::kernels::dequantize(m.t->type, m.dev, w, numel(*m.t), false, nullptr)) {
                    throw std::runtime_error("cannot dequantize the MTP inject rows");
                }
                return w;
            };
            if (L.hc_attn_norm == nullptr || L.hc_ffn_norm == nullptr ||
                L.hc_attn_down.t == nullptr || L.hc_attn_up.t == nullptr ||
                L.hc_ffn_down.t == nullptr || L.hc_ffn_up.t == nullptr ||
                ai.t == nullptr || fi.t == nullptr) {
                throw std::runtime_error("MTP hyper-connection tensors missing in " + p);
            }
            L.hc_attn_inject = inject_f32(ai);
            L.hc_ffn_inject = inject_f32(fi);
            mtp_head_gamma_ = resolve_f32(p + "nextn.hc_head_norm.weight");
            mtp_head_down_ = resolve(p + "nextn.hc_head_down.weight");
            mtp_head_up_ = resolve(p + "nextn.hc_head_up.weight");
            L.index_q = resolve(p + "indexer.q_proj.weight");
            L.index_k = resolve(p + "indexer.k_proj.weight");
            L.index_q_norm = resolve_f32(p + "indexer.q_norm.weight");
            L.index_k_norm = resolve_f32(p + "indexer.k_norm.weight");
        } else {
            L.attn_norm = resolve_f32(p + "attn_norm.weight");
            L.post_norm = resolve_f32(p + "post_attention_norm.weight");
        }
        L.q_norm = resolve_f32(p + "attn_q_norm.weight");
        L.k_norm = resolve_f32(p + "attn_k_norm.weight");
        L.attn_q = resolve(p + "attn_q.weight");
        L.attn_k = resolve(p + "attn_k.weight");
        L.attn_v = resolve(p + "attn_v.weight");
        L.attn_output = resolve(p + "attn_output.weight");
        if (h_.moe()) {
            // the second model's MTP block has a MoE FFN too (#496)
            L.ffn_gate_inp = resolve(p + "ffn_gate_inp.weight");
            L.ffn_gate_exps = resolve(p + "ffn_gate_exps.weight");
            L.ffn_up_exps = resolve(p + "ffn_up_exps.weight");
            L.ffn_down_exps = resolve(p + "ffn_down_exps.weight");
            L.ffn_gate_inp_shexp = resolve_f32(p + "ffn_gate_inp_shexp.weight");
            L.ffn_gate_shexp = resolve(p + "ffn_gate_shexp.weight");
            L.ffn_up_shexp = resolve(p + "ffn_up_shexp.weight");
            L.ffn_down_shexp = resolve(p + "ffn_down_shexp.weight");
        } else {
            L.ffn_up = resolve(p + "ffn_up.weight");
            L.ffn_gate = resolve(p + "ffn_gate.weight");
            L.ffn_down = resolve(p + "ffn_down.weight");
        }
        mtp_eh_ = resolve(p + "nextn.eh_proj.weight");
        mtp_enorm_ = resolve_f32(p + "nextn.enorm.weight");
        mtp_hnorm_ = resolve_f32(p + "nextn.hnorm.weight");
        if (h_.qwen4()) {
            if (mtp_head_gamma_ == nullptr || mtp_head_down_.t == nullptr ||
                mtp_head_up_.t == nullptr || mtp_eh_.t == nullptr || mtp_enorm_ == nullptr ||
                mtp_hnorm_ == nullptr || L.q_norm == nullptr || L.k_norm == nullptr ||
                L.attn_q.t == nullptr || L.ffn_gate_exps.t == nullptr) {
                throw std::runtime_error("the model has no complete MTP block (" + p + "nextn.*)");
            }
        } else {
            mtp_head_norm_ = resolve_f32(p + "nextn.shared_head_norm.weight");
            if (L.attn_norm == nullptr || L.post_norm == nullptr || L.q_norm == nullptr ||
                L.k_norm == nullptr || mtp_eh_.t == nullptr || mtp_enorm_ == nullptr ||
                mtp_hnorm_ == nullptr || mtp_head_norm_ == nullptr || L.attn_q.t == nullptr ||
                (h_.moe() ? L.ffn_gate_exps.t == nullptr : L.ffn_down.t == nullptr)) {
                throw std::runtime_error("the model has no complete MTP block (" + p + "nextn.*)");
            }
        }
    }
    if (h_.qwen4() && hipDeviceSynchronize() != hipSuccess) {
        throw std::runtime_error("qwen4exp: the load-time dequantizations failed");
    }
    head_ = resolve("output.weight");
    out_norm_ = resolve_f32("output_norm.weight");
    if (h_.qwen4()) {
        hc_head_norm_ = resolve_f32("output_hc_norm.weight");
        hc_head_down_ = resolve("output_hc_down.weight");
        hc_head_up_ = resolve("output_hc_up.weight");
        if (hc_head_norm_ == nullptr || hc_head_down_.t == nullptr || hc_head_up_.t == nullptr) {
            throw std::runtime_error("the final hyper-connection head is missing "
                                     "(output_hc_norm / output_hc_down / output_hc_up)");
        }
    }
    const omph::gguf::TensorInfo * te = file_.tensor("token_embd.weight");
    if (head_.t == nullptr || te == nullptr || embd_host_ == nullptr ||
        (out_norm_ == nullptr && hc_head_norm_ == nullptr)) {
        throw std::runtime_error("output.weight / output_norm / token_embd missing");
    }
    embd_type_ = te->type;
    embd_row_bytes_ = (int64_t) (te->nbytes / te->ne[1]);
}

// One f16 copy of every layer's router (#494): the gate is a small f32 GEMM
// per layer per chunk, and the per-expert scalar dot it replaced was 57 % of
// the second model's prefill. A one-off at load, ~1 MiB per layer.
void Runner::moe_router_f16() {
    // the stack's layers and the MTP block (#496: without its copy every
    // draft failed in the router)
    for (int64_t il = 0; il <= h_.n_layer; ++il) {
        LayerWeights & L = il < h_.n_layer ? layers_[(size_t) il] : mtp_L_;
        if (L.ffn_gate_inp.t == nullptr || L.ffn_gate_inp.dev == nullptr) {
            continue;
        }
        const int64_t n = numel(*L.ffn_gate_inp.t);
        L.gate_inp16 = mem_.device((size_t) n * 2);
        if (!omph::kernels::cast_f32_to_f16(static_cast<const float *>(L.ffn_gate_inp.dev),
                                            L.gate_inp16, n, nullptr)) {
            throw std::runtime_error("cannot convert the router to f16");
        }
    }
    if (hipDeviceSynchronize() != hipSuccess) {
        throw std::runtime_error("the router conversion failed");
    }
}

// The expert pointer tables (#512): one row of n_expert pointers per MoE
// layer and matrix kind, every kernel reads an expert through it. Without a
// cache (the experts fit) a row is base + e * per_expert, the addresses the
// kernels computed before; with one, experts 0..CAP-1 start in their own
// slots and the rest point at their pinned copies.
void Runner::moe_tables() {
    std::vector<LayerWeights *> ls;
    for (LayerWeights & L : layers_) {
        if (L.ffn_gate_exps.t != nullptr) {
            ls.push_back(&L);
        }
    }
    moe_log_tabs_ = (int64_t) ls.size();
    if (mtp_L_.ffn_gate_exps.t != nullptr) {
        ls.push_back(&mtp_L_);
    }
    const int64_t n = h_.n_expert;
    const bool cached = moe_cap_ < n;
    moe_eptr_host_.assign(ls.size() * 3 * (size_t) n, nullptr);
    moe_eptr_ = mem_.device(moe_eptr_host_.size() * sizeof(void *), "cannot allocate the expert tables");
    if (cached) {
        moe_tabs_.resize(ls.size());
    }
    for (size_t i = 0; i < ls.size(); ++i) {
        LayerWeights & L = *ls[i];
        L.moe_tab = (int) i;
        // where each expert went at load: position p < CAP is pool slot p,
        // p >= fixed is pinned index p - fixed
        const int blk = std::stoi(L.ffn_gate_exps.name.substr(4));
        const std::vector<int> & order = moe_order(blk);
        std::vector<int> pos((size_t) n);
        for (int64_t p = 0; p < n; ++p) {
            pos[(size_t) order[(size_t) p]] = (int) p;
        }
        Mat * kinds[3] = {&L.ffn_gate_exps, &L.ffn_up_exps, &L.ffn_down_exps};
        for (int k = 0; k < 3; ++k) {
            Mat & m = *kinds[k];
            const size_t pe = (size_t) (m.t->stored / (uint64_t) n);
            const auto * dev = static_cast<const uint8_t *>(m.dev);
            const auto it = expert_host_.find(m.name);
            const auto * host = it != expert_host_.end() ? static_cast<const uint8_t *>(it->second) : nullptr;
            if (cached && host == nullptr) {
                throw std::runtime_error(m.name + ": no pinned copy for the expert cache");
            }
            const void ** row = moe_eptr_host_.data() + (i * 3 + (size_t) k) * (size_t) n;
            for (int64_t e = 0; e < n; ++e) {
                const int64_t p = pos[(size_t) e];
                row[e] = cached && p >= moe_cap_ ? host + (size_t) (p - moe_fixed_) * pe : dev + (size_t) p * pe;
            }
            m.experts = static_cast<const void * const *>(moe_eptr_) + (i * 3 + (size_t) k) * (size_t) n;
            if (cached) {
                moe_tabs_[i].dev[k] = dev;
                moe_tabs_[i].host[k] = host;
                moe_tabs_[i].pe[k] = pe;
            }
        }
        if (cached) {
            MoeTab & c = moe_tabs_[i];
            c.blk = blk;
            c.slot_of.assign((size_t) n, -1);
            c.hidx.assign((size_t) n, -1);
            c.last.assign((size_t) n, 0);
            c.missed.assign((size_t) n, 0);
            c.count.assign((size_t) n, 0);
            for (int64_t e = 0; e < n; ++e) {
                const int64_t p = pos[(size_t) e];
                c.slot_of[(size_t) e] = p < moe_cap_ ? (int) p : -1;
                c.hidx[(size_t) e] = p >= moe_fixed_ ? (int) (p - moe_fixed_) : -1;
            }
            // the logged layers' LRU slots go to the pool of their layout (or
            // their own); the MTP block's are never updated
            if ((int64_t) i < moe_log_tabs_) {
                int pool = -1;
                for (size_t j = 0; j < i && !env_.moe_layer_lru; ++j) {
                    const LayerWeights & o = *ls[j];
                    if (o.ffn_gate_exps.t->type == L.ffn_gate_exps.t->type &&
                        o.ffn_up_exps.t->type == L.ffn_up_exps.t->type &&
                        o.ffn_down_exps.t->type == L.ffn_down_exps.t->type &&
                        moe_tabs_[j].pe[0] == c.pe[0] && moe_tabs_[j].pe[1] == c.pe[1] && moe_tabs_[j].pe[2] == c.pe[2]) {
                        pool = moe_tabs_[j].pool;
                        break;
                    }
                }
                if (pool < 0) {
                    pool = (int) moe_pools_.size();
                    moe_pools_.emplace_back();
                }
                c.pool = pool;
                MoePool & P = moe_pools_[(size_t) pool];
                for (int64_t s = moe_fixed_; s < moe_cap_; ++s) {
                    const int e = order[(size_t) s];
                    c.slot_of[(size_t) e] = (int) (moe_fixed_ + (int64_t) P.slot.size());
                    P.slot.emplace_back((int) i, (int) s);
                    P.owner.emplace_back((int) i, e);
                }
            }
        }
    }
    if (env_.timing && !moe_pools_.empty()) {
        std::fprintf(stderr, "expert cache: %zu LRU pools of %zu slots (#550)\n", moe_pools_.size(),
                     moe_pools_[0].slot.size());
    }
    if (hipMemcpy(moe_eptr_, moe_eptr_host_.data(), moe_eptr_host_.size() * sizeof(void *),
                  hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("cannot upload the expert tables");
    }
    // the tile-type shared experts' {gate, up} pairs and a zero id (#522):
    // their gate + up + SwiGLU run as a one-slot gemv_moe_gu
    std::vector<const void *> sh(ls.size() * 2 + 1, nullptr);
    moe_shexp_ptr_ = mem_.device(sh.size() * sizeof(void *), "cannot allocate the shared expert pairs");
    for (size_t i = 0; i < ls.size(); ++i) {
        LayerWeights & L = *ls[i];
        const Mat & g = L.ffn_gate_shexp;
        const Mat & u = L.ffn_up_shexp;
        if (g.gemv != nullptr && u.gemv != nullptr && !g.gemv->gguf && !u.gemv->gguf &&
            g.gemv->type == u.gemv->type && g.gemv->rows == u.gemv->rows && g.gemv->k == u.gemv->k) {
            sh[i * 2] = g.dev;
            sh[i * 2 + 1] = u.dev;
            L.shexp_gu = static_cast<const void * const *>(moe_shexp_ptr_) + i * 2;
        }
    }
    // the last entry, read as an int, is the one-slot call's expert id: 0
    moe_zero_id_ = static_cast<const void * const *>(moe_shexp_ptr_) + ls.size() * 2;
    if (hipMemcpy(moe_shexp_ptr_, sh.data(), sh.size() * sizeof(void *), hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("cannot upload the shared expert pairs");
    }
    if (cached) {
        moe_eptr_pin_ = mem_.host(moe_eptr_host_.size() * sizeof(void *), "cannot allocate the expert table staging");
        moe_log_ = static_cast<int *>(mem_.host((size_t) moe_log_tabs_ * kMoeLogTokens * h_.n_expert_used * sizeof(int),
                                                "cannot allocate the expert log"));
        if (hipEventCreateWithFlags(&moe_ev_log_, hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&moe_ev_up_, hipEventDisableTiming) != hipSuccess) {
            throw std::runtime_error("cannot create the expert cache's events");
        }
    }
}

// The expert counts file (#512): one line per MoE layer, "blk c0 c1 ...", the
// decode's picks of every expert. At load it orders each layer's experts, the
// most chosen first, so the fixed set is the measured hot one (by id without
// it); omph-run --moe-counts adds a run's picks to it.
void Runner::moe_load_counts(const std::string & path) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        int blk = -1;
        std::vector<int64_t> c((size_t) h_.n_expert, 0);
        ls >> blk;
        for (int64_t e = 0; e < h_.n_expert && ls; ++e) {
            ls >> c[(size_t) e];
        }
        if (blk < 0 || !ls) {
            throw std::runtime_error(path + ": a malformed line (expected a layer and " +
                                     std::to_string(h_.n_expert) + " counts)");
        }
        std::vector<int> order((size_t) h_.n_expert);
        for (int64_t e = 0; e < h_.n_expert; ++e) {
            order[(size_t) e] = (int) e;
        }
        // the most chosen first; a tie keeps the lower id
        std::stable_sort(order.begin(), order.end(),
                         [&](const int a, const int b) { return c[(size_t) a] > c[(size_t) b]; });
        moe_orders_[blk] = std::move(order);
    }
    if (env_.timing && !moe_orders_.empty()) {
        std::fprintf(stderr, "expert cache: the fixed set of %zu layers from %s\n", moe_orders_.size(),
                     path.c_str());
    }
}

const std::vector<int> & Runner::moe_order(const int blk) {
    const auto it = moe_orders_.find(blk);
    if (it != moe_orders_.end()) {
        return it->second;
    }
    if (moe_identity_.empty()) {
        moe_identity_.resize((size_t) h_.n_expert);
        for (int64_t e = 0; e < h_.n_expert; ++e) {
            moe_identity_[(size_t) e] = (int) e;
        }
    }
    return moe_identity_;
}

bool Runner::moe_trace_open(const std::string & path) {
    if (moe_tabs_.empty()) {
        return true;  // nothing is logged without the cache
    }
    moe_trace_ = std::fopen(path.c_str(), "wb");
    if (moe_trace_ == nullptr) {
        return false;
    }
    const int32_t head[2] = {(int32_t) moe_log_tabs_, (int32_t) h_.n_expert_used};
    std::fwrite(head, 4, 2, moe_trace_);
    for (int64_t tab = 0; tab < moe_log_tabs_; ++tab) {
        const int32_t blk = (int32_t) moe_tabs_[(size_t) tab].blk;
        std::fwrite(&blk, 4, 1, moe_trace_);
    }
    return true;
}

bool Runner::moe_save_counts(const std::string & path) const {
    std::map<int, std::vector<int64_t>> sum;
    {
        std::ifstream in(path);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            int blk = -1;
            std::vector<int64_t> c((size_t) h_.n_expert, 0);
            ls >> blk;
            for (int64_t e = 0; e < h_.n_expert && ls; ++e) {
                ls >> c[(size_t) e];
            }
            if (blk >= 0 && ls) {
                sum[blk] = std::move(c);
            }
        }
    }
    for (const MoeTab & t : moe_tabs_) {
        std::vector<int64_t> & c = sum[t.blk];
        c.resize((size_t) h_.n_expert, 0);
        for (int64_t e = 0; e < h_.n_expert; ++e) {
            c[(size_t) e] += t.count[(size_t) e];
        }
    }
    std::ofstream out(path);
    for (const auto & [blk, c] : sum) {
        out << blk;
        for (const int64_t v : c) {
            out << ' ' << v;
        }
        out << '\n';
    }
    return (bool) out;
}

// --- speculative decoding (#122) ---

void Runner::enable_speculation(const int64_t max_tokens) {
    if (spec_max_ > 0 || max_tokens <= 1) {
        return;
    }
    if (max_tokens > max_tokens_) {
        throw std::runtime_error("speculation: verification longer than the activations");
    }
    spec_max_ = max_tokens;
    const int64_t n_kh = h_.ssm_n_kh;
    const int64_t n_vh = h_.ssm_n_vh;
    const int64_t channels = 2 * n_kh * h_.ssm_s + h_.ssm_inner;
    const int64_t n_state = n_vh * h_.ssm_s * h_.ssm_s;
    int64_t n_rec = 0;
    rec_index_.assign((size_t) h_.n_layer, -1);
    for (int64_t il = 0; il < h_.n_layer; ++il) {
        if (state_cur_[(size_t) il] != nullptr) {
            rec_index_[(size_t) il] = n_rec++;
        }
    }
    auto * alt = static_cast<__half *>(
        mem_.device((size_t) std::max<int64_t>(n_rec, 1) * n_state * 2,
                    "out of VRAM (speculation states)"));
    for (int64_t il = 0; il < h_.n_layer; ++il) {
        if (rec_index_[(size_t) il] >= 0) {
            state_alt_[(size_t) il] = alt + rec_index_[(size_t) il] * n_state;
        }
    }
    replay_pool_ = mem_.device((size_t) std::max<int64_t>(n_rec, 1) * max_tokens *
                               omph::kernels::gdn_replay_floats(n_vh, n_kh) * 4);
    conv_hist_pool_ = mem_.device((size_t) std::max<int64_t>(n_rec, 1) *
                                  (h_.ssm_conv_k - 1 + max_tokens) * channels * 4);
    if (kv_q8q4_ && kv_window_ > 0) {
        const int64_t n_kv = (int64_t) std::count_if(kv_index_.begin(), kv_index_.end(),
                                                     [](int64_t k) { return k >= 0; });
        // A verification saves at most its own T <= spec_max_ rows per layer,
        // in a compact buffer indexed by the verification's position (#342):
        // the full-ring copy this used to be cost ~33 MiB at window 512, held
        // for the whole run, for 16 rows of use.
        const size_t backup = (size_t) n_kv * (size_t) spec_max_ * h_.n_head_kv * h_.head_dim * 2;
        ring_backup_k_ = mem_.device(backup, "out of VRAM (FP16-ring backup)");
        ring_backup_v_ = mem_.device(backup, "out of VRAM (FP16-ring backup)");
    }
    spec_keys_ = mem_.device((size_t) std::max<int64_t>(max_tokens, 1) * 8);
    // A verification brings every row back, also with --last-logits.
    if (last_logits_only_ || max_tokens > kHeadRows) {
        logits_ = mem_.device((size_t) std::max<int64_t>(max_tokens, kHeadRows) * h_.n_vocab * 4);
    }
}

bool Runner::verify(const std::vector<int32_t> & toks, const int64_t pos0,
                    std::vector<int32_t> & argmax, std::vector<float> * rows) {
    const int64_t T = (int64_t) toks.size();
    if (spec_max_ == 0 || T < 1 || T > spec_max_) {
        return fail("verify: speculation not enabled, or too many tokens");
    }
    const int64_t n_kv = (int64_t) std::count_if(kv_index_.begin(), kv_index_.end(),
                                                 [](int64_t k) { return k >= 0; });
    const int64_t row_bytes = h_.n_head_kv * h_.head_dim * 2;
    if (ring_backup_k_ != nullptr &&
        !omph::kernels::kv_ring_copy(kv_k16_, kv_v16_, ring_backup_k_, ring_backup_v_, n_kv,
                                     kv_ring_, pos0, spec_max_, 0, row_bytes, T, nullptr)) {
        return fail("verify: ring backup failed");
    }
    if (env_.spec_check && ring_backup_k_ != nullptr) {
        const size_t ring = (size_t) n_kv * kv_ring_ * row_bytes;
        check_ring_k_.resize(ring);
        check_ring_v_.resize(ring);
        if (hipMemcpy(check_ring_k_.data(), kv_k16_, ring, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(check_ring_v_.data(), kv_v16_, ring, hipMemcpyDeviceToHost) != hipSuccess) {
            return fail("verify: ring check copy failed");
        }
    }
    verifying_ = true;
    verify_tokens_ = T;
    verify_pos0_ = pos0;
    argmax.clear();
    verify_logits_.clear();
    verify_argmax_ = rows == nullptr ? &argmax : nullptr;
    std::vector<float> logits;
    const bool ok = forward(toks, logits, std::string(), pos0, true, nullptr);
    verifying_ = false;
    verify_argmax_ = nullptr;
    if (!ok) {
        return false;
    }
    if (rows != nullptr) {
        *rows = std::move(logits);
        return (int64_t) rows->size() == T * h_.n_vocab || fail("verify: logits missing");
    }
    if ((int64_t) argmax.size() == T) {
        return true;  // the device argmax ran (the GEMV Q4_K head)
    }
    argmax.resize((size_t) T);
    for (int64_t t = 0; t < T; ++t) {
        // the same rule as the device's packed argmax and the sampler's (#318)
        argmax[(size_t) t] = omph::model::argmax_finite(logits.data() + t * h_.n_vocab, h_.n_vocab);
    }
    verify_logits_ = std::move(logits);
    return true;
}

bool Runner::greedy_row(const int64_t t, std::vector<float> & row) {
    row.resize((size_t) h_.n_vocab);
    if (!verify_logits_.empty()) {
        const auto at = verify_logits_.begin() + (std::ptrdiff_t) (t * h_.n_vocab);
        std::copy(at, at + (std::ptrdiff_t) h_.n_vocab, row.begin());
        return true;
    }
    if (hipMemcpy(row.data(), static_cast<const float *>(logits_) + t * h_.n_vocab, (size_t) h_.n_vocab * 4,
                  hipMemcpyDeviceToHost) != hipSuccess) {
        return fail("greedy_row: copy failed");
    }
    return true;
}

void Runner::observe_draft(const int32_t * toks, const int64_t n) {
    if (env_.draft_vocab <= 0) {
        return;
    }
    for (int64_t i = 0; i < n; ++i) {
        draft_oov_ += ((toks[i] >= env_.draft_vocab ? 1.0 : 0.0) - draft_oov_) / 64.0;
    }
}

bool Runner::commit(const int64_t accepted, const int64_t drafts_accepted) {
    const int64_t T = verify_tokens_;
    if (T == 0 || accepted < 1 || accepted > T) {
        return fail("commit: no verification, or accepted out of range");
    }
    verify_logits_.clear();
    if (h_.qwen4() && (!ple_commit(accepted) || !qsa_commit(accepted))) {
        return false;
    }
    if ((int64_t) last_toks_.size() >= accepted) {
        observe_draft(last_toks_.data(), accepted);  // the verified tokens kept
    }
    // the drafts the model accepted, not the ones this run committed: an
    // end-of-generation can stop the run before some of them are kept (#340)
    const int64_t kept_drafts = drafts_accepted >= 0 ? drafts_accepted : accepted - 1;
    check_tokens_ = T;
    verify_tokens_ = 0;
    if (env_.spec_check && !check_replay()) {
        return false;
    }
    if (accepted == T) {
        for (int64_t il = 0; il < h_.n_layer; ++il) {
            if (rec_index_[(size_t) il] >= 0) {
                std::swap(state_cur_[(size_t) il], state_alt_[(size_t) il]);
            }
        }
        dflash_observe(kept_drafts);
        return dflash_tags_invalidate(verify_pos0_, T) && (!mtp_ || mtp_fill(accepted)) &&
               dflash_inject(verify_pos0_, accepted);
    }
    const int64_t n_kh = h_.ssm_n_kh;
    const int64_t n_vh = h_.ssm_n_vh;
    const int64_t channels = 2 * n_kh * h_.ssm_s + h_.ssm_inner;
    const int64_t n_conv_f = (h_.ssm_conv_k - 1) * channels;
    // every recurrent layer's state replay and conv tail in one launch (#255)
    omph::kernels::GdnRollback rb;
    for (int64_t il = 0; il < h_.n_layer; ++il) {
        const int64_t r = rec_index_[(size_t) il];
        if (r < 0) {
            continue;
        }
        if (rb.layers == omph::kernels::kGdnRollbackMax) {
            return fail("commit: too many recurrent layers");
        }
        // the verification flipped the conv buffers: the current one is its tail
        auto * conv_a = static_cast<float *>(states_[(size_t) il]);
        rb.state[rb.layers] = state_cur_[(size_t) il];
        rb.replay[rb.layers] = static_cast<const float *>(replay_pool_) +
                               r * spec_max_ * omph::kernels::gdn_replay_floats(n_vh, n_kh);
        rb.conv_hist[rb.layers] = static_cast<const float *>(conv_hist_pool_) +
                                  r * (h_.ssm_conv_k - 1 + spec_max_) * channels;
        rb.conv_dst[rb.layers] = conv_flip_[(size_t) il] ? conv_a + n_conv_f : conv_a;
        ++rb.layers;
    }
    if (rb.layers > 0 &&
        !omph::kernels::gdn_rollback(rb, accepted, n_vh, n_kh, h_.ssm_conv_k, channels, nullptr)) {
        return fail("commit: delta-net rollback failed");
    }
    if (ring_backup_k_ != nullptr) {
        const int64_t n_kv = (int64_t) std::count_if(kv_index_.begin(), kv_index_.end(),
                                                     [](int64_t k) { return k >= 0; });
        // The compact backup holds the verification's rows 0..T-1; restore the
        // rejected ones (accepted..T-1) to their ring slots (#342).
        if (!omph::kernels::kv_ring_copy(ring_backup_k_, ring_backup_v_, kv_k16_, kv_v16_, n_kv,
                                         spec_max_, accepted, kv_ring_, verify_pos0_ + accepted,
                                         h_.n_head_kv * h_.head_dim * 2, T - accepted, nullptr)) {
            return fail("commit: ring restore failed");
        }
        if (env_.spec_check) {
            // Every slot but those of the kept positions is back to its state
            // before the verification, byte for byte.
            const int64_t row = h_.n_head_kv * h_.head_dim * 2;
            std::vector<uint8_t> k(check_ring_k_.size()), v(check_ring_v_.size());
            if (hipMemcpy(k.data(), kv_k16_, k.size(), hipMemcpyDeviceToHost) != hipSuccess ||
                hipMemcpy(v.data(), kv_v16_, v.size(), hipMemcpyDeviceToHost) != hipSuccess) {
                return fail("commit: ring check copy failed");
            }
            for (int64_t l = 0; l < n_kv; ++l) {
                for (int64_t slot = 0; slot < kv_ring_; ++slot) {
                    bool kept = false;
                    for (int64_t i = 0; i < accepted; ++i) {
                        kept = kept || (verify_pos0_ + i) % kv_ring_ == slot;
                    }
                    const size_t off = (size_t) ((l * kv_ring_ + slot) * row);
                    if (!kept && (std::memcmp(k.data() + off, check_ring_k_.data() + off, row) != 0 ||
                                  std::memcmp(v.data() + off, check_ring_v_.data() + off, row) != 0)) {
                        std::fprintf(stderr, "spec check: ring slot %lld of layer %lld not restored\n",
                                     (long long) slot, (long long) l);
                        return false;
                    }
                }
            }
        }
    }
    dflash_observe(kept_drafts);
    if (std::getenv("OMPH_DFLASH_PROBE") != nullptr) {
        // #452: one line per verified block - the chain, what a tree would have
        // tried next to it, and the token the target actually produced at the
        // first rejected position (the correction, last_toks_[kept_drafts]).
        std::fprintf(stderr, "dfl_probe,%lld,%lld,%lld,%lld,%lld,%d,",
                     (long long) dfl_steps_, (long long) verify_pos0_, (long long) kept_drafts,
                     (long long) drafts_accepted, (long long) accepted,
                     kept_drafts < (int64_t) last_toks_.size() ? last_toks_[(size_t) kept_drafts] : -1);
        for (size_t i = 0; i < dfl_probe_second_.size(); ++i) {
            std::fprintf(stderr, "%s%zu:%d:%.4f", i ? " " : "", i, dfl_probe_second_[i],
                         i < dfl_probe_margin_.size() ? dfl_probe_margin_[i] : 0.0f);
        }
        std::fprintf(stderr, "\n");
    }
    return dflash_tags_invalidate(verify_pos0_, T) && (!mtp_ || mtp_fill(accepted)) &&
           dflash_inject(verify_pos0_, accepted);
}

// OMPH_SPEC_CHECK: the replay of all T recorded tokens onto the state the
// verification started from must give, bit for bit, the state gdn_step reached
// (the alternate buffer). Checked on every recurrent layer before commit()
// changes anything.
bool Runner::check_replay() {
    const int64_t n_kh = h_.ssm_n_kh;
    const int64_t n_vh = h_.ssm_n_vh;
    const size_t n_state = (size_t) n_vh * h_.ssm_s * h_.ssm_s;
    auto * scratch = static_cast<__half *>(lazy(&spec_check_scratch_, n_state * 2));
    std::vector<uint16_t> a(n_state), b(n_state);
    int64_t mismatched = 0;
    for (int64_t il = 0; il < h_.n_layer; ++il) {
        const int64_t r = rec_index_[(size_t) il];
        if (r < 0) {
            continue;
        }
        const float * rec = static_cast<const float *>(replay_pool_) +
                            r * spec_max_ * omph::kernels::gdn_replay_floats(n_vh, n_kh);
        if (hipMemcpy(scratch, state_cur_[(size_t) il], n_state * 2, hipMemcpyDeviceToDevice) !=
                hipSuccess ||
            !omph::kernels::gdn_replay(scratch, rec, check_tokens_, n_vh, n_kh, nullptr) ||
            hipMemcpy(a.data(), scratch, n_state * 2, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(b.data(), state_alt_[(size_t) il], n_state * 2, hipMemcpyDeviceToHost) !=
                hipSuccess) {
            return fail("spec check: replay failed");
        }
        if (std::memcmp(a.data(), b.data(), n_state * 2) != 0) {
            ++mismatched;
        }
    }
    if (mismatched > 0) {
        std::fprintf(stderr, "spec check: replay differs from gdn_step in %lld layers\n",
                     (long long) mismatched);
        return false;
    }
    return true;
}

} // namespace omph::model
