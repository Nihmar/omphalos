// The runner: weights in VRAM (repacked for the fused GEMVs), the activation
// buffers, the KV cache and the delta-net states, and the forward pass of the
// 64-layer stack (PLAN.md §12). One instance per model; not copyable.
//
// Split by concern (#100): runner.cc (load, buffers, weight resolution, the f16
// path), forward.cc (layer loop, lm_head), layers.cc (attention and delta-net
// blocks, KV cache), dispatch.cc (GEMV / GEMM dispatch).
#pragma once

#include "format/gguf.hh"
#include "kernels/attn.hh"
#include "model/hparams.hh"
#include "runtime/allocations.hh"
#include "runtime/matmul.hh"
#include "runtime/options.hh"
#include "runtime/scratch.hh"
#include "runtime/timing.hh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace omph::model {

using omph::runtime::PhaseTimer;
using omph::runtime::Scratch;

// What a forward reads besides token ids (#160): embedding rows that replace
// some tokens (an image's), and M-RoPE positions.
struct ForwardInputs {
    std::vector<int64_t> rows;     // indices into the tokens, ascending
    const float * embd = nullptr;  // rows.size() x n_embd, host memory
    std::vector<int32_t> mpos;     // tokens x 3 (t, h, w), or empty: text positions
};

class Runner {
    // A tensor repacked for a fused GEMV (PLAN.md §8.3).
    struct GemvEntry {
        size_t off = 0;
        size_t bytes = 0;
        int64_t rows = 0;
        int64_t k = 0;
        uint32_t type = 0;
        // The bytes are the GGUF blocks, not one of repack.hh's layouts (#492:
        // the legacy 32-wide types have a GEMV that reads them as they are)
        bool gguf = false;
    };

    // A weight matrix resolved once at load (#100): the hot path looks nothing
    // up by name.
    struct Mat {
        std::string name;
        const omph::gguf::TensorInfo * t = nullptr;  // null: not in the file
        const GemvEntry * gemv = nullptr;            // repacked for a fused GEMV
        const void * dev = nullptr;                  // its bytes in the weight image
        bool sliced = false;  // dev is one expert of a 3-D tensor (#493): the
                              // staged path must read from it, not by name
        // a routed expert tensor: n_expert device pointers, each expert's
        // slice in VRAM or in pinned host memory (#512)
        const void * const * experts = nullptr;
    };
    struct LayerWeights {
        bool recurrent = false;
        const float * attn_norm = nullptr;
        const float * post_norm = nullptr;
        // full attention
        const float * q_norm = nullptr;
        const float * k_norm = nullptr;
        Mat attn_q, attn_k, attn_v, attn_output;
        // gated delta net
        const float * dt_bias = nullptr;
        const float * ssm_a = nullptr;
        const float * ssm_norm = nullptr;
        const float * conv_w = nullptr;
        const uint16_t * w_beta = nullptr;   // BF16 rows, dotted inside gdn_step
        const uint16_t * w_alpha = nullptr;
        bool ssm_ab_f32 = false;  // the two are F32 (qwen35moe): the dot is #493
        Mat attn_qkv, attn_gate, ssm_out;
        // FFN
        Mat ffn_up, ffn_gate, ffn_down;
        // MoE FFN (qwen35moe, h_.moe(); the weights load here, the kernels are #493)
        Mat ffn_gate_inp;  // the router, F32 [n_embd, n_expert]
        void * gate_inp16 = nullptr;  // the same weights as f16 (#494)
        Mat ffn_gate_exps, ffn_up_exps, ffn_down_exps;  // [k, n_ff_exp, n_expert]
        int moe_tab = -1;  // its row of the expert tables and of moe_ids_ (#512)
        // a tile-type shared expert's {gate, up} as a one-expert table for
        // gemv_moe_gu (#522); null for the GGUF-block types
        const void * const * shexp_gu = nullptr;
        const float * ffn_gate_inp_shexp = nullptr;     // [n_embd]
        Mat ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
        // --- qwen4exp (#573) ---
        // Hyper-connections: `hc` residual streams, mixed through a low-rank
        // pair. hc_attn_norm / hc_ffn_norm are the grouped gammas ([ne, hc]).
        const float * hc_attn_norm = nullptr;
        const float * hc_ffn_norm = nullptr;
        Mat hc_attn_down, hc_attn_up;
        Mat hc_ffn_down, hc_ffn_up;
        // The inject rows (hc = 4) are dequantized to f32 at load: too few
        // rows for the tile GEMMs (#573).
        const float * hc_attn_inject = nullptr;
        const float * hc_ffn_inject = nullptr;
        // Per-layer embeddings (the layer in h_.ple_layers)
        Mat ple_key, ple_value;
        const float * ple_norm_key = nullptr;
        const float * ple_norm_query = nullptr;
        const float * ple_norm_conv = nullptr;
        const float * ple_conv_w = nullptr;
        // QSA indexer (the full-attention layers with a compress ratio)
        Mat index_q, index_k;
        const float * index_q_norm = nullptr;
        const float * index_k_norm = nullptr;
    };

public:
    // Loads the model at `path` and sizes the activations for chunks of up to
    // `max_tokens` tokens and the KV cache for `kv_capacity` positions (default:
    // max_tokens). `use_gemv` repacks the weights for the fused GEMVs (decode);
    // `last_logits_only` keeps the lm_head to one row.
    explicit Runner(const std::string & path, const int64_t max_tokens, const bool use_gemv,
                    const omph::runtime::EnvOptions & env, const bool last_logits_only = false,
                    const int64_t kv_capacity = 0, bool mtp = false, const std::string & dflash = "");

    // Memory is owned by mem_; the stream and the events are released here.
    ~Runner();

    // Adds this run's expert picks to the counts file at `path` (#512): the
    // next load of the model orders its fixed experts by them. False on a
    // write error; a model without the expert cache has nothing to add.
    bool moe_save_counts(const std::string & path) const;

    // Writes every logged decode step's expert picks to `path` (#550, for an
    // offline cache simulation): a header of int32 (tables, topk, then each
    // table's block), then per step int32 T and tables x T x topk ids. A step
    // whose log the cache skipped (a chunk, or the previous log unread) is not
    // in it. False when the file cannot be opened.
    bool moe_trace_open(const std::string & path);

    Runner(const Runner &) = delete;
    Runner & operator=(const Runner &) = delete;

    // want_logits = false runs the layers only (a prefill chunk whose logits
    // nobody reads): no final norm, no lm_head.
    // greedy (decode, --gemv): set to the argmax token computed on the device,
    // and the logits stay there (#102); -1 when this path did not run, and the
    // caller takes the argmax of `logits`.
    // `in` (#160): image embedding rows and M-RoPE positions; the MTP KV fill
    // after it reads them too.
    bool forward(const std::vector<int32_t> & toks, std::vector<float> & logits,
                 const std::string & trace_dir, const int64_t start_pos = 0,
                 const bool want_logits = true, int32_t * greedy = nullptr,
                 const ForwardInputs * in = nullptr);
    // Text RoPE position = cache position + delta (<= 0 after images, #160),
    // for every forward without M-RoPE positions, verification and draft.
    void set_rope_delta(int64_t delta) { rope_delta_ = delta; }
    // MTP window (#171): a prompt of n tokens fills the MTP KV for its last
    // window only; after a restore to position pos, the window holds nothing
    // past it (and starts over when pos is before it).
    void mtp_prompt(const int64_t n) { mtp_fill_from_ = mtp_window_ > 0 ? std::max(n - mtp_window_, kMtpSink) : 0; }
    // #449: the drafter's ring keeps dfl_swa_ rows, so a prompt's injection only
    // has to cover the rows from here on (the MTP block's window does the same,
    // #171). Set once per request, before its prefill chunks.
    void dflash_prompt(const int64_t n) { dfl_fill_from_ = dfl_swa_ > 0 ? std::max<int64_t>(n - dfl_swa_, 0) : 0; }
    void mtp_rewind(int64_t pos);

    const HParams & hparams() const { return h_; }

    // Starts a new sequence at position 0 without reloading: zeroes the
    // delta-net states, the conv tails and the MTP block's h (#152). The KV
    // caches need nothing: positions restart, and attention reads only the
    // positions the new sequence has written.
    bool reset_sequence();

    // --- sequence checkpoints (#158) ---
    // What a checkpoint holds: the state after the kept sequence that its next
    // tokens read and cannot rebuild from the KV caches — every delta-net
    // state and conv tail, the FP16 KV ring, the MTP block's h. The Q8/Q4 KV
    // (and the MTP KV) stay in VRAM: restoring is valid while the positions
    // below the checkpoint hold the same tokens as when it was saved.
    size_t checkpoint_bytes() const;
    // A pinned host buffer of checkpoint_bytes(), freed with the runner.
    void * checkpoint_alloc();
    bool checkpoint_save(void * host);
    bool checkpoint_restore(const void * host);

    // --- saved conversations (#179) ---
    // The quantized KV of positions [0, n) (the attention layers' and the MTP
    // block's) and the DFlash2 drafter's ring: with a checkpoint at m <= n, the
    // whole state of the sequence's first m tokens, whatever the caches held
    // since. kv_prefix_bytes is 0 when the KV is not the quantized cache
    // (OMPH_KV_F32 / OMPH_KV_HOST). The ring's entries past m are rewritten
    // before the drafter reads them (positions are injected in order).
    size_t kv_prefix_bytes(int64_t n) const;
    bool kv_prefix_save(void * host, int64_t n);
    // the first m of the n positions a buffer of kv_prefix_bytes(n) holds
    bool kv_prefix_restore(const void * host, int64_t n, int64_t m);

    // --- speculative decoding (#122) ---
    // Allocates what a verification of up to `max_tokens` tokens needs to be
    // rolled back (the alternate delta-net states, +151 MB, the replay records,
    // the conv histories, the FP16-ring backup). Call once, after construction.
    void enable_speculation(int64_t max_tokens);
    // Runs `toks` at positions pos0.. as one verification and returns every
    // row's greedy token in `argmax`. The caches and states then hold all of
    // them until commit() says how many to keep. With `logits` (speculative
    // sampling, #197) every row's logits come back instead (T x n_vocab, the
    // decode step's values bit for bit) and `argmax` stays empty.
    bool verify(const std::vector<int32_t> & toks, int64_t pos0, std::vector<int32_t> & argmax,
                std::vector<float> * logits = nullptr);
    // Row `t` of the logits the last greedy verification (or, with t = 0, the
    // last single-token greedy forward) took its argmax from, to the host: 1 MB,
    // for the constrained row whose device argmax is not a legal token. Valid
    // until the next call that computes logits.
    bool greedy_row(int64_t t, std::vector<float> & row);
    // Keeps the first `accepted` (1 .. T) tokens of the last verification:
    // swaps in the advanced states when all are kept, else replays the kept
    // prefix onto the old ones and restores the FP16-ring slots of the rest.
    // `drafts_accepted`: the drafts the verification accepted (-1: accepted-1,
    // the usual case where every committed token was verified). A run stopped
    // by an end-of-generation still accepted the drafts it did not commit, and
    // the drafter's keep rates must not count those as rejections (#340).
    bool commit(int64_t accepted, int64_t drafts_accepted = -1);
    // A request that unwinds between verify() and commit() (a thrown kernel
    // wrapper, bad_alloc) leaves the verification armed, with verify_argmax_
    // pointing at a caller's vector that is about to die: the generator's
    // unwind guard disarms it before starting over (#337).
    void abort_verification() {
        verifying_ = false;
        verify_tokens_ = 0;
        verify_argmax_ = nullptr;
        inputs_ = nullptr;
    }

    // --- MTP drafting (#124), with `mtp` set at construction ---
    // The MTP KV is filled automatically: after every forward the runner keeps
    // (prefill chunks, decode steps) and at commit(), for the kept tokens.
    // Drafts `k` tokens after `token` at position `pos` (the next position to
    // fill, i.e. the length of the kept sequence): the MTP block on
    // (h_{pos-1}, token), then chained on its own output. With `logits`, every
    // draft's logits row is appended to it (validation). `pick`, when given,
    // chooses each draft from its row instead of the argmax (sampled
    // speculation, #394): the chain continues on the chosen token, so the row
    // is the proposal distribution q of the token actually proposed.
    // `prefix_logits` keeps the rows to the draft vocabulary's prefix
    // (draft_vocab_rows) instead of the whole head; validation wants the whole
    // head.
    bool mtp_draft(int32_t token, int64_t pos, int64_t k, std::vector<int32_t> & drafts,
                   std::vector<float> * logits = nullptr,
                   const std::function<int32_t(float *, int64_t)> * pick = nullptr,
                   bool prefix_logits = false);

    // --- DFlash2 drafting (#245), with a drafter .omph given at construction ---
    // Its KV ring gets the kept tokens' target features like the MTP KV (after
    // every forward the runner keeps, and at commit()). Drafts up to
    // dflash_block() - 1 tokens after `token` at position `pos`: one pass of
    // the block [token, MASK...] and the selector's greedy path.
    bool dflash_on() const { return dfl_block_ > 0; }
    int64_t dflash_block() const { return dfl_block_; }  // the whole chain (1 + every block's masks)
    int64_t dflash_blocks() const { return dfl_blocks_; }
    bool dflash_draft(int32_t token, int64_t pos, int64_t k, std::vector<int32_t> & drafts);
    bool dflash_tags_invalidate(int64_t pos0, int64_t T);  // the cascade's rollback (#433)
    bool publish_block_rows(int64_t l, const float * bk, const float * bv, int64_t B, int64_t pos);
    // The next verification's drafts came from elsewhere (n-gram, #199): no length statistics.
    void dflash_no_draft() { dfl_drafted_ = 0; }
    int64_t spec_max() const { return spec_max_; }

    // A request's own drafter state: the draft-vocabulary switch, the keep
    // rates and the every-eighth-step counter start over, so the same seed
    // gives the same text on a fresh and on a warm server (#340).
    void draft_reset() {
        draft_oov_ = 0.0;
        dfl_steps_ = 0;
        dfl_drafted_ = 0;
        std::fill(dfl_keep_.begin(), dfl_keep_.end(), 1.0);  // optimistic, as at load
    }

    // OMPH_DRAFT_VOCAB rounded down to the head-tile height (#340): a length the
    // tiled GEMV refuses must not break every draft. 0: no truncation.
    int64_t draft_vocab_rows() const {
        return env_.draft_vocab > 0 ? env_.draft_vocab - env_.draft_vocab % 16 : 0;
    }

private:
    bool checkpoint_copy(void * host, bool save);
    bool kv_prefix_copy(void * host, int64_t n, int64_t m, bool save);
    // Final norm and lm_head of the T rows in h16_, into `logits` on the host
    // (or, with `greedy` on a single-token GEMV step, only the argmax). Returns
    // once the results are on the host.
    bool lm_head(const int64_t T, std::vector<float> & logits, int32_t * greedy);
    bool head_rows(const void * x16, int64_t T);

    // The first `rows` rows of logits_ to the host (synchronous).
    bool copy_logits(float * dst, const int64_t rows);

    // OMPH_CHECK_FINITE: scans the rows this call produced -- the host ones when
    // the head wrote them, else the device ones (the greedy argmax and the
    // verification paths) -- and fails on the first value that is not finite.
    bool check_logits_finite(const int64_t T, const std::vector<float> & logits);

    // lm head in vocab chunks, through the f16 dequant + GEMM path: the
    // whole f16 head (248k x 5120, 2.5 GB) would not fit. Writes (T, n_vocab)
    // to `out` on the host, one vocab chunk at a time.
    bool head_chunked(const void * x16, const int64_t T, float * out);

    // OMPH_PHASES: GPU time per phase since the last report. Each GEMV is timed
    // on its own stream, so GEMVs overlapped on the side stream count in full
    // and the gemv total can exceed the step.
    void report_phases();

    void step_event(hipEvent_t a, hipEvent_t b);

    // Returns false: every caller is a bool function that reports failure.
    static bool fail(const char * msg);

    // False for the tensors of the blocks past the stack (the MTP block).
    bool in_stack(const std::string & name) const;


    // il == n_layer is the MTP block (#124); kv_only writes K / V and stops.
    bool attn_layer(const int64_t il, const LayerWeights & L, const int64_t T,
                    const int64_t pos0, bool kv_only = false);

    bool gdn_layer(const int64_t il, const LayerWeights & L, const int64_t T);

    // --- qwen4exp (#573) ---
    // One hyper-connection mix: xn = grouped_norm(res, gamma); lo = silu(down
    // @ xn / hc); gate = up @ lo; h16_ + h16lo_ = mean over the streams of
    // xn * sigmoid(gate); hcinj_ = inject @ xn / hc.
    bool hc_mix(const float * gamma, const Mat & down, const Mat & up, const float * inject, int64_t T);
    // x_[t, s*ne + d] += hc_blk_[t*ne + d] * 2 * sigmoid(hcinj_[t*hc + s]).
    // Lazy: hc_mix or hc_flush does it.
    const float * hc_blk_ = nullptr;
    bool hc_flush(int64_t T);
    // The per-layer embedding of layer il: res_hc += gated + conv(gated).
    bool ple_layer(const LayerWeights & L, int64_t T, int64_t pos0, const int32_t * toks, int64_t at);
    // The PLE table's rows for this forward, dequantized into ple_emb (T x
    // n_heads*head_dim).
    bool ple_gather(const int32_t * toks, int64_t T, int64_t pos0, int64_t at);
    // The PLE conv history: reset at a new sequence, roll back after a
    // verification (the padded buffer still holds its rows).
    void ple_reset();
    bool ple_commit(const int64_t accepted);

    // --- QSA (#573) ---
    // The layer's indexer: raw keys for this call, the newly completed blocks
    // pooled (mean, norm, RoPE), the query scores and the top-k block mask the
    // main attention then reads. Returns false on any kernel failure.
    bool qsa_select(const int64_t il, const LayerWeights & L, const int64_t T, const int64_t pos0);
    void qsa_reset();
    // A verification's QSA state: back to the pre-verification one, then the
    // accepted prefix re-pooled from its saved raw keys (#573).
    bool qsa_commit(const int64_t accepted);
    // The MTP block's own indexer (#573): same pooled/selected machinery, one
    // layer and the MTP cache's full-window case (positions == rows).  It only
    // shapes drafts; the trunk verification decides every token.
    bool mtp_qsa_forward(const LayerWeights & L, int64_t T, int64_t pos0, bool select);
    void mtp_qsa_reset();
    bool mtp_qsa_ = false;
    int64_t mtp_qsa_blocks_ = 0;
    int64_t mtp_qsa_stride_ = 0;
    void * mtp_qsa_pool_ = nullptr;
    void * mtp_qsa_raw_ = nullptr;
    void * mtp_qsa_q_ = nullptr;
    void * mtp_qsa_scores_ = nullptr;
    void * mtp_qsa_mask_ = nullptr;
    int64_t mtp_qsa_raw_pos0_ = 0;
    int64_t mtp_qsa_hist_ = 0;
    const uint64_t * mtp_qsa_cur_ = nullptr;
    int64_t mtp_qsa_cur_stride_ = 0;
    void * mtp_qsa_bak_ = nullptr;  // (3 + kQsaSpecRows) x 128 f32: the draft start
    bool mtp_qsa_bak_valid_ = false;
    int64_t mtp_qsa_bak_pos0_ = 0;
    int64_t mtp_qsa_bak_hist_ = 0;

    // The mixture-of-experts FFN (#493): the routed experts and the shared one,
    // accumulated into cur_ for all T tokens. The routed gate runs once per
    // call, the experts one at a time (their weights are contiguous slices of
    // the 3-D tensor, so the existing GEMV / GEMM entry points take them by
    // pointer).
    bool moe_ffn(const LayerWeights & L, const int64_t T);
    // The prefill shape of the same (#494): one router pass for the chunk, the
    // rows gathered per expert, one expert's tokens per GEMM, then the
    // slot-ordered weighted sum.
    bool moe_ffn_batched(const LayerWeights & L, const int64_t T);
    // The routed gate's selection (#509): a GEMV for up to kMoeRouterGemvMax
    // tokens (a step, a verification: 32 rows since #555), the f16 GEMM above.
    static constexpr int64_t kMoeRouterGemvMax = 32;
    bool moe_route(const LayerWeights & L, const int64_t T);
    // This layer's selection: moe_ids_ keeps one T x topk row per MoE layer,
    // so a step's selections are all there at its end (#512).
    // expert e of a routed expert tensor, where the device tables point now
    const void * expert_ptr(const Mat & m, const int64_t e) const {
        return moe_eptr_host_[(size_t) (m.experts - static_cast<const void * const *>(moe_eptr_)) + (size_t) e];
    }
    int * moe_ids(const LayerWeights & L) const {
        return static_cast<int *>(moe_ids_) + (size_t) L.moe_tab * (size_t) moe_ids_stride_;
    }
    // The expert cache (#512). moe_tables() builds the pointer tables at load;
    // moe_cache_begin() runs before a forward's kernels: it turns the last
    // logged selection into LRU decisions (victims back to their pinned
    // copies, the new experts copied into their slots, then the table - all
    // in the compute stream's order, #513); moe_cache_log() copies a step's
    // selections (T <= kMoeLogTokens) back after its layers.
    static constexpr int64_t kMoeCacheSlots = 32;
    static constexpr int64_t kMoeLogTokens = 16;
    static constexpr int64_t kMoeAdmitSteps = 8;
    void moe_tables();
    void moe_load_counts(const std::string & path);
    const std::vector<int> & moe_order(int blk);
    bool moe_cache_begin();
    bool moe_cache_log(const int64_t T);
    // The shared expert of a MoE layer into y, one pass for the whole chunk
    // (#493); moe_finish adds the routed sum and the gated shared output (#522).
    bool moe_shared(const LayerWeights & L, const int64_t T, float * y);
    bool moe_finish(const LayerWeights & L, const int64_t T, const float * xo, const float * ysh);
    // The router's f16 weights, converted once at load (#494): the logits are
    // a plain f16 GEMM instead of a per-expert scalar f32 dot.
    void moe_router_f16();

    // One attention layer's slice of the quantized cache (indexed by attention
    // layer, kv_index_, not by model layer: 16 of the 64 layers have one).
    struct QuantKv {
        uint8_t * kq;
        void * ksc;
        uint8_t * vq;
        void * vsc;
        void * k16;
        void * v16;
    };
    QuantKv quant_kv(const int64_t il) const;

    // The cache an attention layer uses: Q8/Q4 (+ ring) or f32.
    struct KvView {
        bool quant = false;
        QuantKv q{};
        int64_t window = 0;
        int64_t ring = 0;
        bool k_q4 = false;
        float * k_f32 = nullptr;
        float * v_f32 = nullptr;
        int64_t layer = -1;  // the stack's layer (OMPH_KV_HOST staging), -1: the MTP block
    };
    KvView kv_view(int64_t il) const;

    // KV write + attention, on either the f32 cache (memcpy) or the Q8/Q4 one
    // (written by attn_prep); attention_gqa then reads either.
    bool attn_impl(const KvView & kv, int64_t pos0, int64_t T);

    // Runs `side` on the side stream and `main` on the default one, both after
    // everything issued so far; the default stream continues once both are done.
    // Without overlap (the default, and prefill) they simply run in order.
    template <typename Side, typename Main>
    bool fork_join(const int64_t T, Side && side, Main && main) {
        if (!overlap_ || T != 1) {
            return side() && main();
        }
        if (hipEventRecord(ev_fork_, nullptr) != hipSuccess ||
            hipStreamWaitEvent(side_, ev_fork_, 0) != hipSuccess) {
            return false;
        }
        gemv_stream_ = side_;
        const bool ok_side = side();
        gemv_stream_ = nullptr;
        const bool ok_main = main();
        return ok_side && ok_main && hipEventRecord(ev_join_, side_) == hipSuccess &&
               hipStreamWaitEvent(nullptr, ev_join_, 0) == hipSuccess;
    }

    // The GEMVs of one input (a layer's siblings: ffn_gate + ffn_up, attn_qkv +
    // attn_gate, attn_q + attn_k + attn_v) in one launch for a verification's
    // 4 tokens (#214): bit-identical to the members' own launches, ~6.6 us less
    // per launch removed. False, with nothing issued, when it does not apply
    // (another token count, a member without a grouped body, OMPH_NO_GROUP or
    // an ablation); the caller then runs the members itself.
    struct Sibling {
        const Mat * m;
        void * y;
        int64_t n_out;
    };
    bool grouped(const void * x16, int64_t k, int64_t T, std::initializer_list<Sibling> s);

    // An FFN whose up projection takes the fused GEMM (a prefill chunk): up's
    // GEMM writes f16(silu(gate) * up) into out16 directly, bit-identical to
    // up in f32 then swiglu_f16 (#221). up_swiglu_ok says whether it applies.
    bool up_swiglu_ok(const Mat & up, int64_t n_out, int64_t k, int64_t T) const;
    bool up_swiglu(const Mat & up, const void * x16, const float * gate, void * out16, int64_t n_out, int64_t k,
                   int64_t T);

    // One fused GEMV launch for a single token, dispatched on the GGUF type.
    static bool gemv_one(const int type, const void * w, const void * x, float * y,
                         const int64_t n_out, const int64_t k, hipStream_t st);

    // One matmul: the fused GEMV for single-token steps when it is available for
    // this tensor, the small-batch GEMV for a few tokens, otherwise the f16
    // dequant + GEMM path.
    bool matmul(const Mat & m, const void * x16, float * y, const int64_t n_out,
                const int64_t k, const int64_t T);

    // Keeps the side stream only if overlapping beats running in order (#132).
    void calibrate_overlap();
    // Times single-token steps and re-runs the calibration when they turn slow (#144).
    void watch_step_begin(int64_t T);
    void watch_step_end();

    // Allocates *p on first use (the f16-path buffers, #86).
    void * lazy(void ** p, const size_t bytes);
    // x16 through OMPH_TEST_Q8ACT's int8 round trip (#213), or x16 itself
    const void * q8_input(const void * x16, int64_t k, int64_t T);
    void * q8x_ = nullptr;

    // Device pointer to the original GGUF bytes of a tensor that was not
    // repacked (repacked ones are dequantized from their layout).
    const void * raw_bytes(const std::string & name);

    // Types that have a fused GEMV kernel: for these the f16 form is never worth
    // keeping (it would be two to four times the quantized size, and they are the
    // bulk of the model).
    static bool has_gemv_type(const uint32_t type);

    void * stage_scratch(size_t bytes);
    void * stage_w(const std::string & name, int64_t row0 = 0, int64_t nrows = -1);
    // The same, from a Mat's own pointer (an expert slice of a 3-D tensor, #493).
    void * stage_slice(const Mat & m, int64_t row0, int64_t nrows);
    int64_t stage_rows(int64_t n_out, int64_t k) const;

    Mat resolve(const std::string & name) const;

    // An f32 vector in the image, or null when the file does not have it.
    const float * resolve_f32(const std::string & name) const;

    void resolve_layers();

    const omph::runtime::EnvOptions env_;  // first: the other members' setup reads it
    omph::runtime::Allocations mem_;       // every device / pinned buffer below
    omph::gguf::File file_;
    HParams h_;
    bool use_gemv_ = false;
    omph::runtime::Linear linear_;  // the f16 WMMA GEMM (#132)
    PhaseTimer timer_stage_;
    PhaseTimer timer_gemm_;
    PhaseTimer timer_gemv_;
    PhaseTimer timer_block_;
    std::vector<std::pair<hipEvent_t, hipEvent_t>> t_gemv_;
    std::vector<std::pair<hipEvent_t, hipEvent_t>> t_stage_;
    std::vector<std::pair<hipEvent_t, hipEvent_t>> t_gemm_;
    std::vector<std::pair<hipEvent_t, hipEvent_t>> t_block_;
    // The actual pointer of every tensor in the weight images (#495): the
    // resident ones in the device image, the routed experts a MoE model cannot
    // fit in the host-mapped one.
    std::unordered_map<std::string, const void *> weight_ptr_;
    void * host_weights_ = nullptr;  // the host-mapped image (#495)
    size_t host_weight_bytes_ = 0;
    std::unordered_map<std::string, GemvEntry> gems_;
    std::vector<LayerWeights> layers_;  // resolved at load, by resolve_layers()
    Mat head_;
    const float * out_norm_ = nullptr;
    // --- qwen4exp (#573) ---
    // The final hyper-connection head replaces output_norm (there is none).
    const float * hc_head_norm_ = nullptr;
    Mat hc_head_down_, hc_head_up_;
    // Hyper-connection scratch (the mix's lo / gate), allocated at load.
    // One residual row is hc*ne values, so the mixes run kHcRows tokens at a
    // time instead of holding a 2048-token chunk's 80 KB per token (#578).
    static constexpr int64_t kHcRows = 512;
    void * xn_ = nullptr;      // (ple_hist_ + kHcRows) x hc*ne: the grouped norm, a prompt's PLE conv input
    void * hcg_ = nullptr;     // kHcRows x hc*ne: the up projection's gate
    void * hclo_ = nullptr;    // kHcRows x hc_low_rank
    void * hcinj_ = nullptr;   // T x hc
    // The per-layer embedding table stays in the file (10.7 GiB): one gather
    // of n_heads rows per token, read on demand (page cache) and dequantized.
    const omph::gguf::TensorInfo * ple_tb_ = nullptr;
    int64_t ple_row_bytes_ = 0;
    uint32_t ple_type_ = 0;
    void * ple_host_ = nullptr;      // pinned: the gathered quantized rows
    int64_t ple_cap_rows_ = 0;       // how many rows ple_host_ holds
    std::vector<int32_t> ple_rows_;  // the table rows of this forward
    void * hcx16_ = nullptr;         // kHcRows x hc*ne f16: the mix's input
    // QSA (qwen4exp's full-attention layers): a pooled key per block of
    // compress_ratio positions, the raw keys of the incomplete block, and the
    // per-query selection mask (#573).
    bool qsa_enabled_ = false;
    int64_t qsa_layers_ = 0;
    int64_t qsa_blocks_ = 0;         // pooled blocks the context can hold
    int64_t qsa_stride_ = 0;         // 64-bit words of a mask row
    std::vector<int64_t> qsa_slot_;  // layer -> its pooled region, -1: none
    void * qsa_pool_ = nullptr;      // qsa_layers_ x qsa_blocks_ x 128 f16
    void * qsa_raw_ = nullptr;       // (3 + T) x 128 f32: history + this call
    void * qsa_q_ = nullptr;         // T x 4 x 128 f32: indexer queries
    static constexpr int64_t kQsaGroup = 128;  // tokens scored per launch (#578)
    void * qsa_scores_ = nullptr;    // min(T, kQsaGroup) x qsa_blocks_ f32
    void * qsa_mask_ = nullptr;      // T x qsa_stride_ u64
    void * qsa_union_ = nullptr;     // ceil(T / 16) x qsa_stride_ u64: attention scratch (#578)
    int64_t qsa_raw_pos0_ = 0;       // position of qsa_raw_'s first row
    int64_t qsa_hist_ = 0;           // its rows before this call's keys
    // the state at the start of the forward: every layer's qsa_select reads
    // the same positions; the sequence's end is committed once after the loop
    int64_t qsa_fwd_pos0_ = 0;
    int64_t qsa_fwd_hist_ = 0;
    int64_t qsa_kpool_ = 0;
    const uint64_t * qsa_cur_ = nullptr;  // the mask attention reads, this layer
    int64_t qsa_cur_stride_ = 0;
    // verification rollback: per layer the pre-verification history rows and
    // the verification's raw keys, then the accepted prefix is re-pooled
    static constexpr int64_t kQsaSpecRows = 32;
    void * qsa_bak_ = nullptr;       // qsa_layers_ x (3 + kQsaSpecRows) x 128 f32
    bool qsa_bak_valid_ = false;
    int64_t qsa_bak_pre_pos0_ = 0;
    int64_t qsa_bak_pre_hist_ = 0;
    int64_t qsa_bak_t_ = 0;
    void * ple_pad_ = nullptr;       // (hist + kQsaSpecRows) x hc*ne: a verification's conv input + history
    void * ple_state_ = nullptr;     // hist x hc*ne: the conv history (persistent)
    int64_t ple_hist_ = 0;           // the history rows = (conv_kernel - 1) * ngram
    std::vector<int32_t> ple_prev_;  // the last n_gram-1 tokens, oldest first
    int64_t ple_prev_pos_ = -1;      // the position after the last of them
    bool ple_pending_ = false;       // a verification's PLE state awaits commit
    std::vector<int32_t> ple_pending_toks_;
    int64_t ple_pending_pos_ = 0;
    int64_t ple_prev_token(const int32_t * toks, int64_t i, int64_t pos0, int64_t s) const;
    bool ple_allocated_ = false;
    uint32_t embd_type_ = 0;
    int64_t embd_row_bytes_ = 0;
    Scratch scratch_;
    std::vector<void *> states_;  // per layer, into state_pool_; null for attention
    void * state_pool_ = nullptr;
    void * embd_host_ = nullptr;   // token_embd, raw GGUF bytes, pinned host memory
    // embed()'s token ids and gathered rows on the device, grown on demand (#223)
    int32_t * embd_ids_ = nullptr;
    void * embd_stage_ = nullptr;
    int64_t embd_cap_ = 0;
    bool last_logits_only_ = false;
    bool head_type_warned_ = false;  // lm_head on another type than Q4_K, said once
    static constexpr int64_t kHeadRows = 32;  // logits_ rows (multiple of 4)
    std::vector<int64_t> kv_index_;
    std::vector<char> conv_flip_;
    // --- MTP (#124) ---
    bool mtp_ = false;
    LayerWeights mtp_L_;        // blk.<n_layer>: an attention block + FFN
    Mat mtp_eh_;                // nextn.eh_proj: [enorm(embed); hnorm(h)] -> n_embd
    const float * mtp_enorm_ = nullptr;
    const float * mtp_hnorm_ = nullptr;
    const float * mtp_head_norm_ = nullptr;  // qwen35's shared_head_norm
    // qwen4exp's MTP head is a hyper-connection mix of its own (#573)
    const float * mtp_head_gamma_ = nullptr;
    Mat mtp_head_down_, mtp_head_up_;
    void * mtp_cat_ = nullptr;  // the eh_proj input: hc * T rows of 2*n_embd f16
    int64_t mtp_h_size() const { return h_.qwen4() ? h_.n_embd * h_.hc : h_.n_embd; }
    void * mtp_kq_ = nullptr;   // its own Q8/Q4 cache, no FP16 ring
    // The MTP cache as a window (#171): mtp_cap_ rows. The first kMtpSink rows
    // keep positions [0, kMtpSink) for good (the attention sinks: without them
    // drafts at 100k lost 7 % of the decode speed); row kMtpSink + r holds
    // position mtp_base_ + r (mtp_base_ >= kMtpSink), and positions up to
    // mtp_next_ are filled. When a write would pass the last row, the last
    // mtp_window positions move to the front of the window (no overlap: it holds
    // two windows). A prompt fills the MTP KV only for its sinks and from
    // mtp_fill_from_ (its last window); the drafts attend over sinks + window.
    static constexpr int64_t kMtpSink = 16;
    int64_t mtp_window_ = 0;  // 0: the whole context
    int64_t mtp_cap_ = 0;
    int64_t mtp_base_ = 0;
    int64_t mtp_next_ = 0;
    int64_t mtp_fill_from_ = 0;
    bool mtp_rows(int64_t pos0, int64_t T, bool kv_only);
    int64_t mtp_row(int64_t pos0) const;
    static constexpr size_t kMtpHeader = 3 * sizeof(int64_t);
    // the MTP rows a saved conversation of n positions holds (#179, #171)
    int64_t mtp_saved_rows(const int64_t n) const { return mtp_window_ > 0 ? mtp_cap_ : n; }
    void * mtp_ks_ = nullptr;
    void * mtp_vq_ = nullptr;
    void * mtp_vs_ = nullptr;
    void * mtp_h_ = nullptr;        // 1 + T h rows: h_{p-1} (from mtp_pending_), then the last forward's
    void * mtp_pending_ = nullptr;  // h of the last kept position (zeros at the start)
    void * mtp_g_ = nullptr;        // the MTP block's own normed output (chaining)
    std::vector<int32_t> last_toks_;
    // #217: the share of recent tokens (the prompt, the kept ones) outside the
    // drafts' vocabulary prefix, averaged over ~64 tokens. The drafts use the
    // prefix while it stays under kDraftOovMax: English and code sit at 0-2 %,
    // Italian at ~16 % (where a prefix draft misses too often to pay off).
    static constexpr double kDraftOovMax = 0.05;
    double draft_oov_ = 0.0;
    int64_t dfl_head_steps_ = 0;      // #453: draft steps and how many scored the whole head
    int64_t dfl_head_fallback_ = 0;
    void observe_draft(const int32_t * toks, int64_t n);
    int64_t last_pos0_ = 0;
    // The MTP block over T positions: embeddings of `toks`, h rows `h_in`,
    // positions pos0..; kv_only stops after the K / V write, `head` also runs
    // shared_head_norm + lm_head and returns the greedy token.
    bool mtp_block(const int32_t * toks, const float * h_in, int64_t pos0, int64_t T,
                   bool kv_only, int32_t * argmax = nullptr, std::vector<float> * logits = nullptr,
                   const ForwardInputs * in = nullptr, bool prefix_logits = false);
    // the inputs of the forward being run (#160); its M-RoPE positions on the device
    const ForwardInputs * inputs_ = nullptr;
    void * mpos_dev_ = nullptr;
    int64_t rope_delta_ = 0;
    // embeddings of tokens [0, T) into dst (n_embd f32 rows): token rows from
    // the table, image rows from `in`
    bool embed(const int32_t * toks, int64_t T, const ForwardInputs * in, float * dst);
    // The KV fill of the first `keep` tokens of the last forward.
    bool mtp_fill(int64_t keep);

    // DFlash2 (#245; model/dflash.cc). The drafter's tensors sit in the weight
    // image under "dflash." + their name.
    struct DflashLayer {
        const float * attn_norm = nullptr;
        const float * ffn_norm = nullptr;
        const float * q_norm = nullptr;
        const float * k_norm = nullptr;
        const float * attn_conv_base = nullptr;  // (n_embd, 2 taps, 2 sides)
        const float * ffn_conv_base = nullptr;
        Mat q, k, v, o, attn_conv, ffn_conv, gate, up, down;
    };
    void dflash_load();  // hyperparameters, tensors, buffers
    // The target features of rows [0, T) of the last forward into the ring at pos0..
    bool dflash_inject(int64_t pos0, int64_t T);
    bool dflash_layer(const DflashLayer & L, int64_t l, int64_t B, int64_t pos);
    std::unique_ptr<omph::gguf::File> dft_file_;
    int64_t dfl_block_ = 0;             // the chain: 0: no drafter
    int64_t dfl_blocks_ = 1;            // the chained trained blocks (#433)
    int64_t dfl_masks_ = 0;             // the masks per block
    int64_t dfl_publish_ = 0;           // rows to publish into the ring after a block pass (#433)
    std::vector<int64_t> dfl_capture_;  // target layers whose output is a feature, in feature order
    std::vector<DflashLayer> dfl_;
    Mat dfl_fc_, dfl_gate_w_;
    const float * dfl_enc_norm_ = nullptr;
    const float * dfl_out_norm_ = nullptr;
    const void * dfl_sel_prev_ = nullptr;  // repacked Q4_K, one 256-weight row per token
    const void * dfl_sel_next_ = nullptr;
    int32_t dfl_mask_ = 0;
    int64_t dfl_ne_ = 0;       // drafter width (5120)
    int64_t dfl_ff_ = 0;       // its FFN (17408)
    int64_t dfl_swa_ = 0;               // sliding window (2048) = ring slots
    int64_t dfl_swa_eff_ = 0;           // the attention window actually read (#417 follow-up)
    int64_t dfl_fill_from_ = 0;         // #449: the first prompt row the ring can still hold
    size_t dfl_ring_bytes_ = 0;  // each of dfl_ring_k_ / dfl_ring_v_
    int64_t dfl_group_ = 0;    // conv group size (16)
    float dfl_eps_ = 0.0f;
    float dfl_theta_ = 0.0f;
    void * dfl_feat_ = nullptr;    // (rows, n_capture * n_embd) f16: the last forward's features
    void * dfl_ring_k_ = nullptr;  // layers x slots x (8 x 128) f16
    void * dfl_ring_v_ = nullptr;
    int32_t * dfl_tags_ = nullptr; // slots: the position a slot holds (-1: none)
    void * dfl_bk_ = nullptr;      // the block's K / V (B, 8 x 128) f32
    void * dfl_bv_ = nullptr;
    void * dfl_dyn_ = nullptr;     // conv coefficients (B, 4 x groups) f32
    void * dfl_sgate_ = nullptr;   // selector gate (B, 256) f32
    void * dfl_attn_ws_ = nullptr; // attention partials
    void * dfl_logits_ = nullptr;  // (B - 1, n_vocab) f32
    int32_t * dfl_ids_ = nullptr;  // (B - 1, 16)
    float * dfl_vals_ = nullptr;
    float * dfl_scores_ = nullptr; // (B - 1, 16, 16)
    // Adaptive draft length: per draft position n, an average of "the first n
    // drafts were all kept" over the steps that drafted n; a step drafts the
    // positions above OMPH_DFLASH_KEEP, all of them every 8th step (exploring).
    std::vector<double> dfl_keep_;
    std::vector<int64_t> dfl_reach_;  // per-position observations (diagnostics, OMPH_DFLASH_DEBUG)
    std::vector<int64_t> dfl_kept_;
    int64_t dfl_drafted_ = 0;      // drafts of the last dflash_draft
    int64_t dfl_steps_ = 0;
    // #452's offline probe (OMPH_DFLASH_PROBE=1): the selector's top-2 successor
    // per position of the last block, its margin, and the draft chain - printed
    // next to what the verification then accepted.
    std::vector<int32_t> dfl_probe_second_;
    std::vector<float> dfl_probe_margin_;
    void dflash_observe(int64_t kept_drafts);
    std::vector<__half *> state_cur_;  // recurrent layers: the state the next step reads (f16, #273)
    std::vector<__half *> state_alt_;  // speculation: the buffer a verification writes
    std::vector<int64_t> rec_index_;  // recurrent layer -> 0.. (-1 for attention)
    int64_t spec_max_ = 0;            // 0: speculation off
    bool verifying_ = false;
    int64_t verify_tokens_ = 0;
    int64_t verify_pos0_ = 0;
    std::vector<float> verify_logits_;  // ... or, without the device argmax, its rows (greedy_row)
    std::vector<int32_t> * verify_argmax_ = nullptr;  // verify(): rows' tokens from lm_head
    void * spec_keys_ = nullptr;                      // their packed argmax keys (device)
    static constexpr int64_t kVerifyRowsMax = 32;
    void * replay_pool_ = nullptr;
    void * conv_hist_pool_ = nullptr;
    void * ring_backup_k_ = nullptr;
    void * ring_backup_v_ = nullptr;
    std::vector<uint8_t> check_ring_k_;  // OMPH_SPEC_CHECK: the rings before a verification
    std::vector<uint8_t> check_ring_v_;
    // OMPH_SPEC_CHECK: replaying all recorded tokens reproduces gdn_step's state.
    bool check_replay();
    int64_t check_tokens_ = 0;           // the T of the verification being checked
    void * spec_check_scratch_ = nullptr;
    int64_t max_seq_ = 0;
    int64_t max_tokens_ = 0;
    void * kv_k_ = nullptr;
    void * kv_v_ = nullptr;
    void * kv_kq_ = nullptr;
    void * kv_ks_ = nullptr;
    void * kv_vq_ = nullptr;
    void * kv_vs_ = nullptr;
    void * kv_k16_ = nullptr;
    void * kv_v16_ = nullptr;
    int64_t kv_window_ = 0;  // Q8/Q4 mode: 512 unless OMPH_KV_WINDOW says otherwise
    int64_t kv_ring_ = 0;    // the FP16 ring's slots: window + kKvRingExtra (#161)
    bool kv_q8q4_ = false;
    // K stored as Q4 per attention layer (#81, #175), and each layer's offset
    // into kv_kq_ (a Q4 layer's K takes half the bytes)
    std::vector<uint8_t> kv_k4_;
    std::vector<size_t> kv_kq_off_;
    // #409 step 3: the device cache holds only its first `kv_rows_` rows, and
    // rows at or beyond `kv_split_` (== kv_rows_ when the streaming mode is on,
    // 0 when it is off) are written to the write staging and published to the
    // host store instead. The store's own per-layer K offsets (over the whole
    // context) are kv_sh_kq_off_.
    int64_t kv_rows_ = 0;
    int64_t kv_split_ = 0;
    std::vector<size_t> kv_sh_kq_off_;
    void * kv_wstg_k_ = nullptr;  // one call's rows >= kv_split_, index row - pos0
    void * kv_wstg_ks_ = nullptr;
    void * kv_wstg_vq_ = nullptr;
    void * kv_wstg_vs_ = nullptr;
    int64_t kv_wstg_rows_ = 0;
    // #409 step 4: what the staged attention actually copies, and what the last
    // OMPH_TIMING print has already reported. The per-step delta is the traffic
    // a streaming decode pays (`kv stream:` next to `step gpu`).
    int64_t kv_stage_rows_ = 0;
    int64_t kv_stage_bytes_ = 0;
    int64_t kv_stage_groups_ = 0;
    int64_t kv_stage_rows_shown_ = 0;
    int64_t kv_stage_bytes_shown_ = 0;
    int64_t kv_stage_groups_shown_ = 0;
    // The store's per-layer pointers for a layer (the device's quant_kv for the
    // resident part, over the whole context for the store).
    struct HostKv {
        const uint8_t * kq;
        const uint8_t * ksc;
        const uint8_t * vq;
        const uint8_t * vsc;
    };
    HostKv host_kv(int64_t layer) const;
    // #409 step 1: the quantized cache's authoritative mirror in pinned host
    // RAM, laid out exactly like the device arrays (per layer: K at
    // kv_kq_off_, K scales, V, V scales with the same strides as the device),
    // so one layer's row range is four contiguous copies. Written row for row
    // by attn_prep's output, never read yet. The FP16 ring is not mirrored: it
    // is a device-side precision structure (#318), and so is the MTP block's
    // windowed cache (#171).
    bool kv_stream_ = false;
    void * kv_sh_kq_ = nullptr;
    void * kv_sh_ks_ = nullptr;
    void * kv_sh_vq_ = nullptr;
    void * kv_sh_vs_ = nullptr;
    void * kv_sh_scratch_ = nullptr;  // OMPH_KV_STREAM_CHECK: what is read back
    size_t kv_sh_scratch_bytes_ = 0;
    size_t kv_sh_bytes_ = 0;  // the store's total size (for the load report)    // Copies the rows [pos0, pos0 + T) of one attention layer's K, K scales, V
    // and V scales from the device cache into the mirror, and with
    // OMPH_KV_STREAM_CHECK compares them once more. `layer` is the stack's
    // attention layer; the f32 modes and the MTP block's cache are not mirrored.
    bool kv_stream_mirror(int64_t layer, const QuantKv & q, int64_t pos0, int64_t T);
    // #409 step 2 (OMPH_ATTN_SPLIT_GROUPS): the quantized decode / verification
    // attention run in groups of its fixed key splits, each group staged into
    // these buffers first -- the split range + staged base path end to end,
    // with the rows still coming from VRAM (step 3 makes them come from the
    // host store). The groups keep their global split indices, so the merge is
    // the same one and the result is bit-identical to the single call.
    int64_t kv_groups_ = 0;  // groups per call (0/1: the single call)
    void * kv_g_k_ = nullptr;
    void * kv_g_ks_ = nullptr;
    void * kv_g_vq_ = nullptr;
    void * kv_g_vs_ = nullptr;
    bool attn_splits_staged(const omph::kernels::KvCache & kv, int64_t layer, bool q8, int64_t t0,
                            int64_t n, int64_t seq, int64_t pos0, float scale);
    bool kv_host_ = false;  // f32 KV in pinned host RAM (validation reference)
    void * kv_stage_k_ = nullptr;
    // Overlap of independent GEMVs (#71): the decode forks a layer's sibling
    // projections onto side_ and joins before their consumers. Consecutive
    // kernels on one stream leave a gap between one's tail and the next one's
    // start that caps the GEMVs at ~80 % of the bandwidth; overlapped, they
    // reach ~96 % (omph-gemv-bench).
    hipStream_t side_ = nullptr;
    hipEvent_t ev_fork_{};
    hipEvent_t ev_join_{};
    hipStream_t gemv_stream_ = nullptr;  // where matmul's GEMVs go
    bool overlap_ = false;
    void * attn_work_ = nullptr;  // split-K partials of attention_gqa
    size_t attn_work_bytes_ = 0;
    void * kv_stage_v_ = nullptr;
    // OMPH_KV_HOST's per-layer staging (#316): one f32 copy of a layer's K and V,
    // so a call uploads only the rows it adds. The shared pair above is refilled
    // from row 0 for every layer of every call, because the layers overwrite each
    // other's rows -- 8 KiB per token per layer of PCIe traffic per call. A layer
    // gets one when a --ctx-sized pair fits in what is free after everything else
    // is allocated (host_stage decides, at the first call of that layer).
    struct HostStage {
        float * k = nullptr;
        float * v = nullptr;
        int64_t rows = 0;    // rows [0, rows) hold this layer's cache as staged
        bool tried = false;
    };
    std::vector<HostStage> kv_stage_;
    size_t kv_stage_budget_ = 0;
    bool kv_stage_budget_set_ = false;
    // The layer's own staging, or null to go through the shared buffers.
    HostStage * host_stage(int64_t il);
    // The shared pair, allocated at the first layer that has no pair of its
    // own (#342); returns its K half (the V half follows at `bytes`).
    void * kv_shared_stage(size_t bytes);
    void * dev_weights_ = nullptr;
    void * x_ = nullptr;
    void * cur_ = nullptr;
    void * resid_ = nullptr;
    void * blk_ = nullptr;
    void * h16_ = nullptr;
    void * fused_ = nullptr;
    void * z_ = nullptr;
    void * q_ = nullptr;
    void * gate_ = nullptr;
    void * k_ = nullptr;
    void * v_ = nullptr;
    void * ffn1_ = nullptr;
    void * ffn2_ = nullptr;
    void * ffn16_ = nullptr;
    int64_t ffn_n_ = 0;  // the FFN scratch width (n_ff, or the experts' on a MoE model)
    GemvEntry slice_gemv_;  // one expert's slice of a 3-D tensor, for the call in flight (#493)
    void * moe_ids_ = nullptr;   // MoE layers x tokens x topk int: the routed gate's selection (#493, #512)
    int64_t moe_ids_stride_ = 0;  // ints per layer row of moe_ids_
    // The expert cache (#512): CAP experts of every MoE layer in VRAM, the
    // first moe_fixed_ of them for good, pinned host copies of the others
    int64_t moe_cap_ = INT64_MAX;
    int64_t moe_fixed_ = 0;
    std::unordered_map<std::string, const void *> expert_host_;  // a cached tensor's pinned copies
    std::unordered_map<int, std::vector<int>> moe_orders_;  // per layer: the experts, hottest first
    std::vector<int> moe_identity_;
    void * moe_eptr_ = nullptr;                 // device: tables x 3 kinds x n_expert pointers
    void * moe_shexp_ptr_ = nullptr;            // device: per table {gate, up} of the shared expert, + one 0 id
    const void * moe_zero_id_ = nullptr;        // that 0 id
    std::vector<const void *> moe_eptr_host_;   // the same, as last uploaded
    void * moe_eptr_pin_ = nullptr;             // pinned staging of its upload
    struct MoeTab {
        const uint8_t * dev[3] = {};   // the slot pool of gate / up / down
        const uint8_t * host[3] = {};  // their pinned copies of experts fixed..n-1
        size_t pe[3] = {};             // bytes per expert
        int pool = -1;                 // its LRU slots' pool in moe_pools_
        std::vector<int> slot_of;      // per expert: its slot (fixed + pool index past the fixed), -1 if read from host
        std::vector<int> hidx;         // per expert: its pinned copy's index, -1 for a fixed one
        std::vector<int64_t> count;    // per expert: this run's logged picks
        int blk = -1;
        std::vector<int64_t> last;     // per expert: the last step that chose it
        std::vector<int64_t> missed;   // per expert: the last step it was read from host
    };
    std::vector<MoeTab> moe_tabs_;  // only for a cached model; the MTP layer is not logged
    // The LRU slots of the logged layers of one expert layout, shared (#550:
    // a layer gets the slots its recent picks claim; OMPH_MOE_LAYER_LRU, one
    // pool per layer). A slot is slot `s` of table `mem`'s pools, holding
    // expert `e` of table `tab`.
    struct MoePool {
        std::vector<std::pair<int, int>> slot;   // (mem, s)
        std::vector<std::pair<int, int>> owner;  // (tab, e)
    };
    std::vector<MoePool> moe_pools_;
    int64_t moe_log_tabs_ = 0;      // the logged tables (the stack's layers)
    int * moe_log_ = nullptr;       // pinned: moe_log_tabs_ x kMoeLogTokens x topk
    int64_t moe_log_T_ = 0;         // the tokens of the logged step, 0: none pending
    int64_t moe_clock_ = 0;
    hipEvent_t moe_ev_log_ = nullptr;
    hipEvent_t moe_ev_up_ = nullptr;  // the last table upload read moe_eptr_pin_
    std::FILE * moe_trace_ = nullptr;  // omph-run --moe-trace (#550)
    int64_t moe_misses_ = 0;   // OMPH_TIMING: selections read from host / all
    int64_t moe_selects_ = 0;
    void * moe_w_ = nullptr;     // tokens x topk float: its renormalized weights
    void * moe_down_ = nullptr;  // tokens x n_embd float: one expert's down output
    void * moe_xg_ = nullptr;    // tokens x n_embd f16: the gathered rows of one expert
    void * moe_xo_ = nullptr;    // tokens x topk x n_embd f32: the experts' down outputs
    void * moe_xgi_ = nullptr;   // tokens x topk int: the gather / store row indices
    void * moe_slot_ = nullptr;  // tokens x topk int: the slot of each gathered row
    void * moe_off_ = nullptr;   // n_expert + 1 int: the first gathered row per expert
    void * moe_cnt_ = nullptr;   // n_expert int: the rows per expert
    std::vector<int> moe_host_ids_;  // the selection, read back for the expert slices
    std::vector<int> moe_counts_;    // per-expert rows in the batched path
    void * moe_logits_ = nullptr;    // 2 x tokens x n_expert f32: the router's logits (hi, lo; #547)
    void * h16lo_ = nullptr;         // the MoE FFN input's f16 rounding error (#547)
    void * moe_act_ = nullptr;       // n_expert + 1 ints: the chosen experts' count, then their ids (#551)
    void * moe_cnt_max_ = nullptr;   // int: the largest per-expert count of a chunk
    // The delta-net's own scratch (#494): on an expert model the FFN scratch is
    // the experts' width, too small for the token-parallel / WY forms
    void * gdn_work_ = nullptr;
    void * gdn_wy_ = nullptr;
    void * logits_ = nullptr;
    void * argmax_key_ = nullptr;  // 8 bytes: the greedy decode's packed argmax (#102)
    void * tmp_logits_ = nullptr;
    void * head16_ = nullptr;
    size_t tmp_logits_bytes_ = 0;
    size_t head16_bytes_ = 0;
    std::map<std::string, void *> f16_cache_;  // into mem_
    size_t scratch_bytes_ = 0;    // the largest f16 weight slice (stage_rows)
    bool scratch_ready_ = false;  // allocated on first use (a weight without a decoder, #141)
    int64_t gemm_min_ = 0;        // tokens from which a --gemv runner uses the GEMM path
    // T tokens through the multi-token GEMVs: below gemm_min_, and always in a
    // speculative verification (up to 16 tokens), whose rows must equal the
    // single-token GEMV's bit for bit (#161, #244), or while a drafter runs its
    // block (<= 16 rows, #414: the f16 GEMM path would stage the head).
    bool gemv_path(const int64_t T) const {
        return use_gemv_ && T > 1 && (T < gemm_min_ || verifying_ || draft_gemv_);
    }
    bool draft_gemv_ = false;     // inside a drafter's block pass (#414)
    int64_t key_chunk_ = 0;       // attention keys per split, fixed for the run (#136)
    // side-stream watchdog (#144)
    static constexpr double kSlowStep = 1.35;
    static constexpr int kMaxRecalibrations = 8;
    hipEvent_t mon_a_ = nullptr;
    hipEvent_t mon_b_ = nullptr;
    bool mon_open_ = false;
    bool recal_pending_ = false;
    double step_ref_ = 0.0;       // slow average of the normal single-token steps, ms
    int slow_steps_ = 0;
    int recalibrations_ = 0;
    int64_t watched_steps_ = 0;
    hipStream_t test_bad_side_ = nullptr;  // OMPH_TEST_BAD_SIDE
};

} // namespace omph::model
