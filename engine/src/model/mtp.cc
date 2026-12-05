// Runner: the MTP draft head (blk.<n_layer>, #124; PLAN.md §12).
//
// As llama.cpp runs it (src/models/qwen35.cpp graph_mtp): at position p the
// block reads the pair (h_{p-1}, t_p), with h the target's output_norm(x) and
// h = 0 at p = 0:
//   x = eh_proj([enorm(embed(t_p)); hnorm(h_{p-1})])
//   x += attention(attn_norm(x))          (its own KV cache)
//   x += ffn(post_attention_norm(x))
//   g = shared_head_norm(x),  logits = output.weight g
// A second draft feeds g back as h. After every forward the runner keeps, the
// MTP KV gets the kept positions' pairs (the fill: K / V only).
#include "model/runner.hh"

#include "kernels/attn.hh"
#include "kernels/dequant.hh"
#include "kernels/elementwise.hh"
#include "kernels/gemv.hh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace omph::model {

// Rows for positions [pos0, pos0 + T) of the MTP window (#171): a call stays
// within the sinks or within the window (mtp_fill splits a prompt's chunk), or
// spans both while the window still starts right after the sinks. A fill that
// does not continue the window (a prompt's skipped part, a restore before it)
// starts a new one at pos0; a write past the last row first moves the last
// mtp_window_ positions before pos0 (draft rows included: a draft chain reads
// its earlier drafts) to the front of the window.
bool Runner::mtp_rows(const int64_t pos0, const int64_t T, const bool kv_only) {
    if (mtp_window_ == 0 || pos0 + T <= kMtpSink) {
        return true;  // row = position
    }
    if (pos0 >= kMtpSink && (pos0 < mtp_base_ || (kv_only && pos0 > mtp_next_))) {
        mtp_base_ = pos0;
        mtp_next_ = pos0;
    }
    if (kMtpSink + pos0 + T - mtp_base_ <= mtp_cap_) {
        return true;
    }
    const int64_t from = pos0 + T - mtp_window_;
    const int64_t n = pos0 - from;  // rows kept; the shift from - base > window >= n: no overlap
    const size_t attn_kv = (size_t) h_.n_head_kv * h_.head_dim;
    const size_t scales = (size_t) h_.n_head_kv * (h_.head_dim / 32) * 2;
    const int64_t src = from - mtp_base_;
    const auto move = [&](void * buf, const size_t row) {
        auto * b = static_cast<uint8_t *>(buf) + (size_t) kMtpSink * row;
        return n <= 0 || hipMemcpyAsync(b, b + (size_t) src * row, (size_t) n * row, hipMemcpyDeviceToDevice,
                                        nullptr) == hipSuccess;
    };
    if (!move(mtp_kq_, attn_kv) || !move(mtp_ks_, scales) || !move(mtp_vq_, attn_kv / 2) || !move(mtp_vs_, scales)) {
        return fail("mtp: window shift failed");
    }
    mtp_base_ = from;
    mtp_next_ = std::min(mtp_next_, pos0);
    return true;
}

// The cache row of position pos0 (#171).
int64_t Runner::mtp_row(const int64_t pos0) const {
    return mtp_window_ == 0 || pos0 < kMtpSink ? pos0 : kMtpSink + pos0 - mtp_base_;
}

void Runner::mtp_rewind(const int64_t pos) {
    if (mtp_window_ > 0 && pos < mtp_base_) {
        mtp_base_ = std::max(pos, kMtpSink);
    }
    mtp_next_ = std::min(mtp_next_, pos);
}

bool Runner::mtp_block(const int32_t * toks, const float * h_in, const int64_t pos0,
                       const int64_t T, const bool kv_only, int32_t * argmax,
                       std::vector<float> * logits, const ForwardInputs * in, const bool prefix_logits) {
    const int64_t ne = h_.n_embd;
    if (!mtp_ || T <= 0 || T > max_tokens_ || pos0 + T > max_seq_) {
        return fail("mtp: not enabled, or tokens out of range");
    }
    const LayerWeights & L0 = mtp_L_;
    if (!embed(toks, T, in, static_cast<float *>(cur_))) {  // an image row: its embedding (#160)
        return false;
    }
    if (h_.qwen4()) {
        // res_hc = eh_proj([enorm(e) over the hc streams; hnorm(h) once over hc*ne])
        if (!omph::kernels::qwen4_eh_input(static_cast<const float *>(cur_), h_in, mtp_enorm_,
                                           mtp_hnorm_, mtp_cat_, T, ne, h_.hc, (float) h_.eps,
                                           nullptr) ||
            !matmul(mtp_eh_, mtp_cat_, static_cast<float *>(x_), ne, 2 * ne, T * h_.hc) ||
            !mtp_rows(pos0, T, kv_only)) {
            return fail("mtp: input failed");
        }
        // the block's attention is one of the model's hyper-connection layers
        qsa_cur_ = nullptr;
        if (!hc_mix(L0.hc_attn_norm, L0.hc_attn_down, L0.hc_attn_up, L0.hc_attn_inject, T,
                    static_cast<float *>(mixed_), static_cast<float *>(hcinj_)) ||
            !omph::kernels::cast_f32_to_f16(static_cast<const float *>(mixed_), h16_, T * ne,
                                            nullptr)) {
            return fail("mtp: attention mix failed");
        }
        // the drafter's indexer (#573): the fill advances its pooled keys, a
        // draft selects the top blocks + tail for its one query
        if (mtp_qsa_) {
            if (!mtp_qsa_forward(L0, T, pos0, !kv_only)) {
                return false;
            }
            if (!kv_only) {
                qsa_cur_ = mtp_qsa_cur_;
                qsa_cur_stride_ = mtp_qsa_cur_stride_;
            }
        }
    } else {
        // [enorm(e); hnorm(h)] per token into ffn16_ (f16)
        auto * cat = static_cast<__half *>(ffn16_);
        for (int64_t t = 0; t < T; ++t) {
            float * e = static_cast<float *>(cur_) + t * ne;
            if (!omph::kernels::add_rms_norm_f16(e, nullptr, nullptr, mtp_enorm_, cat + t * 2 * ne,
                                                 1, ne, (float) h_.eps, nullptr) ||
                !omph::kernels::add_rms_norm_f16(h_in + t * ne, nullptr, nullptr, mtp_hnorm_,
                                                 cat + t * 2 * ne + ne, 1, ne, (float) h_.eps,
                                                 nullptr)) {
                return fail("mtp: input norms failed");
            }
        }
        if (!matmul(mtp_eh_, cat, static_cast<float *>(x_), ne, 2 * ne, T) ||
            !omph::kernels::add_rms_norm_f16(static_cast<const float *>(x_), nullptr, nullptr,
                                             mtp_L_.attn_norm, h16_, T, ne, (float) h_.eps,
                                             nullptr) ||
            !mtp_rows(pos0, T, kv_only)) {
            return fail("mtp: attention failed");
        }
    }
    // the window's row, RoPE at the position (image rows bring theirs)
    const int64_t row = mtp_row(pos0);
    const int64_t delta = rope_delta_;
    rope_delta_ += pos0 - row;
    const bool att = attn_layer(h_.n_layer, mtp_L_, T, row, kv_only);
    rope_delta_ = delta;
    qsa_cur_ = nullptr;
    if (!att) {
        return fail("mtp: attention failed");
    }
    if (kv_only) {
        mtp_next_ = std::max(mtp_next_, pos0 + T);
    }
    if (kv_only) {
        return true;
    }
    if (h_.qwen4()) {
        // the same HC combine/FFN/combine as a trunk layer
        if (!hc_combine(T, static_cast<const float *>(blk_), static_cast<const float *>(hcinj_))) {
            return false;
        }
        if (!hc_mix(L0.hc_ffn_norm, L0.hc_ffn_down, L0.hc_ffn_up, L0.hc_ffn_inject, T,
                    static_cast<float *>(mixed_), static_cast<float *>(hcinj_)) ||
            !omph::kernels::cast_f32_to_f16(static_cast<const float *>(mixed_), h16_, T * ne,
                                            nullptr) ||
            !moe_ffn(L0, T)) {
            return fail("mtp: ffn failed");
        }
        if (!hc_combine(T, static_cast<const float *>(cur_), static_cast<const float *>(hcinj_))) {
            return false;
        }
    } else {
    // x = ffn(post_norm(x + attn)) + (x + attn), as a stack layer
    const LayerWeights & L = mtp_L_;
    if (!omph::kernels::add_rms_norm_f16(static_cast<const float *>(blk_),
                                         static_cast<const float *>(x_),
                                         static_cast<float *>(resid_), L.post_norm, h16_, T, ne,
                                         (float) h_.eps, nullptr, h16lo_) ||
        // #496: the negation was lost in 0eb5aa0, so every draft "failed"
        !(h_.moe() ? moe_ffn(L, T)
                   : ((grouped(h16_, ne, T,
                              {{&L.ffn_up, ffn2_, h_.n_ff}, {&L.ffn_gate, ffn1_, h_.n_ff}}) ||
                      fork_join(
                          T,
                          [&] {
                              return matmul(L.ffn_up, h16_, static_cast<float *>(ffn2_), h_.n_ff, ne, T);
                          },
                          [&] {
                              return matmul(L.ffn_gate, h16_, static_cast<float *>(ffn1_), h_.n_ff, ne, T);
                          })) &&
                     omph::kernels::swiglu_f16(static_cast<const float *>(ffn1_),
                                               static_cast<const float *>(ffn2_), ffn16_, T * h_.n_ff,
                                               nullptr) &&
                     matmul(L.ffn_down, ffn16_, static_cast<float *>(cur_), ne, h_.n_ff, T))) ||
        !omph::kernels::add_out(static_cast<const float *>(cur_),
                                static_cast<const float *>(resid_), static_cast<float *>(x_),
                                T * ne, nullptr)) {
        return fail("mtp: ffn failed");
    }
    }
    if (argmax == nullptr && logits == nullptr) {
        return true;
    }
    // g = the head mix of the last row: the draft's logits, and the h of a
    // chained draft (qwen4: the block's raw HC residual, as in graph_mtp)
    if (h_.qwen4()) {
        if (!hc_mix(mtp_head_gamma_, mtp_head_down_, mtp_head_up_, nullptr, T,
                    static_cast<float *>(mixed_), nullptr) ||
            hipMemcpy(mtp_g_, static_cast<const uint8_t *>(x_) + (size_t) (T - 1) * mtp_h_size() * 4,
                      (size_t) mtp_h_size() * 4, hipMemcpyDeviceToDevice) != hipSuccess ||
            !omph::kernels::cast_f32_to_f16(static_cast<const float *>(mixed_) + (T - 1) * ne,
                                            h16_, ne, nullptr)) {
            return fail("mtp: head failed");
        }
    } else {
        const float * xl = static_cast<const float *>(x_) + (T - 1) * ne;
        if (!omph::kernels::rms_norm(xl, mtp_head_norm_, static_cast<float *>(mtp_g_), 1, ne,
                                     (float) h_.eps, 1.0f, nullptr) ||
            !omph::kernels::cast_f32_to_f16(static_cast<const float *>(mtp_g_), h16_, ne, nullptr)) {
            return fail("mtp: head failed");
        }
    }
    // A draft needs its argmax only, or -- sampled since #394 -- the rows the
    // proposal q is built from: over the first draft_vocab token ids, the
    // frequent ones, reading a fraction of the 682 MiB head (#217), while the
    // recent text stays inside them (draft_oov_). Validation (logits without
    // prefix_logits) and the other head types read it whole.
    const GemvEntry * hg = head_.gemv;
    const int64_t dv = draft_vocab_rows();  // OMPH_DRAFT_VOCAB in head tiles (#340)
    const int64_t nv = (logits == nullptr || prefix_logits) && dv > 0 && dv < h_.n_vocab && use_gemv_ &&
                               draft_oov_ < kDraftOovMax &&
                               hg != nullptr && has_gemv_type(hg->type) && hg->rows == h_.n_vocab
                           ? dv
                           : h_.n_vocab;
    // another type's prefix (the second model's Q6_K head, #496): the first nv
    // rows are the first nv / 16 tiles (or GGUF rows), a matrix of their own
    if (nv < h_.n_vocab
            ? !(hg->type == 12 ? omph::kernels::gemv_q4k_prefix(head_.dev, h16_, static_cast<float *>(logits_),
                                                                h_.n_vocab, nv, ne, gemv_stream_)
                               : gemv_one(hg->type, head_.dev, h16_, static_cast<float *>(logits_), nv, ne,
                                          gemv_stream_))
            : !matmul(head_, h16_, static_cast<float *>(logits_), h_.n_vocab, ne, 1)) {
        return fail("mtp: head failed");
    }
    if (logits != nullptr) {
        const size_t at = logits->size();
        logits->resize(at + (size_t) nv);
        if (hipMemcpy(logits->data() + at, logits_, (size_t) nv * 4,
                      hipMemcpyDeviceToHost) != hipSuccess) {
            return fail("mtp: logits copy failed");
        }
    }
    if (argmax != nullptr) {
        unsigned long long key = 0;
        if (!omph::kernels::argmax_f32(static_cast<const float *>(logits_), nv,
                                       static_cast<unsigned long long *>(argmax_key_), nullptr) ||
            hipMemcpy(&key, argmax_key_, sizeof(key), hipMemcpyDeviceToHost) != hipSuccess) {
            return fail("mtp: argmax failed");
        }
        *argmax = omph::kernels::argmax_key_index(key);
    }
    return true;
}

bool Runner::mtp_fill(const int64_t keep) {
    const int64_t ne = h_.n_embd;
    if (keep < 1 || keep > (int64_t) last_toks_.size()) {
        return fail("mtp fill: nothing to keep");
    }
    // a draft chain advanced the MTP indexer with speculative tokens: back to
    // the chain's start, then the fill advances it over the kept tokens
    if (mtp_qsa_bak_valid_) {
        mtp_qsa_raw_pos0_ = mtp_qsa_bak_pos0_;
        mtp_qsa_hist_ = mtp_qsa_bak_hist_;
        if (hipMemcpy(mtp_qsa_raw_, mtp_qsa_bak_, (size_t) mtp_qsa_hist_ * 128 * 4,
                      hipMemcpyDeviceToDevice) != hipSuccess) {
            return fail("mtp fill: qsa history restore failed");
        }
        mtp_qsa_bak_valid_ = false;
    }
    // h rows of the pairs: [h_{pos0-1}; h_{pos0} .. h_{pos0+keep-2}]
    const size_t row = (size_t) mtp_h_size() * 4;
    auto * hin = static_cast<uint8_t *>(mtp_hin_);
    if (hipMemcpy(hin, mtp_pending_, row, hipMemcpyDeviceToDevice) != hipSuccess ||
        (keep > 1 && hipMemcpy(hin + row, mtp_hlast_, row * (size_t) (keep - 1),
                               hipMemcpyDeviceToDevice) != hipSuccess) ||
        hipMemcpy(mtp_pending_, static_cast<const uint8_t *>(mtp_hlast_) + row * (keep - 1),
                  row, hipMemcpyDeviceToDevice) != hipSuccess) {
        return fail("mtp fill: h copy failed");
    }
    // a prompt fills only its sinks and its last window (#171; with images:
    // every row, the forward's image rows and M-RoPE positions are for [0, keep))
    const auto fill = [&](const int64_t a, const int64_t b) {  // rows [a, b) of the forward
        return a >= b || mtp_block(last_toks_.data() + a,
                                   static_cast<const float *>(mtp_hin_) + a * mtp_h_size(),
                                   last_pos0_ + a, b - a, true, nullptr, nullptr, inputs_);
    };
    if (inputs_ != nullptr || mtp_fill_from_ <= last_pos0_) {
        return fill(0, keep);
    }
    const int64_t sinks = std::clamp<int64_t>(kMtpSink - last_pos0_, 0, keep);
    return fill(0, sinks) && fill(std::clamp<int64_t>(mtp_fill_from_ - last_pos0_, sinks, keep), keep);
}

bool Runner::mtp_draft(const int32_t token, const int64_t pos, const int64_t k,
                       std::vector<int32_t> & drafts, std::vector<float> * logits,
                       const std::function<int32_t(float *, int64_t)> * pick, const bool prefix_logits) {
    drafts.clear();
    if (mtp_qsa_ && !mtp_qsa_bak_valid_) {
        mtp_qsa_bak_valid_ = true;
        mtp_qsa_bak_pos0_ = mtp_qsa_raw_pos0_;
        mtp_qsa_bak_hist_ = mtp_qsa_hist_;
        if (hipMemcpy(mtp_qsa_bak_, mtp_qsa_raw_, (size_t) mtp_qsa_hist_ * 128 * 4,
                      hipMemcpyDeviceToDevice) != hipSuccess) {
            return fail("mtp draft: qsa history backup failed");
        }
    }
    int32_t tok = token;
    const float * h = static_cast<const float *>(mtp_pending_);
    for (int64_t i = 0; i < k; ++i) {
        int32_t d = -1;
        const size_t at = logits != nullptr ? logits->size() : 0;
        if (!mtp_block(&tok, h, pos + i, 1, false, pick != nullptr ? nullptr : &d, logits, nullptr,
                       prefix_logits)) {
            return false;
        }
        if (pick != nullptr) {
            // the sampled draft (#394): the row is the proposal q, the chain
            // continues on the chosen token, not on the argmax
            d = (*pick)(logits->data() + at, (int64_t) logits->size() - (int64_t) at);
        }
        drafts.push_back(d);
        tok = d;
        h = static_cast<const float *>(mtp_g_);
    }
    return true;
}

} // namespace omph::model
