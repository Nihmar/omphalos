// Runner: qwen4exp's hyper-connections and per-layer embeddings (#573).
//
// A qwen4exp layer replaces the usual layer norm with `hc` residual streams
// (hyper-connections): a grouped RMS-norm per stream, a low-rank gate that
// mixes the streams into one, the sub-layer on that mixed stream, and a
// scatter back into every stream weighted by 2*sigmoid(inject). One layer
// also reads a 10.7 GiB table of n-gram hashed embeddings, gathered a few
// rows at a time and added to the residual.
#include "model/runner.hh"

#include "kernels/dequant.hh"
#include "kernels/elementwise.hh"
#include "kernels/gemv.hh"
#include "kernels/qsa.hh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace omph::model {

// The mixed stream of the T rows in x_ goes to h16_ (what the rounding
// dropped to h16lo_, which the expert router adds back, #547), the scatter
// weights to hcinj_ unless `inject` is null.
bool Runner::hc_mix(const float * gamma, const Mat & down, const Mat & up, const float * inject,
                    const int64_t T) {
    const int64_t ne = h_.n_embd;
    const int64_t hc = h_.hc;
    const int64_t lr = h_.hc_low_rank;
    const int64_t hcd = hc * ne;
    auto * xn = static_cast<float *>(xn_);
    const bool tiles = use_gemv_ && down.gemv != nullptr && up.gemv != nullptr && !down.gemv->gguf &&
                       !up.gemv->gguf && !env_.skip_gemv && env_.skip_gemv_type < 0;
    for (int64_t t0 = 0; t0 < T; t0 += kHcRows) {
        const int64_t n = std::min(kHcRows, T - t0);
        __half * y = static_cast<__half *>(h16_) + t0 * ne;  // holds lo (lr <= ne) until the mean
        const float * blk = hc_blk_ != nullptr ? hc_blk_ + t0 * ne : nullptr;
        auto * lo = static_cast<__half *>(h16lo_) + t0 * ne;
        // x += the pending block; xn[t, s*ne + d] = rms_norm over d of x[t, s*ne + d] * gamma[s*ne + d];
        // inj = inject @ xn / hc
        if (!omph::kernels::hc_pre(static_cast<float *>(x_) + t0 * hcd, blk, gamma, inject,
                                   static_cast<float *>(hcinj_) + t0 * hc, xn, hcx16_, n, ne, hc, (float) h_.eps,
                                   nullptr)) {
            return fail("hyper-connection norm failed");
        }
        // lo = silu(down @ xn / hc); gate = up @ lo; the mean over the streams of xn * sigmoid(gate)
        bool ok = tiles && (n == 1 || gemv_path(n));
        for (int64_t t = 0; ok && t < n; t += 16) {
            ok = omph::kernels::gemv_hc(down.gemv->type, down.dev, up.gemv->type, up.dev,
                                        static_cast<const __half *>(hcx16_) + t * hcd, xn + t * hcd, hclo_, y + t * ne,
                                        lo + t * ne, ne, hc, lr, (int) std::min<int64_t>(16, n - t), nullptr);
        }
        if (!ok && (!matmul(down, hcx16_, static_cast<float *>(hclo_), lr, hcd, n) ||
                    !omph::kernels::silu_f16(static_cast<const float *>(hclo_), y, n * lr, 1.0f / (float) hc,
                                             nullptr) ||
                    !matmul(up, y, static_cast<float *>(hcg_), hcd, lr, n) ||
                    !omph::kernels::hc_gated_mean(xn, static_cast<const float *>(hcg_), y, lo, n, ne, hc,
                                                  nullptr))) {
            return fail("hyper-connection mix failed");
        }
    }
    hc_blk_ = nullptr;
    return true;
}

// The sub-layer's output blk waits for the next mix, which adds it to the
// streams in the launch of its norm (#578); whoever reads x_ first flushes.
bool Runner::hc_flush(const int64_t T) {
    if (hc_blk_ != nullptr &&
        !omph::kernels::hc_combine(static_cast<float *>(x_), hc_blk_, static_cast<const float *>(hcinj_), T,
                                   h_.n_embd, h_.hc, nullptr)) {
        return fail("hyper-connection combine failed");
    }
    hc_blk_ = nullptr;
    return true;
}

// The predecessor token at position pos0 + i - s, or -1 when the history does
// not reach it (before the sequence start).
int64_t Runner::ple_prev_token(const int32_t * toks, const int64_t i,
                               const int64_t pos0, const int64_t s) const {
    const int64_t j = i - s;
    if (j >= 0) {
        return toks[j];
    }
    if (ple_prev_pos_ != pos0 || (int64_t) ple_prev_.size() < -j) {
        return -1;
    }
    return ple_prev_[ple_prev_.size() - (size_t) (-j)];
}

bool Runner::ple_gather(const int32_t * toks, const int64_t T, const int64_t pos0, const int64_t at) {
    const int64_t n_heads = h_.ple_n_heads;
    const int64_t per_gram = h_.ple_heads_per_ngram;
    const int64_t n_gram = h_.ple_ngram;
    const int64_t n_rows = T * n_heads;
    const int64_t eos = h_.ple_eos;
    const int64_t rows = (int64_t) ple_tb_->ne[1];
    if (at * n_heads + n_rows > ple_cap_rows_) {
        throw std::runtime_error("per-layer embedding gather larger than its buffer");
    }
    auto * rows_out = ple_rows_.data();
    for (int64_t i = 0; i < T; ++i) {
        int64_t ctx[8];
        ctx[0] = toks[i];
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            const int64_t t = ple_prev_token(toks, i, pos0, s);
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * (uint64_t) h_.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * (uint64_t) h_.ple_layer_multipliers[(size_t) j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t hi = base + g;
                const int64_t row = (int64_t) (mixed % (uint64_t) h_.ple_head_vocab_sizes[(size_t) hi]) +
                                    h_.ple_head_offsets[(size_t) hi];
                if (row < 0 || row >= rows) {
                    return fail("per-layer embedding row outside the table");
                }
                rows_out[i * n_heads + hi] = (int32_t) row;
                file_.will_need(*ple_tb_, (size_t) row * (size_t) ple_row_bytes_, (size_t) ple_row_bytes_);
            }
        }
    }
    // read the quantized rows (all announced above: one at a time from a cold
    // page cache they cost 132 us each, together 17, #578), then one
    // dequantize of all of them. The forward's earlier rows may still be
    // read by the device: these go after them.
    auto * host = static_cast<uint8_t *>(ple_host_) + (size_t) (at * n_heads) * (size_t) ple_row_bytes_;
    for (int64_t r = 0; r < n_rows; ++r) {
        file_.read_data(*ple_tb_, (size_t) ple_rows_[(size_t) r] * (size_t) ple_row_bytes_,
                        host + (size_t) r * (size_t) ple_row_bytes_,
                        (size_t) ple_row_bytes_, false);
    }
    if (!omph::kernels::dequantize(ple_type_, host, cur_, n_rows * h_.ple_head_dim, false,
                                   nullptr)) {
        return fail("per-layer embedding dequant failed");
    }
    return true;
}

void Runner::ple_reset() {
    ple_prev_.clear();
    ple_prev_pos_ = -1;
    ple_pending_ = false;
    if (ple_state_ != nullptr) {
        (void) hipMemset(ple_state_, 0, (size_t) ple_hist_ * (size_t) h_.hc * (size_t) h_.n_embd * 4);
    }
}

bool Runner::ple_commit(const int64_t accepted) {
    if (!ple_pending_) {
        return true;
    }
    ple_pending_ = false;
    const int64_t ne = h_.n_embd;
    const int64_t hc = h_.hc;
    const int64_t channels = hc * ne;
    // the state is the last hist rows of the accepted prefix: padded holds the
    // history's hist rows, then the verification's rows
    const uint8_t * src = static_cast<const uint8_t *>(ple_pad_) +
                          (size_t) accepted * (size_t) channels * 4;
    if (hipMemcpy(ple_state_, src, (size_t) ple_hist_ * (size_t) channels * 4,
                  hipMemcpyDeviceToDevice) != hipSuccess) {
        return fail("per-layer embedding state commit failed");
    }
    // the n-gram history is the accepted tokens
    for (int64_t i = 0; i < accepted; ++i) {
        ple_prev_.push_back(ple_pending_toks_[(size_t) i]);
        if ((int64_t) ple_prev_.size() > h_.ple_ngram - 1) {
            ple_prev_.erase(ple_prev_.begin());
        }
    }
    ple_prev_pos_ = ple_pending_pos_ + accepted;
    return true;
}

// T <= kHcRows tokens whose residual rows start at row `at` of x_.
bool Runner::ple_layer(const LayerWeights & L, const int64_t T, const int64_t pos0, const int32_t * toks,
                       const int64_t at) {
    const int64_t ne = h_.n_embd;
    const int64_t hc = h_.hc;
    const int64_t channels = hc * ne;
    const int64_t hist = ple_hist_;
    const int64_t dil = h_.ple_ngram;
    auto * x = static_cast<float *>(x_) + at * channels;
    // the conv input: a verification's is kept for ple_commit, a prompt's takes
    // xn_, free once the gate is out (#578)
    auto * pad = static_cast<float *>(verifying_ ? ple_pad_ : xn_);
    if (verifying_ && T > kQsaSpecRows) {
        return fail("per-layer embedding: verification longer than its buffer");
    }
    // emb: the 16 hash-table rows of each token, head after head
    if (!ple_gather(toks, T, pos0, at)) {
        return false;
    }
    if (!omph::kernels::cast_f32_to_f16(static_cast<const float *>(cur_), h16_, T * ne, nullptr)) {
        return fail("per-layer embedding cast failed");
    }
    // key = ple_key @ emb, value = ple_value @ emb
    if (!matmul(L.ple_key, h16_, static_cast<float *>(xn_), channels, ne, T) ||
        !matmul(L.ple_value, h16_, static_cast<float *>(resid_), ne, ne, T)) {
        return fail("per-layer embedding projections failed");
    }
    // key and the residual are both normed per stream, then dotted
    if (!omph::kernels::hc_norm(x, L.ple_norm_query,
                                static_cast<float *>(hcg_), T, ne, hc, (float) h_.eps, nullptr) ||
        !omph::kernels::hc_norm(static_cast<const float *>(xn_), L.ple_norm_key,
                                static_cast<float *>(xn_), T, ne, hc, (float) h_.eps, nullptr) ||
        !omph::kernels::hc_dot(static_cast<const float *>(xn_), static_cast<const float *>(hcg_),
                               static_cast<float *>(hcinj_), T, ne, hc,
                               1.0f / std::sqrt((float) ne), nullptr) ||
        !omph::kernels::ple_gate(static_cast<const float *>(hcinj_), static_cast<float *>(hcinj_),
                                 T * hc, nullptr)) {
        return fail("per-layer embedding gate failed");
    }
    // gated value over the streams, its own grouped norm, then the conv input
    if (!omph::kernels::ple_broadcast_gate(static_cast<const float *>(resid_),
                                           static_cast<const float *>(hcinj_),
                                           static_cast<float *>(hcg_), T, ne, hc, nullptr) ||
        !omph::kernels::hc_norm(static_cast<const float *>(hcg_), L.ple_norm_conv,
                                pad + hist * channels, T, ne, hc, (float) h_.eps,
                                nullptr)) {
        return fail("per-layer embedding norm failed");
    }
    // the conv input padded with the history the last forwards left
    if (hipMemcpy(pad, ple_state_, (size_t) hist * (size_t) channels * 4, hipMemcpyDeviceToDevice) != hipSuccess) {
        return fail("per-layer embedding conv padding failed");
    }
    if (!omph::kernels::ple_conv_add(pad, L.ple_conv_w, x, static_cast<const float *>(hcg_), x, T, hist, channels,
                                     h_.ple_conv_kernel, dil, nullptr)) {
        return fail("per-layer embedding conv failed");
    }
    if (verifying_) {
        ple_pending_ = true;
        ple_pending_toks_.assign(toks, toks + T);
        ple_pending_pos_ = pos0;
    } else {
        if (hipMemcpy(ple_state_, pad + T * channels, (size_t) hist * (size_t) channels * 4, hipMemcpyDeviceToDevice) != hipSuccess) {
            return fail("per-layer embedding state save failed");
        }
        for (int64_t i = 0; i < T; ++i) {
            ple_prev_.push_back(toks[i]);
            if ((int64_t) ple_prev_.size() > h_.ple_ngram - 1) {
                ple_prev_.erase(ple_prev_.begin());
            }
        }
        ple_prev_pos_ = pos0 + T;
    }
    return true;
}

void Runner::mtp_qsa_reset() {
    mtp_qsa_raw_pos0_ = 0;
    mtp_qsa_hist_ = 0;
    mtp_qsa_cur_ = nullptr;
    mtp_qsa_cur_stride_ = 0;
    mtp_qsa_bak_valid_ = false;
}

// The MTP block's indexer (#573): the same pooling/selection as the trunk, one
// layer, over the MTP cache's rows, which are positions while its cache is not
// windowed (mtp_window_ == 0, checked at load).  `select` false is the fill
// (K/V only): the state advances and no mask is built.
bool Runner::mtp_qsa_forward(const LayerWeights & L, const int64_t T, const int64_t pos0,
                             const bool select) {
    const int64_t dim = omph::kernels::kQsaDim;
    const int64_t heads = h_.indexer_n_head;
    if (!mtp_qsa_ || L.index_k.t == nullptr || L.index_q.t == nullptr ||
        L.index_k_norm == nullptr || L.index_q_norm == nullptr || T <= 0 ||
        h_.compress_ratio.size() <= (size_t) h_.n_layer) {
        return fail("MTP QSA: the indexer is not available");
    }
    const int64_t kpool = h_.compress_ratio[(size_t) h_.n_layer];
    if (kpool <= 1 || h_.indexer_top_k % kpool != 0) {
        return fail("MTP QSA: the compress ratio does not divide the top-k budget");
    }
    auto * raw = static_cast<float *>(mtp_qsa_raw_);
    if (!matmul(L.index_k, h16_, raw + mtp_qsa_hist_ * dim, dim, h_.n_embd, T)) {
        return fail("MTP QSA: indexer key projection failed");
    }
    const int64_t end = pos0 + T;
    const int64_t b0 = mtp_qsa_raw_pos0_ / kpool;
    const int64_t b1 = end / kpool;
    if (!omph::kernels::qsa_pool(raw, L.index_k_norm, static_cast<float *>(mtp_qsa_pool_), b0, b1,
                                 mtp_qsa_raw_pos0_, kpool, (float) h_.eps, h_.n_rot,
                                 (float) h_.freq_base, nullptr)) {
        return fail("MTP QSA: pooling failed");
    }
    const int64_t tail_start = (end / kpool) * kpool;
    const int64_t tail = end - tail_start;
    if (tail > 0 &&
        hipMemcpyAsync(raw, raw + (tail_start - mtp_qsa_raw_pos0_) * dim, (size_t) tail * dim * 4,
                       hipMemcpyDeviceToDevice, nullptr) != hipSuccess) {
        return fail("MTP QSA: history copy failed");
    }
    mtp_qsa_raw_pos0_ = tail_start;
    mtp_qsa_hist_ = tail;
    mtp_qsa_cur_ = nullptr;
    if (!select) {
        return true;
    }
    if (!matmul(L.index_q, h16_, static_cast<float *>(mtp_qsa_q_), heads * dim, h_.n_embd, T)) {
        return fail("MTP QSA: indexer query projection failed");
    }
    if (!omph::kernels::qsa_norm_rope(static_cast<float *>(mtp_qsa_q_), L.index_q_norm, T * heads,
                                      heads, (float) h_.eps, h_.n_rot, (float) h_.freq_base,
                                      pos0, nullptr) ||
        !omph::kernels::qsa_scores(static_cast<const float *>(mtp_qsa_q_),
                                   static_cast<const float *>(mtp_qsa_pool_),
                                   static_cast<float *>(mtp_qsa_scores_), T, mtp_qsa_blocks_, pos0,
                                   kpool, heads, 1.0f / std::sqrt((float) dim), nullptr) ||
        !omph::kernels::qsa_topk_mask(static_cast<const float *>(mtp_qsa_scores_),
                                      static_cast<uint64_t *>(mtp_qsa_mask_), T, mtp_qsa_blocks_,
                                      mtp_qsa_stride_, h_.indexer_top_k / kpool, pos0, kpool,
                                      nullptr)) {
        return fail("MTP QSA: selection failed");
    }
    mtp_qsa_cur_ = static_cast<const uint64_t *>(mtp_qsa_mask_);
    mtp_qsa_cur_stride_ = mtp_qsa_stride_;
    return true;
}

void Runner::qsa_reset() {
    qsa_raw_pos0_ = 0;
    qsa_hist_ = 0;
    qsa_fwd_pos0_ = 0;
    qsa_fwd_hist_ = 0;
    qsa_cur_ = nullptr;
    qsa_cur_stride_ = 0;
    qsa_bak_valid_ = false;
}

// The QSA indexer of a full-attention layer (#573): raw keys for this call,
// the newly completed blocks pooled, the query scores and the top-k mask. The
// mask is read by attn_impl's kernels through qsa_cur_.
bool Runner::qsa_select(const int64_t il, const LayerWeights & L, const int64_t T, const int64_t pos0) {
    const int64_t dim = omph::kernels::kQsaDim;
    const int64_t heads = h_.indexer_n_head;
    if (!qsa_enabled_ || L.index_k.t == nullptr || L.index_q.t == nullptr ||
        L.index_k_norm == nullptr || L.index_q_norm == nullptr || T <= 0 ||
        qsa_slot_.size() <= (size_t) il || qsa_slot_[(size_t) il] < 0) {
        return fail("QSA: the indexer is not available");
    }
    const int64_t kpool = h_.compress_ratio[(size_t) il];
    if (kpool <= 0 || h_.indexer_top_k % kpool != 0) {
        return fail("QSA: the compress ratio does not divide the top-k budget");
    }
    auto * raw = static_cast<float *>(qsa_raw_) +
                 qsa_slot_[(size_t) il] * (max_tokens_ + 3) * dim;
    if (!matmul(L.index_k, h16_, raw + qsa_fwd_hist_ * dim, dim, h_.n_embd, T)) {
        return fail("QSA: indexer key projection failed");
    }
    if (verifying_) {
        // the pre-verification history rows and the verification's raw keys:
        // an accepted prefix can be re-pooled from them (qsa_commit)
        if (!qsa_bak_valid_) {
            qsa_bak_valid_ = true;
            qsa_bak_pre_pos0_ = qsa_fwd_pos0_;
            qsa_bak_pre_hist_ = qsa_fwd_hist_;
            qsa_bak_t_ = T;
        }
        if (qsa_fwd_hist_ + T > 3 + kQsaSpecRows) {
            return fail("QSA: verification longer than the rollback buffer");
        }
        float * bak = static_cast<float *>(qsa_bak_) +
                      qsa_slot_[(size_t) il] * (3 + kQsaSpecRows) * dim;
        if (hipMemcpyAsync(bak, raw, (size_t) qsa_fwd_hist_ * dim * 4, hipMemcpyDeviceToDevice,
                           nullptr) != hipSuccess ||
            hipMemcpyAsync(bak + qsa_fwd_hist_ * dim, raw + qsa_fwd_hist_ * dim,
                           (size_t) T * dim * 4, hipMemcpyDeviceToDevice, nullptr) != hipSuccess) {
            return fail("QSA: verification backup failed");
        }
    }
    // blocks completed by this call (the boundary block's earlier members are
    // the history rows at the front of `raw`)
    const int64_t end = pos0 + T;
    const int64_t b0 = qsa_fwd_pos0_ / kpool;
    const int64_t b1 = end / kpool;
    float * pooled = static_cast<float *>(qsa_pool_) +
                     qsa_slot_[(size_t) il] * qsa_blocks_ * dim;
    if (b1 < b0 || b0 < 0 || qsa_fwd_pos0_ < 0) {
        return fail("QSA: the indexer state is ahead of the forward");
    }
    if (!omph::kernels::qsa_pool(raw, L.index_k_norm, pooled, b0, b1, qsa_fwd_pos0_, kpool,
                                 (float) h_.eps, h_.n_rot, (float) h_.freq_base, nullptr)) {
        return fail("QSA: pooling failed");
    }
    // keep the incomplete block's raw keys for the next call (each layer its
    // own; the global end state is committed after the layer loop)
    const int64_t tail_start = (end / kpool) * kpool;
    const int64_t tail = end - tail_start;
    if (tail > 0 &&
        hipMemcpyAsync(raw, raw + (tail_start - qsa_fwd_pos0_) * dim, (size_t) tail * dim * 4,
                       hipMemcpyDeviceToDevice, nullptr) != hipSuccess) {
        return fail("QSA: history copy failed");
    }
    // the queries, normed and rotated like the pooled keys
    if (!matmul(L.index_q, h16_, static_cast<float *>(qsa_q_), heads * dim, h_.n_embd, T)) {
        return fail("QSA: indexer query projection failed");
    }
    if (!omph::kernels::qsa_norm_rope(static_cast<float *>(qsa_q_), L.index_q_norm, T * heads, heads,
                                      (float) h_.eps, h_.n_rot, (float) h_.freq_base, pos0, nullptr)) {
        return fail("QSA: query norm failed");
    }
    // kQsaGroup tokens at a time: the scores are one float per block and token,
    // 415 MB for a 2048-token chunk at 200k (#578)
    for (int64_t t0 = 0; t0 < T; t0 += kQsaGroup) {
        const int64_t n = std::min(kQsaGroup, T - t0);
        if (!omph::kernels::qsa_scores(static_cast<const float *>(qsa_q_) + t0 * heads * dim, pooled,
                                       static_cast<float *>(qsa_scores_), n, qsa_blocks_, pos0 + t0, kpool,
                                       heads, 1.0f / std::sqrt((float) dim), nullptr) ||
            !omph::kernels::qsa_topk_mask(static_cast<const float *>(qsa_scores_),
                                          static_cast<uint64_t *>(qsa_mask_) + t0 * qsa_stride_, n, qsa_blocks_,
                                          qsa_stride_, h_.indexer_top_k / kpool, pos0 + t0, kpool, nullptr)) {
            return fail("QSA: selection failed");
        }
    }
    qsa_cur_ = static_cast<const uint64_t *>(qsa_mask_);
    qsa_cur_stride_ = qsa_stride_;
    return true;
}

// Undo a verification's QSA state and re-pool the accepted prefix (#573). The
// backup holds, per layer, the pre-verification history rows and the whole
// verification's raw keys; blocks [b0, end / kpool) are pooled
// from them, the rest of the pooled cache is left stale (it is never read
// before the blocks are completed and pooled again).
bool Runner::qsa_commit(const int64_t accepted) {
    if (!qsa_bak_valid_) {
        return true;
    }
    qsa_bak_valid_ = false;
    if (accepted >= qsa_bak_t_) {
        return true;  // every verification token kept: the state is the forward's
    }
    const int64_t dim = omph::kernels::kQsaDim;
    const int64_t pre_pos0 = qsa_bak_pre_pos0_;
    const int64_t end = pre_pos0 + qsa_bak_pre_hist_ + accepted;
    int64_t kpool0 = 0;
    for (int64_t il = 0; il < h_.n_layer; ++il) {
        if (qsa_slot_.size() > (size_t) il && qsa_slot_[(size_t) il] >= 0) {
            kpool0 = h_.compress_ratio[(size_t) il];
            break;
        }
    }
    if (kpool0 <= 0) {
        return fail("QSA rollback: no indexer layer");
    }
    for (int64_t il = 0; il < h_.n_layer; ++il) {
        if (qsa_slot_.size() <= (size_t) il || qsa_slot_[(size_t) il] < 0) {
            continue;
        }
        const int64_t kpool = h_.compress_ratio[(size_t) il];
        if (kpool != kpool0) {
            return fail("QSA rollback: the layers disagree on the compress ratio");
        }
        float * raw = static_cast<float *>(qsa_raw_) +
                      qsa_slot_[(size_t) il] * (max_tokens_ + 3) * dim;
        const float * bak = static_cast<const float *>(qsa_bak_) +
                            qsa_slot_[(size_t) il] * (3 + kQsaSpecRows) * dim;
        float * pooled = static_cast<float *>(qsa_pool_) +
                         qsa_slot_[(size_t) il] * qsa_blocks_ * dim;
        const int64_t b0 = pre_pos0 / kpool;
        const int64_t b1 = end / kpool;
        // the backup's row 0 is the first history row, at position pre_pos0
        // (the incomplete block's start); the verification's follow the history
        if (!omph::kernels::qsa_pool(bak, layers_[(size_t) il].index_k_norm, pooled, b0, b1,
                                     pre_pos0, kpool, (float) h_.eps, h_.n_rot,
                                     (float) h_.freq_base, nullptr)) {
            return fail("QSA rollback: pooling failed");
        }
        const int64_t tail_start = b1 * kpool;
        const int64_t tail = end - tail_start;
        if (tail > 0 &&
            hipMemcpyAsync(raw, bak + (tail_start - pre_pos0) * dim,
                           (size_t) tail * dim * 4, hipMemcpyDeviceToDevice, nullptr) != hipSuccess) {
            return fail("QSA rollback: history copy failed");
        }
    }
    qsa_raw_pos0_ = (end / kpool0) * kpool0;
    qsa_hist_ = end - qsa_raw_pos0_;
    return true;
}

} // namespace omph::model
