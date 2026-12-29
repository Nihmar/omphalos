// The QSA indexer of qwen4exp's full-attention layers (#573): a second,
// narrow attention that scores blocks of `compress_ratio` positions and keeps
// the top-k blocks plus the incomplete tail. The main attention then sees only
// those positions.
#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>

namespace omph::kernels {

// The indexer's head width (llama.cpp's indexer_head_size for this model).
constexpr int kQsaDim = 128;

// y[row, :] = rms_norm(x[row, :], eps) * w[:], then NeoX RoPE on the first
// n_rot dims at position pos0 + row / heads. One workgroup per row.
bool qsa_norm_rope(float * x, const float * w, int64_t rows, int64_t heads, float eps,
                   int64_t n_rot, float freq_base, int64_t pos0, hipStream_t stream);

// Pools the complete blocks [b0, b1) into `pooled` [b, kQsaDim], f16: the mean of
// the block's `kpool` raw keys (raw rows 4*b - raw_pos0 ...), rms_norm * w,
// NeoX RoPE at the block's first position. One workgroup per block.
bool qsa_pool(const float * raw, const float * w, void * pooled, int64_t b0, int64_t b1,
              int64_t raw_pos0, int64_t kpool, float eps, int64_t n_rot, float freq_base,
              hipStream_t stream);

// scores[t, b] = sum over heads of max(0, dot(q[t,h], pooled[b])) / sqrt(dim),
// for b < (pos0 + t + 1) / kpool. One thread per block, 32 tokens per
// workgroup; `stride` is the score row's length (a multiple of 4).
bool qsa_scores(const float * q, const void * pooled, float * scores, int64_t tokens,
                int64_t stride, int64_t pos0, int64_t kpool, int64_t heads, float scale,
                hipStream_t stream);

// Per token, the top `top_k` complete blocks plus the incomplete tail block:
// `mask` is `tokens` rows of `stride` 64-bit words, every word written. Blocks
// are `kpool` positions, so the bit of position p is word p / (64*kpool), bit
// (p / kpool) % 64.
bool qsa_topk_mask(const float * scores, uint64_t * mask, int64_t tokens, int64_t score_stride,
                   int64_t mask_stride, int64_t top_k, int64_t pos0, int64_t kpool,
                   hipStream_t stream);

// The blocks any token of a group of `group` consecutive ones selected (#578):
// out[g, w] = OR of mask[t, w] over the group's tokens, for w < words; rows of
// `stride` words. The prefill attention walks only the key tiles they touch.
bool qsa_union(const uint64_t * mask, uint64_t * out, int64_t tokens, int64_t stride, int64_t words,
               int64_t group, hipStream_t stream);

} // namespace omph::kernels
