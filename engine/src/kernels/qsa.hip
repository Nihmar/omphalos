// The QSA indexer's kernels (#573): norm + RoPE, block pooling, block scores
// and the top-k selection mask. Small and rare next to the main attention.
#include "kernels/qsa.hh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>

namespace omph::kernels {
namespace {

__device__ inline float qs_block_sum(float v, float * red) {
    const int wave = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    if (lane == 0) red[wave] = v;
    __syncthreads();
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < kQsaDim / 32; ++i) t += red[i];
    __syncthreads();
    return t;
}

// y[d] = rms_norm(x, eps) * w[d], then NeoX RoPE of the first n_rot dims at
// `pos`. One workgroup of kQsaDim threads; buf/red are the block's shared
// scratch.
__device__ inline float qs_norm_rope(const float x, const float * w, float * buf, float * red,
                                     const float eps, const int n_rot, const float freq_base,
                                     const long long pos) {
    const int d = (int) threadIdx.x;
    const float inv = rsqrtf(qs_block_sum(x * x, red) / (float) kQsaDim + eps);
    float y = x * inv * w[d];
    buf[d] = y;
    __syncthreads();
    if (d < n_rot) {
        const int half = n_rot / 2;
        const int i = d < half ? d : d - half;
        const float theta = (float) pos / powf(freq_base, (float) (2 * i) / (float) n_rot);
        const float c = cosf(theta);
        const float s = sinf(theta);
        const float x0 = buf[i];
        const float x1 = buf[i + half];
        y = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    __syncthreads();
    return y;
}

__global__ __launch_bounds__(kQsaDim) void qsa_norm_rope_kernel(float * __restrict__ x,
                                                               const float * __restrict__ w,
                                                               const long long rows,
                                                               const long long heads,
                                                               const float eps, const int n_rot,
                                                               const float freq_base,
                                                               const long long pos0) {
    __shared__ float buf[kQsaDim];
    __shared__ float red[kQsaDim / 32];
    const long long row = blockIdx.x;
    const int d = (int) threadIdx.x;
    float * xr = x + row * kQsaDim;
    const long long pos = pos0 + row / heads;
    xr[d] = qs_norm_rope(xr[d], w, buf, red, eps, n_rot, freq_base, pos);
}

__global__ __launch_bounds__(kQsaDim) void qsa_pool_kernel(const float * __restrict__ raw,
                                                           const float * __restrict__ w,
                                                           __half * __restrict__ pooled,
                                                           const long long b0,
                                                           const long long raw_pos0,
                                                           const long long kpool, const float eps,
                                                           const int n_rot, const float freq_base) {
    __shared__ float buf[kQsaDim];
    __shared__ float red[kQsaDim / 32];
    const long long b = b0 + blockIdx.x;  // the block's index in the sequence
    const int d = (int) threadIdx.x;
    const long long first = b * kpool;
    const float * r = raw + (first - raw_pos0) * kQsaDim + d;
    float x = 0.0f;
    for (long long k = 0; k < kpool; ++k) {
        x += r[k * kQsaDim];
    }
    x /= (float) kpool;
    pooled[b * kQsaDim + d] = __float2half(qs_norm_rope(x, w, buf, red, eps, n_rot, freq_base, first));
}

// One thread per block (#578): its pooled key in registers, the queries read
// once per wave (a uniform address: scalar loads) and applied to its 32 blocks.
// It was one 128-thread workgroup per (block, token), ~10^8 of them per layer
// and chunk at 200k. The sums keep that kernel's order bit for bit: a tree over
// each 32 dimensions, the four partials in order, then the rectified heads.
constexpr int kScoreTokens = 32;  // query tokens per workgroup

__global__ __launch_bounds__(256) void qsa_scores_kernel(
    const float * __restrict__ q, const __half * __restrict__ pooled, float * __restrict__ scores,
    const long long tokens, const long long stride, const long long pos0, const long long kpool,
    const long long heads, const float scale) {
    const long long b = (long long) blockIdx.x * 256 + threadIdx.x;
    const long long t0 = (long long) blockIdx.y * kScoreTokens;
    const long long t1 = t0 + kScoreTokens < tokens ? t0 + kScoreTokens : tokens;
    float k[kQsaDim];
    if (b < (pos0 + t1) / kpool) {
        const uint4 * kr = reinterpret_cast<const uint4 *>(pooled + b * kQsaDim);
#pragma unroll
        for (int i = 0; i < kQsaDim / 8; ++i) {
            const uint4 v = kr[i];
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                k[8 * i + 2 * j] = __half2float(__ushort_as_half((unsigned short) w[j]));
                k[8 * i + 2 * j + 1] = __half2float(__ushort_as_half((unsigned short) (w[j] >> 16)));
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < kQsaDim; ++i) {
            k[i] = 0.0f;
        }
    }
    for (long long t = t0; t < t1; ++t) {
        float s = 0.0f;
        for (long long h = 0; h < heads; ++h) {
            const float * qr = q + (t * heads + h) * kQsaDim;
            float dot = 0.0f;
#pragma unroll
            for (int w = 0; w < kQsaDim / 32; ++w) {
                float v[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int d = w * 32 + i;
                    v[i] = fmaf(qr[d], k[d], qr[d + 16] * k[d + 16]);
                }
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
#pragma unroll
                    for (int i = 0; i < off; ++i) {
                        v[i] += v[i + off];
                    }
                }
                dot += v[0];
            }
            s += fmaxf(dot, 0.0f);
        }
        if (b < (pos0 + t + 1) / kpool) {
            scores[t * stride + b] = s * scale;
        }
    }
}

// Block-wide sum over the 256 threads, through `red` (8 words).
__device__ inline int qs_count(int v, int * red) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    int t = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += red[i];
    __syncthreads();
    return t;
}

// One workgroup per token: the k-th largest score by a radix select on its bits
// (four 8-bit digits, a histogram each), then the row's mask words, 64 blocks
// per thread and word. Scores are rectified sums (>= +0), so their bit patterns
// order as the values do. `n` complete blocks; a tie at the threshold keeps the
// lowest blocks.
__global__ __launch_bounds__(256) void qsa_topk_mask_kernel(
    const float * __restrict__ scores, uint64_t * __restrict__ mask, const long long score_stride,
    const long long mask_stride, const long long top_k, const long long pos0, const long long kpool) {
    __shared__ int hist[256];
    __shared__ int red[8];
    const int tid = (int) threadIdx.x;
    const long long t = blockIdx.x;
    const long long p = pos0 + t;
    const int n = (int) ((p + 1) / kpool);
    const uint32_t * sc = reinterpret_cast<const uint32_t *>(scores + t * score_stride);
    uint64_t * row = mask + t * mask_stride;
    // the tail: the incomplete block containing this token (none at a block end)
    const long long tail = ((p + 1) % kpool) != 0 ? p / kpool : -1;

    uint32_t thr = 0;   // the threshold's bits
    int need = 0;       // how many of the scores equal to it are kept, lowest block first
    int ties = 0;       // how many there are
    const bool all = n <= top_k;
    if (!all) {
        need = (int) top_k;
        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[tid] = 0;
            __syncthreads();
            const uint32_t prefix = shift == 24 ? 0u : thr >> (shift + 8);
            // 4 scores per load, two loads in flight per thread
            for (int b = tid * 4; b < n; b += 2048) {
                const uint4 v0 = *reinterpret_cast<const uint4 *>(sc + b);
                const bool two = b + 1024 < n;
                const uint4 v1 = two ? *reinterpret_cast<const uint4 *>(sc + b + 1024) : v0;
                const uint32_t v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int at = b + (i & 3) + (i >= 4 ? 1024 : 0);
                    const bool in = at < n && (shift == 24 || (v[i] >> (shift + 8)) == prefix);
                    if (in) {
                        atomicAdd(&hist[(v[i] >> shift) & 0xFF], 1);
                    }
                }
            }
            __syncthreads();
            // hist[d] = how many scores have a digit >= d
            const int own = hist[tid];
            for (int off = 1; off < 256; off <<= 1) {
                const int add = tid + off < 256 ? hist[tid + off] : 0;
                __syncthreads();
                hist[tid] += add;
                __syncthreads();
            }
            // the digit of the need-th largest: the largest d with hist[d] >= need
            const bool mine = hist[tid] >= need && hist[tid] - own < need;
            const int digit = qs_count(mine ? tid : 0, red);
            const int above = qs_count(mine ? hist[tid] - own : 0, red);
            ties = qs_count(mine ? own : 0, red);
            thr |= (uint32_t) digit << shift;
            need -= above;
        }
    }
    // the words: every block above the threshold, and the ties when all are kept
    const bool eq = need == ties;
    for (int w = tid; w < mask_stride; w += 256) {
        uint64_t bits = 0;
        const int left = n - w * 64;
        if (all) {
            bits = left >= 64 ? ~0ull : left > 0 ? (1ull << left) - 1 : 0ull;
        } else if (left > 0) {
#pragma unroll 4
            for (int i = 0; i < 64; i += 4) {
                const uint4 v = i < left ? *reinterpret_cast<const uint4 *>(sc + w * 64 + i) : uint4{0, 0, 0, 0};
                const uint32_t x[4] = {v.x, v.y, v.z, v.w};
                uint32_t nib = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bool keep = i + j < left && (x[j] > thr || (eq && x[j] == thr));
                    nib |= (keep ? 1u : 0u) << j;
                }
                bits |= (uint64_t) nib << i;
            }
        }
        if (tail >= 0 && (tail >> 6) == w) {
            bits |= 1ull << (tail & 63);
        }
        row[w] = bits;
    }
    if (!all && !eq) {
        // some of the ties: contiguous shares, a thread takes what the shares
        // before its own leave
        __syncthreads();
        const int chunk = (n + 255) / 256;
        const int begin = tid * chunk;
        const int end = begin + chunk < n ? begin + chunk : n;
        int c = 0;
        for (int b = begin; b < end; ++b) {
            c += sc[b] == thr ? 1 : 0;
        }
        hist[tid] = c;
        __syncthreads();
        int before = 0;
        for (int i = 0; i < tid; ++i) before += hist[i];
        int take = need - before;
        for (int b = begin; b < end && take > 0; ++b) {
            if (sc[b] == thr) {
                atomicOr(reinterpret_cast<unsigned long long *>(&row[b >> 6]), 1ull << (b & 63));
                --take;
            }
        }
    }
}

// out[g] = the OR of the mask rows of tokens [g * group, (g + 1) * group)
__global__ __launch_bounds__(256) void qsa_union_kernel(const uint64_t * __restrict__ mask,
                                                        uint64_t * __restrict__ out,
                                                        const long long tokens, const long long stride,
                                                        const long long words, const int group) {
    const long long w = (long long) blockIdx.x * 256 + threadIdx.x;
    const long long g = blockIdx.y;
    if (w >= words) {
        return;
    }
    const long long t1 = (g + 1) * group < tokens ? (g + 1) * group : tokens;
    uint64_t bits = 0;
    for (long long t = g * group; t < t1; ++t) {
        bits |= mask[t * stride + w];
    }
    out[g * stride + w] = bits;
}

} // namespace

bool qsa_norm_rope(float * x, const float * w, const int64_t rows, const int64_t heads,
                   const float eps, const int64_t n_rot, const float freq_base,
                   const int64_t pos0, hipStream_t stream) {
    if (x == nullptr || w == nullptr || rows <= 0 || heads <= 0 || n_rot <= 0 || n_rot > kQsaDim ||
        n_rot % 2 != 0) {
        return false;
    }
    qsa_norm_rope_kernel<<<(unsigned) rows, kQsaDim, 0, stream>>>(
        x, w, (long long) rows, (long long) heads, eps, (int) n_rot, freq_base, (long long) pos0);
    return hipGetLastError() == hipSuccess;
}

bool qsa_pool(const float * raw, const float * w, void * pooled, const int64_t b0, const int64_t b1,
              const int64_t raw_pos0, const int64_t kpool, const float eps, const int64_t n_rot,
              const float freq_base, hipStream_t stream) {
    if (raw == nullptr || w == nullptr || pooled == nullptr || b1 < b0 || b0 < 0 || raw_pos0 < 0 ||
        kpool <= 0 || n_rot <= 0 || n_rot > kQsaDim || n_rot % 2 != 0) {
        return false;
    }
    if (b1 == b0) {
        return true;
    }
    qsa_pool_kernel<<<(unsigned) (b1 - b0), kQsaDim, 0, stream>>>(
        raw, w, reinterpret_cast<__half *>(pooled), (long long) b0, (long long) raw_pos0, (long long) kpool, eps, (int) n_rot,
        freq_base);
    return hipGetLastError() == hipSuccess;
}

bool qsa_scores(const float * q, const void * pooled, float * scores, const int64_t tokens,
                const int64_t stride, const int64_t pos0, const int64_t kpool, const int64_t heads,
                const float scale, hipStream_t stream) {
    if (q == nullptr || pooled == nullptr || scores == nullptr || tokens <= 0 || stride <= 0 ||
        pos0 < 0 || kpool <= 0 || heads <= 0) {
        return false;
    }
    const int64_t blocks = (pos0 + tokens) / kpool;
    if (blocks <= 0) {
        return true;
    }
    const dim3 grid((unsigned) ((blocks + 255) / 256), (unsigned) ((tokens + kScoreTokens - 1) / kScoreTokens));
    qsa_scores_kernel<<<grid, 256, 0, stream>>>(q, reinterpret_cast<const __half *>(pooled), scores, (long long) tokens,
                                                    (long long) stride, (long long) pos0,
                                                    (long long) kpool, (long long) heads, scale);
    return hipGetLastError() == hipSuccess;
}

bool qsa_topk_mask(const float * scores, uint64_t * mask, const int64_t tokens,
                   const int64_t score_stride, const int64_t mask_stride, const int64_t top_k,
                   const int64_t pos0, const int64_t kpool, hipStream_t stream) {
    if (scores == nullptr || mask == nullptr || tokens <= 0 || score_stride <= 0 || mask_stride <= 0 ||
        top_k <= 0 || pos0 < 0 || kpool <= 0) {
        return false;
    }
    qsa_topk_mask_kernel<<<(unsigned) tokens, 256, 0, stream>>>(
        scores, mask, (long long) score_stride, (long long) mask_stride, (long long) top_k,
        (long long) pos0, (long long) kpool);
    return hipGetLastError() == hipSuccess;
}

bool qsa_union(const uint64_t * mask, uint64_t * out, const int64_t tokens, const int64_t stride,
               const int64_t words, const int64_t group, hipStream_t stream) {
    if (mask == nullptr || out == nullptr || tokens <= 0 || group <= 0 || words <= 0 || words > stride) {
        return false;
    }
    const dim3 grid((unsigned) ((words + 255) / 256), (unsigned) ((tokens + group - 1) / group));
    qsa_union_kernel<<<grid, 256, 0, stream>>>(mask, out, (long long) tokens, (long long) stride,
                                               (long long) words, (int) group);
    return hipGetLastError() == hipSuccess;
}

} // namespace omph::kernels
