// The QSA indexer's kernels (#573): norm + RoPE, block pooling, block scores
// and the top-k selection mask. Small and rare next to the main attention.
#include "kernels/qsa.hh"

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
                                                           float * __restrict__ pooled,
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
    pooled[b * kQsaDim + d] = qs_norm_rope(x, w, buf, red, eps, n_rot, freq_base, first);
}

// One workgroup per (block, token): every thread one dimension per head.
__global__ __launch_bounds__(kQsaDim) void qsa_scores_kernel(
    const float * __restrict__ q, const float * __restrict__ pooled, float * __restrict__ scores,
    const long long tokens, const long long stride, const long long pos0, const long long kpool,
    const long long heads, const float scale) {
    __shared__ float red[kQsaDim / 32];
    const long long b = blockIdx.x;
    const long long t = blockIdx.y;
    const long long p = pos0 + t;
    const long long n_complete = (p + 1) / kpool;
    if (b >= n_complete) {
        return;
    }
    const int d = (int) threadIdx.x;
    const float k = pooled[b * kQsaDim + d];
    float s = 0.0f;
    for (long long h = 0; h < heads; ++h) {
        const float qv = q[(t * heads + h) * kQsaDim + d];
        const float qk = qv * k;
        // the rectified head score, reduced over the dimensions
        s += fmaxf(qs_block_sum(qk, red), 0.0f);
    }
    if (d == 0) {
        scores[t * stride + b] = s * scale;
    }
}

__device__ inline uint32_t qs_key(const float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ inline float qs_unkey(const uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
    return __uint_as_float(u);
}

// One workgroup per token: the threshold of the k-th largest score, then its
// bits. `n` complete blocks, `stride` score row, `mask_stride` mask words.
__global__ __launch_bounds__(256) void qsa_topk_mask_kernel(
    const float * __restrict__ scores, uint64_t * __restrict__ mask, const long long tokens,
    const long long score_stride, const long long mask_stride, const long long top_k,
    const long long pos0, const long long kpool) {
    const long long t = blockIdx.x;
    const long long p = pos0 + t;
    const long long n = (p + 1) / kpool;
    uint64_t * row = mask + t * mask_stride;
    for (long long i = (long long) threadIdx.x; i < mask_stride; i += blockDim.x) {
        row[i] = 0;
    }
    __syncthreads();
    const float * sc = scores + t * score_stride;
    const long long k = n < top_k ? n : top_k;
    if (k > 0) {
        if (n <= top_k) {
            for (long long b = (long long) threadIdx.x; b < n; b += blockDim.x) {
                atomicOr(reinterpret_cast<unsigned long long *>(&row[b >> 6]), 1ull << (b & 63));
            }
        } else {
            // the k-th largest key by binary search over the monotonic mapping
            uint32_t lo = 0;
            uint32_t hi = 0xFFFFFFFFu;
            while (lo < hi) {
                const uint32_t mid = (uint32_t) (((uint64_t) lo + hi + 1) / 2);
                long long cnt = 0;
                for (long long b = (long long) threadIdx.x; b < n; b += blockDim.x) {
                    cnt += qs_key(sc[b]) >= mid ? 1 : 0;
                }
                __shared__ long long scnt;
                if (threadIdx.x == 0) scnt = 0;
                __syncthreads();
                atomicAdd(reinterpret_cast<unsigned long long *>(&scnt), (unsigned long long) cnt);
                __syncthreads();
                const bool enough = scnt >= k;
                if (threadIdx.x == 0) scnt = enough ? 1 : 0;
                __syncthreads();
                if (scnt) lo = mid; else hi = mid - 1;
                __syncthreads();
            }
            const float thr = qs_unkey(lo);
            // scores strictly above the threshold, in parallel
            long long above = 0;
            for (long long b = (long long) threadIdx.x; b < n; b += blockDim.x) {
                if (sc[b] > thr) {
                    atomicOr(reinterpret_cast<unsigned long long *>(&row[b >> 6]), 1ull << (b & 63));
                    ++above;
                }
            }
            __shared__ long long sabove;
            if (threadIdx.x == 0) sabove = 0;
            __syncthreads();
            atomicAdd(reinterpret_cast<unsigned long long *>(&sabove), (unsigned long long) above);
            __syncthreads();
            long long need = k - sabove;
            if (need > 0) {
                // ties at the threshold, lowest block indices first
                const long long chunk = (n + blockDim.x - 1) / blockDim.x;
                const long long begin = (long long) threadIdx.x * chunk;
                const long long end = begin + chunk < n ? begin + chunk : n;
                __shared__ long long sprefix[256];
                long long ties = 0;
                for (long long b = begin; b < end; ++b) {
                    ties += sc[b] == thr ? 1 : 0;
                }
                sprefix[threadIdx.x] = ties;
                __syncthreads();
                long long before = 0;
                for (int i = 0; i < (int) threadIdx.x; ++i) before += sprefix[i];
                long long take = need - before;
                if (take > 0) {
                    for (long long b = begin; b < end && take > 0; ++b) {
                        if (sc[b] == thr) {
                            atomicOr(reinterpret_cast<unsigned long long *>(&row[b >> 6]),
                                     1ull << (b & 63));
                            --take;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    // the tail: the incomplete block containing this token (none at a block end)
    if (((p + 1) % kpool) != 0) {
        const long long b = p / kpool;
        if (threadIdx.x == 0) {
            atomicOr(reinterpret_cast<unsigned long long *>(&row[b >> 6]), 1ull << (b & 63));
        }
    }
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

bool qsa_pool(const float * raw, const float * w, float * pooled, const int64_t b0, const int64_t b1,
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
        raw, w, pooled + b0 * kQsaDim, (long long) b0, (long long) raw_pos0, (long long) kpool, eps,
        (int) n_rot, freq_base);
    return hipGetLastError() == hipSuccess;
}

bool qsa_scores(const float * q, const float * pooled, float * scores, const int64_t tokens,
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
    const dim3 grid((unsigned) blocks, (unsigned) tokens);
    qsa_scores_kernel<<<grid, kQsaDim, 0, stream>>>(q, pooled, scores, (long long) tokens,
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
        scores, mask, (long long) tokens, (long long) score_stride, (long long) mask_stride,
        (long long) top_k, (long long) pos0, (long long) kpool);
    return hipGetLastError() == hipSuccess;
}

} // namespace omph::kernels
