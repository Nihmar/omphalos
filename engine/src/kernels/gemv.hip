// Fused dequant + dot GEMVs for the decode (PLAN.md §10.1), one kernel per
// GGUF type on the repacked layouts of format/repack.hh (and the GGUF bytes for
// IQ1_M / BF16).
//
// A warp computes a few consecutive output rows (8 warps per workgroup). The
// activation vector is staged in LDS as f16; each lane walks the row's
// sub-blocks in strides of 32 with aligned 16-byte weight loads, decodes the
// codes in registers into half2 and accumulates with v_dot2_f32_f16, so the
// quantized bytes are read exactly once. The *_b4 kernels do four tokens per
// weight read (prefill head, MTP verification).
#include "kernels/gemv.hh"

#include "format/repack.hh"
#include "kernels/iq_tables.hh"
#include "kernels/quant_decode.hh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <type_traits>
#include <utility>
#include <vector>

namespace omph::kernels {
namespace {

// Packed-f16 helpers for the codebook GEMVs: a u32 holds two halves; the sign
// of each half is its bit 15, so a (positive) codebook value is negated by
// OR-ing its sign in, and v_dot2_f32_f16 does two exact products (small
// integers times f16) accumulated in f32 per instruction.
using qd::half2_v;
using qd::grid_pair_to_half2;
using qd::iq3xxs_group_signs;
using qd::iq4_meta;
using qd::q4k_meta;
using qd::iq4_lookup;
using qd::iq4_pair_to_half2;

__device__ inline float dot2(const uint32_t w, const uint32_t x, const float acc) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(half2_v, w), __builtin_bit_cast(half2_v, x),
                                  acc, false);
}

// Staged x for the compute-bound lane-per-sub-block kernels (IQ2_S, IQ2_XS,
// IQ3_XXS): 40 halves per 32-weight sub-block. With the natural 32 (16 words)
// the lanes' 16-byte loads hit the LDS banks 8 ways; 20 words leaves the
// unavoidable 2. Measured per type (#75): the memory-bound kernels gain nothing
// and IQ3_S loses occupancy to the bigger chunk, so they keep 32.
constexpr long long kXPitch = 40;

constexpr long long kQ4kChunkSub = 256;  // 8192 weights staged per LDS refill
constexpr long long kQ4kRows = 4;        // output rows computed per warp

// Staged position p of each 8-weight run holds weight kQ4kXOrder(p): the even
// weights, then the odd ones. A word of nibbles gives the even weights in its
// low nibbles and the odd ones in its high nibbles, so each half2 of codes
// meets its activations as one aligned half2 (#94).
__device__ inline long long q4k_x_order(const long long p) {
    const long long j = p & 7;
    return (p & ~7LL) + (j < 4 ? 2 * j : 2 * (j - 4) + 1);
}

__global__ void gemv_q4k_kernel(const uint8_t * __restrict__ qs,
                                const uint8_t * __restrict__ meta, const __half * __restrict__ x,
                                float * __restrict__ y, const long long rows,
                                const long long n_sub) {
    extern __shared__ __half xs[];  // activation chunk, in q4k_x_order

    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    // kQ4kRows consecutive output rows per warp: one activation value feeds all
    // of them and the accumulators give independent chains.
    const long long row0 = ((long long) blockIdx.x * (blockDim.x / 32) + warp) * kQ4kRows;
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;

    float acc[kQ4kRows] = {};
    // persistent warps (#63): rows of one chunk stage x once, then the warps
    // take row groups of kQ4kRows in turn (the launch sizes the grid to what fits)
    if (n_sub <= kQ4kChunkSub) {
        {
            const long long base = 0;
            const long long len = n_sub;
            for (long long i = threadIdx.x; i < len * 32; i += blockDim.x) {
                xs[i] = x[base * 32 + q4k_x_order(i)];
            }
        }
        __syncthreads();
        const long long n_groups = (rows + kQ4kRows - 1) / kQ4kRows;
        const long long stride = (long long) gridDim.x * (blockDim.x / 32);
        for (long long grp = (long long) blockIdx.x * (blockDim.x / 32) + warp; grp < n_groups; grp += stride) {
            const long long row0 = grp * kQ4kRows;
            float acc[kQ4kRows] = {};
            {
                const long long base = 0;
                const long long len = n_sub;
                for (long long s = base + lane; s < base + len; s += 32) {
                    const long long blk = s / 8;
                    const int sub = (int) (s % 8);
                    const uint4 * xv = reinterpret_cast<const uint4 *>(xs + (s - base) * 32);
                    const uint4 xq[4] = {xv[0], xv[1], xv[2], xv[3]};
                    // (ds * q - ms) . x = ds * (q . x) - ms * sum(x): sum(x) is shared by
                    // the rows.
                    constexpr uint32_t kOnes = 0x3C003C00u;  // half2 (1, 1)
                    float xsum = 0.0f;
        #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        xsum = dot2(xq[i].x, kOnes, dot2(xq[i].y, kOnes, xsum));
                        xsum = dot2(xq[i].z, kOnes, dot2(xq[i].w, kOnes, xsum));
                    }
                    uint4 q[kQ4kRows];
                    float ds[kQ4kRows];
                    float ms[kQ4kRows];
        #pragma unroll
                    for (int r = 0; r < kQ4kRows; ++r) {
                        const long long row = row0 + r <= rlast ? row0 + r : rlast;
                        q[r] = *reinterpret_cast<const uint4 *>(qs + row * blocks * 128 + s * 16);
                        q4k_meta(*reinterpret_cast<const uint4 *>(meta + (row * blocks + blk) * 16), sub,
                                 ds[r], ms[r]);
                    }
        #pragma unroll
                    for (int r = 0; r < kQ4kRows; ++r) {
                        const uint32_t w[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
                        float pe = 0.0f;  // even weights
                        float po = 0.0f;  // odd weights
        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t lo = w[i] & 0x0F0F0F0Fu;
                            const uint32_t hi = (w[i] >> 4) & 0x0F0F0F0Fu;
                            pe = dot2(grid_pair_to_half2<0x04010400u>(lo), xq[i].x, pe);
                            po = dot2(grid_pair_to_half2<0x04010400u>(hi), xq[i].z, po);
                            pe = dot2(grid_pair_to_half2<0x04030402u>(lo), xq[i].y, pe);
                            po = dot2(grid_pair_to_half2<0x04030402u>(hi), xq[i].w, po);
                        }
                        acc[r] += fmaf(ds[r], pe + po, -ms[r] * xsum);
                    }
                }
            }
    #pragma unroll
        for (int r = 0; r < kQ4kRows; ++r) {
            float a = acc[r];
    #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a += __shfl_down(a, off);
            }
            if (lane == 0 && row0 + r < rows) {
                y[row0 + r] = a;
            }
        }
        }
        return;
    }
    for (long long base = 0; base < n_sub; base += kQ4kChunkSub) {
        const long long len = n_sub - base < kQ4kChunkSub ? n_sub - base : kQ4kChunkSub;
        for (long long i = threadIdx.x; i < len * 32; i += blockDim.x) {
            xs[i] = x[base * 32 + q4k_x_order(i)];
        }
        __syncthreads();
        if (row0 >= rows) {
            __syncthreads();  // keep the barrier count identical across warps
            continue;
        }
        for (long long s = base + lane; s < base + len; s += 32) {
            const long long blk = s / 8;
            const int sub = (int) (s % 8);
            const uint4 * xv = reinterpret_cast<const uint4 *>(xs + (s - base) * 32);
            const uint4 xq[4] = {xv[0], xv[1], xv[2], xv[3]};
            // (ds * q - ms) . x = ds * (q . x) - ms * sum(x): sum(x) is shared by
            // the rows.
            constexpr uint32_t kOnes = 0x3C003C00u;  // half2 (1, 1)
            float xsum = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xsum = dot2(xq[i].x, kOnes, dot2(xq[i].y, kOnes, xsum));
                xsum = dot2(xq[i].z, kOnes, dot2(xq[i].w, kOnes, xsum));
            }
            uint4 q[kQ4kRows];
            float ds[kQ4kRows];
            float ms[kQ4kRows];
#pragma unroll
            for (int r = 0; r < kQ4kRows; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;
                q[r] = *reinterpret_cast<const uint4 *>(qs + row * blocks * 128 + s * 16);
                q4k_meta(*reinterpret_cast<const uint4 *>(meta + (row * blocks + blk) * 16), sub,
                         ds[r], ms[r]);
            }
#pragma unroll
            for (int r = 0; r < kQ4kRows; ++r) {
                const uint32_t w[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
                float pe = 0.0f;  // even weights
                float po = 0.0f;  // odd weights
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t lo = w[i] & 0x0F0F0F0Fu;
                    const uint32_t hi = (w[i] >> 4) & 0x0F0F0F0Fu;
                    pe = dot2(grid_pair_to_half2<0x04010400u>(lo), xq[i].x, pe);
                    po = dot2(grid_pair_to_half2<0x04010400u>(hi), xq[i].z, po);
                    pe = dot2(grid_pair_to_half2<0x04030402u>(lo), xq[i].y, pe);
                    po = dot2(grid_pair_to_half2<0x04030402u>(hi), xq[i].w, po);
                }
                acc[r] += fmaf(ds[r], pe + po, -ms[r] * xsum);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < kQ4kRows; ++r) {
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down(a, off);
        }
        if (lane == 0 && row0 + r < rows) {
            y[row0 + r] = a;
        }
    }
}

constexpr long long kIq4ChunkSub = 256;  // 8192 weights staged per LDS refill
constexpr long long kIq4Rows = 4;        // output rows computed per warp

__global__ void gemv_iq4_kernel(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ meta,
                                const __half * __restrict__ x, float * __restrict__ y,
                                const long long rows, const long long n_sub,
                                const long long chunk_sub) {
    extern __shared__ __half xs[];  // activation chunk

    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    // Each warp owns kIq4Rows consecutive output rows: the activation value is
    // loaded once and reused by all of them, and the accumulators give
    // independent chains.
    const long long row0 = ((long long) blockIdx.x * (blockDim.x / 32) + warp) * kIq4Rows;
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;

    float acc[kIq4Rows] = {};
    // persistent warps (#63): rows of one chunk stage x once, then the warps
    // take row groups of kIq4Rows in turn (the launch sizes the grid to what fits)
    if (n_sub <= chunk_sub) {
        {
            const long long base = 0;
            const long long len = n_sub;
            for (long long i = threadIdx.x; i < len * 32; i += blockDim.x) {
                xs[i] = x[base * 32 + i];
            }
        }
        __syncthreads();
        const long long n_groups = (rows + kIq4Rows - 1) / kIq4Rows;
        const long long stride = (long long) gridDim.x * (blockDim.x / 32);
        for (long long grp = (long long) blockIdx.x * (blockDim.x / 32) + warp; grp < n_groups; grp += stride) {
            const long long row0 = grp * kIq4Rows;
            float acc[kIq4Rows] = {};
            {
                const long long base = 0;
                const long long len = n_sub;
                for (long long s = base + lane; s < base + len; s += 32) {
                    const long long blk = s / 8;
                    const int sub = (int) (s % 8);
                    const uint4 * xv = reinterpret_cast<const uint4 *>(xs + (s - base) * 32);
                    const uint4 xq[4] = {xv[0], xv[1], xv[2], xv[3]};
                    // the low nibbles of word i are weights 4i..4i+3, the high ones
                    // 16+4i..16+4i+3
                    const uint32_t xl[8] = {xq[0].x, xq[0].y, xq[0].z, xq[0].w,
                                            xq[1].x, xq[1].y, xq[1].z, xq[1].w};
                    const uint32_t xh[8] = {xq[2].x, xq[2].y, xq[2].z, xq[2].w,
                                            xq[3].x, xq[3].y, xq[3].z, xq[3].w};
                    uint4 q[kIq4Rows];
                    uint2 mt[kIq4Rows];
        #pragma unroll
                    for (int r = 0; r < kIq4Rows; ++r) {
                        const long long row = row0 + r <= rlast ? row0 + r : rlast;  // clamped, never
                                                                                     // used when masked
                        q[r] = *reinterpret_cast<const uint4 *>(qs + row * blocks * 128 + s * 16);
                        mt[r] = *reinterpret_cast<const uint2 *>(meta + (row * blocks + blk) * 8);
                    }
        #pragma unroll
                    for (int r = 0; r < kIq4Rows; ++r) {
                        const uint32_t w[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
                        float pl = 0.0f;
                        float ph = 0.0f;
        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t vl = iq4_lookup(w[i] & 0x0F0F0F0Fu);
                            const uint32_t vh = iq4_lookup((w[i] >> 4) & 0x0F0F0F0Fu);
                            pl = dot2(iq4_pair_to_half2<0x04010400u>(vl), xl[2 * i], pl);
                            ph = dot2(iq4_pair_to_half2<0x04010400u>(vh), xh[2 * i], ph);
                            pl = dot2(iq4_pair_to_half2<0x04030402u>(vl), xl[2 * i + 1], pl);
                            ph = dot2(iq4_pair_to_half2<0x04030402u>(vh), xh[2 * i + 1], ph);
                        }
                        acc[r] = fmaf(iq4_meta(mt[r], sub), pl + ph, acc[r]);
                    }
                }
            }
    #pragma unroll
        for (int r = 0; r < kIq4Rows; ++r) {
            float a = acc[r];
    #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a += __shfl_down(a, off);
            }
            if (lane == 0 && row0 + r < rows) {
                y[row0 + r] = a;
            }
        }
        }
        return;
    }
    for (long long base = 0; base < n_sub; base += chunk_sub) {
        const long long len = n_sub - base < chunk_sub ? n_sub - base : chunk_sub;
        for (long long i = threadIdx.x; i < len * 32; i += blockDim.x) {
            xs[i] = x[base * 32 + i];
        }
        __syncthreads();
        if (row0 >= rows) {
            __syncthreads();  // keep the barrier count identical across warps
            continue;
        }
        for (long long s = base + lane; s < base + len; s += 32) {
            const long long blk = s / 8;
            const int sub = (int) (s % 8);
            const uint4 * xv = reinterpret_cast<const uint4 *>(xs + (s - base) * 32);
            const uint4 xq[4] = {xv[0], xv[1], xv[2], xv[3]};
            // the low nibbles of word i are weights 4i..4i+3, the high ones
            // 16+4i..16+4i+3
            const uint32_t xl[8] = {xq[0].x, xq[0].y, xq[0].z, xq[0].w,
                                    xq[1].x, xq[1].y, xq[1].z, xq[1].w};
            const uint32_t xh[8] = {xq[2].x, xq[2].y, xq[2].z, xq[2].w,
                                    xq[3].x, xq[3].y, xq[3].z, xq[3].w};
            uint4 q[kIq4Rows];
            uint2 mt[kIq4Rows];
#pragma unroll
            for (int r = 0; r < kIq4Rows; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;  // clamped, never
                                                                             // used when masked
                q[r] = *reinterpret_cast<const uint4 *>(qs + row * blocks * 128 + s * 16);
                mt[r] = *reinterpret_cast<const uint2 *>(meta + (row * blocks + blk) * 8);
            }
#pragma unroll
            for (int r = 0; r < kIq4Rows; ++r) {
                const uint32_t w[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
                float pl = 0.0f;
                float ph = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t vl = iq4_lookup(w[i] & 0x0F0F0F0Fu);
                    const uint32_t vh = iq4_lookup((w[i] >> 4) & 0x0F0F0F0Fu);
                    pl = dot2(iq4_pair_to_half2<0x04010400u>(vl), xl[2 * i], pl);
                    ph = dot2(iq4_pair_to_half2<0x04010400u>(vh), xh[2 * i], ph);
                    pl = dot2(iq4_pair_to_half2<0x04030402u>(vl), xl[2 * i + 1], pl);
                    ph = dot2(iq4_pair_to_half2<0x04030402u>(vh), xh[2 * i + 1], ph);
                }
                acc[r] = fmaf(iq4_meta(mt[r], sub), pl + ph, acc[r]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < kIq4Rows; ++r) {
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down(a, off);
        }
        if (lane == 0 && row0 + r < rows) {
            y[row0 + r] = a;
        }
    }
}


// Q4_K and IQ4_XS for NT = 2..4 tokens (#126): the IQ3_S NT scheme. The
// activations come in their natural order from global memory; for Q4_K the
// (even, odd) half2 pairs the single-token kernel stages in LDS are built
// with two byte permutes per pair, so the products and their order (and the
// results) are the single-token kernel's.
template <int NT, int R>
__device__ __forceinline__ void q4k_ntg_body(const uint8_t * __restrict__ qs,
                                    const uint8_t * __restrict__ meta,
                                    const __half * __restrict__ x, float * __restrict__ y,
                                    const long long rows, const long long n_sub, const long long blk,
        uint8_t * __restrict__ /* lds: none */) {
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blk * (blockDim.x / 32) + warp) * R;
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;
    const long long k = n_sub * 32;

    float acc[R][NT] = {};
    if (row0 < rows) {
        for (long long s = lane; s < n_sub; s += 32) {
            const long long blk = s / 8;
            const int sub = (int) (s % 8);
            // x in q4k_x_order: per 8-weight run (x0,x2) (x4,x6) (x1,x3) (x5,x7)
            uint4 xq[NT][4];
            float xsum[NT];
            constexpr uint32_t kOnes = 0x3C003C00u;  // half2 (1, 1)
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint4 * xv = reinterpret_cast<const uint4 *>(x + t * k + s * 32);
                xsum[t] = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 n = xv[i];
                    xq[t][i] = make_uint4(__builtin_amdgcn_perm(n.y, n.x, 0x05040100u),
                                          __builtin_amdgcn_perm(n.w, n.z, 0x05040100u),
                                          __builtin_amdgcn_perm(n.y, n.x, 0x07060302u),
                                          __builtin_amdgcn_perm(n.w, n.z, 0x07060302u));
                    xsum[t] = dot2(xq[t][i].x, kOnes, dot2(xq[t][i].y, kOnes, xsum[t]));
                    xsum[t] = dot2(xq[t][i].z, kOnes, dot2(xq[t][i].w, kOnes, xsum[t]));
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;
                const uint4 q = *reinterpret_cast<const uint4 *>(qs + row * blocks * 128 + s * 16);
                float ds;
                float ms;
                q4k_meta(*reinterpret_cast<const uint4 *>(meta + (row * blocks + blk) * 16), sub, ds,
                         ms);
                const uint32_t w[4] = {q.x, q.y, q.z, q.w};
                float pe[NT] = {};
                float po[NT] = {};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t lo = w[i] & 0x0F0F0F0Fu;
                    const uint32_t hi = (w[i] >> 4) & 0x0F0F0F0Fu;
                    const uint32_t l0 = grid_pair_to_half2<0x04010400u>(lo);
                    const uint32_t h0 = grid_pair_to_half2<0x04010400u>(hi);
                    const uint32_t l1 = grid_pair_to_half2<0x04030402u>(lo);
                    const uint32_t h1 = grid_pair_to_half2<0x04030402u>(hi);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        pe[t] = dot2(l0, xq[t][i].x, pe[t]);
                        po[t] = dot2(h0, xq[t][i].z, po[t]);
                        pe[t] = dot2(l1, xq[t][i].y, pe[t]);
                        po[t] = dot2(h1, xq[t][i].w, po[t]);
                    }
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[r][t] += fmaf(ds, pe[t] + po[t], -ms * xsum[t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down(v, off);
            }
            if (lane == 0 && row0 + r < rows) {
                y[t * rows + row0 + r] = v;
            }
        }
    }
}

template <int NT, int R>
__global__ void gemv_q4k_ntg_kernel(const uint8_t * __restrict__ qs,
                                    const uint8_t * __restrict__ meta,
                                    const __half * __restrict__ x, float * __restrict__ y,
                                    const long long rows, const long long n_sub) {
    q4k_ntg_body<NT, R>(qs, meta, x, y, rows, n_sub, (long long) blockIdx.x, nullptr);
}

template <int NT, int R>
__device__ __forceinline__ void iq4_ntg_body(const uint8_t * __restrict__ qs,
                                    const uint8_t * __restrict__ meta,
                                    const __half * __restrict__ x, float * __restrict__ y,
                                    const long long rows, const long long n_sub, const long long blk,
        uint8_t * __restrict__ /* lds: none */) {
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blk * (blockDim.x / 32) + warp) * R;
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;
    const long long k = n_sub * 32;

    float acc[R][NT] = {};
    if (row0 < rows) {
        for (long long s = lane; s < n_sub; s += 32) {
            const int sub = (int) (s % 8);
            uint32_t xl[NT][8];  // weights 0..15
            uint32_t xh[NT][8];  // weights 16..31
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint4 * xv = reinterpret_cast<const uint4 *>(x + t * k + s * 32);
                const uint4 a = xv[0], b = xv[1], c = xv[2], e = xv[3];
                xl[t][0] = a.x; xl[t][1] = a.y; xl[t][2] = a.z; xl[t][3] = a.w;
                xl[t][4] = b.x; xl[t][5] = b.y; xl[t][6] = b.z; xl[t][7] = b.w;
                xh[t][0] = c.x; xh[t][1] = c.y; xh[t][2] = c.z; xh[t][3] = c.w;
                xh[t][4] = e.x; xh[t][5] = e.y; xh[t][6] = e.z; xh[t][7] = e.w;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;
                const long long rb = __builtin_amdgcn_readfirstlane((int) row) * blocks;  // SGPR bases
                const uint32_t so = (uint32_t) s;
                const uint4 q = *reinterpret_cast<const uint4 *>(qs + rb * 128 + so * 16u);
                const uint2 mt = *reinterpret_cast<const uint2 *>(meta + rb * 8 + (so / 8u) * 8u);
                const uint32_t w[4] = {q.x, q.y, q.z, q.w};
                float pl[NT] = {};
                float ph[NT] = {};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t vl = iq4_lookup(w[i] & 0x0F0F0F0Fu);
                    const uint32_t vh = iq4_lookup((w[i] >> 4) & 0x0F0F0F0Fu);
                    const uint32_t l0 = iq4_pair_to_half2<0x04010400u>(vl);
                    const uint32_t h0 = iq4_pair_to_half2<0x04010400u>(vh);
                    const uint32_t l1 = iq4_pair_to_half2<0x04030402u>(vl);
                    const uint32_t h1 = iq4_pair_to_half2<0x04030402u>(vh);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        pl[t] = dot2(l0, xl[t][2 * i], pl[t]);
                        ph[t] = dot2(h0, xh[t][2 * i], ph[t]);
                        pl[t] = dot2(l1, xl[t][2 * i + 1], pl[t]);
                        ph[t] = dot2(h1, xh[t][2 * i + 1], ph[t]);
                    }
                }
                const float dl = iq4_meta(mt, sub);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[r][t] = fmaf(dl, pl[t] + ph[t], acc[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down(v, off);
            }
            if (lane == 0 && row0 + r < rows) {
                y[t * rows + row0 + r] = v;
            }
        }
    }
}

template <int NT, int R>
__global__ void gemv_iq4_ntg_kernel(const uint8_t * __restrict__ qs,
                                    const uint8_t * __restrict__ meta,
                                    const __half * __restrict__ x, float * __restrict__ y,
                                    const long long rows, const long long n_sub) {
    iq4_ntg_body<NT, R>(qs, meta, x, y, rows, n_sub, (long long) blockIdx.x, nullptr);
}

// The IQ2 family's 8 weights against NT activation groups, with the two
// dot2 chains of the single-token kernels in their order: out[t] += pa + pb.
template <int NT>
__device__ inline void iq2_dot(const uint32_t w0, const uint32_t w1, const uint32_t w2,
                               const uint32_t w3, const uint4 (&xq)[NT], float (&out)[NT]) {
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float pa = dot2(w0, xq[t].x, 0.0f);
        float pb = dot2(w2, xq[t].z, 0.0f);
        pa = dot2(w1, xq[t].y, pa);
        pb = dot2(w3, xq[t].w, pb);
        out[t] += pa + pb;
    }
}

// The NT activation groups l (8 halves each) of sub-block s, from global memory.
template <int NT>
__device__ inline void load_xq(const __half * x, const long long k, const long long s, const int l,
                               uint4 (&xq)[NT]) {
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        xq[t] = reinterpret_cast<const uint4 *>(x + t * k + s * 32)[l];
    }
}

// Writes acc[R][NT] (lane 0 after the warp reduction): y[t * rows + row].
template <int NT, int R>
__device__ inline void store_acc(float (&acc)[R][NT], float * y, const long long row0,
                                 const long long rows, const int lane) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down(v, off);
            }
            if (lane == 0 && row0 + r < rows) {
                y[t * rows + row0 + r] = v;
            }
        }
    }
}

// IQ2_XS / IQ2_XXS / IQ2_S for NT = 2..4 tokens (#126): the IQ3_S NT scheme.
template <int NT, int R>
__device__ __forceinline__ void iq2xs_ntg_body(const uint8_t * __restrict__ qs,
                                      const uint8_t * __restrict__ sc,
                                      const uint8_t * __restrict__ d,
                                      const __half * __restrict__ x, float * __restrict__ y,
                                      const long long rows, const long long n_sub, const long long blk,
        uint8_t * __restrict__ lds) {
    uint64_t * grid = reinterpret_cast<uint64_t *>(lds);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        grid[i] = omph::quant::kIq2xsGrid[i];
    }
    __syncthreads();
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blk * (blockDim.x / 32) + warp) * R;
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;
    const long long k = n_sub * 32;
    float acc[R][NT] = {};
    if (row0 < rows) {
        for (long long s = lane; s < n_sub; s += 32) {
            const long long blk = s / 8;
            const int ib = (int) (s % 8);
            uint32_t ent[R][2];
            float dbl[R][2];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;
                const uint16_t * e =
                    reinterpret_cast<const uint16_t *>(qs + row * blocks * 64 + s * 8);
                ent[r][0] = (uint32_t) e[0] | ((uint32_t) e[1] << 16);
                ent[r][1] = (uint32_t) e[2] | ((uint32_t) e[3] << 16);
                const uint8_t scb = sc[row * blocks * 8 + blk * 8 + ib];
                const float dv =
                    __half2float(*reinterpret_cast<const __half *>(d + row * blocks * 2 + blk * 2));
                dbl[r][0] = dv * (0.5f + (float) (scb & 0xF)) * 0.25f;
                dbl[r][1] = dv * (0.5f + (float) (scb >> 4)) * 0.25f;
            }
            float sub[R][2][NT] = {};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                uint4 xq[NT];
                load_xq<NT>(x, k, s, l, xq);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t e = (ent[r][l >> 1] >> (16 * (l & 1))) & 0xFFFFu;
                    const uint64_t g = grid[e & 511u];
                    const uint32_t g1 = (uint32_t) g;
                    const uint32_t g2 = (uint32_t) (g >> 32);
                    const uint32_t f = e >> 9;
                    const uint32_t par = (uint32_t) __builtin_popcount(f) & 1u;
                    const uint32_t sgn = ((f & 0xFu) << 12) | ((f >> 4) << 29) | (par << 28);
                    constexpr uint32_t kSign2 = 0x80008000u;
                    iq2_dot<NT>((sgn & kSign2) | grid_pair_to_half2<0x04010400u>(g1),
                                ((sgn << 1) & kSign2) | grid_pair_to_half2<0x04030402u>(g1),
                                ((sgn << 2) & kSign2) | grid_pair_to_half2<0x04010400u>(g2),
                                ((sgn << 3) & kSign2) | grid_pair_to_half2<0x04030402u>(g2), xq,
                                sub[r][l >> 1]);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[r][t] = fmaf(dbl[r][0], sub[r][0][t], acc[r][t]);
                    acc[r][t] = fmaf(dbl[r][1], sub[r][1][t], acc[r][t]);
                }
            }
        }
    }
    store_acc<NT, R>(acc, y, row0, rows, lane);
}

template <int NT, int R>
__global__ void gemv_iq2xs_ntg_kernel(const uint8_t * __restrict__ qs,
                                      const uint8_t * __restrict__ sc,
                                      const uint8_t * __restrict__ d,
                                      const __half * __restrict__ x, float * __restrict__ y,
                                      const long long rows, const long long n_sub) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[4096];
    iq2xs_ntg_body<NT, R>(qs, sc, d, x, y, rows, n_sub, (long long) blockIdx.x, lds);
}

template <int NT, int R>
__device__ __forceinline__ void iq2xxs_ntg_body(const uint8_t * __restrict__ qs,
                                       const uint8_t * __restrict__ d,
                                       const __half * __restrict__ x, float * __restrict__ y,
                                       const long long rows, const long long n_sub, const long long blk,
        uint8_t * __restrict__ lds) {
    uint64_t * grid = reinterpret_cast<uint64_t *>(lds);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        grid[i] = omph::quant::kIq2xxsGrid[i];
    }
    __syncthreads();
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blk * (blockDim.x / 32) + warp) * R;
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;
    const long long k = n_sub * 32;
    float acc[R][NT] = {};
    if (row0 < rows) {
        for (long long s = lane; s < n_sub; s += 32) {
            const long long blk = s / 8;
            uint32_t aux0[R];
            uint32_t aux1[R];
            float db[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;
                const uint32_t * w =
                    reinterpret_cast<const uint32_t *>(qs + row * blocks * 64 + s * 8);
                aux0[r] = w[0];
                aux1[r] = w[1];
                const float dv =
                    __half2float(*reinterpret_cast<const __half *>(d + row * blocks * 2 + blk * 2));
                db[r] = dv * (0.5f + (float) (aux1[r] >> 28)) * 0.25f;
            }
            float part[R][NT] = {};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                uint4 xq[NT];
                load_xq<NT>(x, k, s, l, xq);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint64_t g = grid[(aux0[r] >> (8 * l)) & 0xFFu];
                    const uint32_t g1 = (uint32_t) g;
                    const uint32_t g2 = (uint32_t) (g >> 32);
                    const uint32_t sgn = iq3xxs_group_signs(aux1[r], l);
                    constexpr uint32_t kSign2 = 0x80008000u;
                    iq2_dot<NT>((sgn & kSign2) | grid_pair_to_half2<0x04010400u>(g1),
                                ((sgn << 1) & kSign2) | grid_pair_to_half2<0x04030402u>(g1),
                                ((sgn << 2) & kSign2) | grid_pair_to_half2<0x04010400u>(g2),
                                ((sgn << 3) & kSign2) | grid_pair_to_half2<0x04030402u>(g2), xq,
                                part[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[r][t] = fmaf(db[r], part[r][t], acc[r][t]);
                }
            }
        }
    }
    store_acc<NT, R>(acc, y, row0, rows, lane);
}

template <int NT, int R>
__global__ void gemv_iq2xxs_ntg_kernel(const uint8_t * __restrict__ qs,
                                       const uint8_t * __restrict__ d,
                                       const __half * __restrict__ x, float * __restrict__ y,
                                       const long long rows, const long long n_sub) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[2048];
    iq2xxs_ntg_body<NT, R>(qs, d, x, y, rows, n_sub, (long long) blockIdx.x, lds);
}

template <int NT, int R>
__device__ __forceinline__ void iq2s_ntg_body(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ sg,
                                     const uint8_t * __restrict__ qh, const uint8_t * __restrict__ sc,
                                     const uint8_t * __restrict__ d, const __half * __restrict__ x,
                                     float * __restrict__ y, const long long rows,
                                     const long long n_sub, const long long blk,
        uint8_t * __restrict__ lds) {
    uint64_t * grid = reinterpret_cast<uint64_t *>(lds);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        grid[i] = omph::quant::kIq2sGrid[i];
    }
    __syncthreads();
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blk * (blockDim.x / 32) + warp) * R;
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;
    const long long k = n_sub * 32;
    float acc[R][NT] = {};
    if (row0 < rows) {
        for (long long s = lane; s < n_sub; s += 32) {
            const long long blk = s / 8;
            const int ib = (int) (s % 8);
            uint32_t qsw[R];
            uint32_t sgw[R];
            uint32_t qhb[R];
            float dbl[R][2];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;
                qsw[r] = *reinterpret_cast<const uint32_t *>(qs + row * blocks * 32 + s * 4);
                sgw[r] = *reinterpret_cast<const uint32_t *>(sg + row * blocks * 32 + s * 4);
                qhb[r] = qh[row * blocks * 8 + s];
                const uint8_t scb = sc[row * blocks * 8 + blk * 8 + ib];
                const float dv =
                    __half2float(*reinterpret_cast<const __half *>(d + row * blocks * 2 + blk * 2));
                dbl[r][0] = dv * (0.5f + (float) (scb & 0xF)) * 0.25f;
                dbl[r][1] = dv * (0.5f + (float) (scb >> 4)) * 0.25f;
            }
            float sub[R][2][NT] = {};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                uint4 xq[NT];
                load_xq<NT>(x, k, s, l, xq);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t lo = (qsw[r] >> (8 * l)) & 0xFFu;
                    const uint32_t hi = ((qhb[r] >> (2 * l)) & 3u) << 8;
                    const uint64_t g = grid[lo | hi];
                    const uint32_t g1 = (uint32_t) g;
                    const uint32_t g2 = (uint32_t) (g >> 32);
                    constexpr uint32_t kSign2 = 0x80008000u;
                    iq2_dot<NT>(((sgw[r] << (4 * l)) & kSign2) | grid_pair_to_half2<0x04010400u>(g1),
                                ((sgw[r] << (4 * l + 1)) & kSign2) |
                                    grid_pair_to_half2<0x04030402u>(g1),
                                ((sgw[r] << (4 * l + 2)) & kSign2) |
                                    grid_pair_to_half2<0x04010400u>(g2),
                                ((sgw[r] << (4 * l + 3)) & kSign2) |
                                    grid_pair_to_half2<0x04030402u>(g2),
                                xq, sub[r][l >> 1]);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[r][t] = fmaf(dbl[r][0], sub[r][0][t], acc[r][t]);
                    acc[r][t] = fmaf(dbl[r][1], sub[r][1][t], acc[r][t]);
                }
            }
        }
    }
    store_acc<NT, R>(acc, y, row0, rows, lane);
}

template <int NT, int R>
__global__ void gemv_iq2s_ntg_kernel(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ sg,
                                     const uint8_t * __restrict__ qh, const uint8_t * __restrict__ sc,
                                     const uint8_t * __restrict__ d, const __half * __restrict__ x,
                                     float * __restrict__ y, const long long rows,
                                     const long long n_sub) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[8192];
    iq2s_ntg_body<NT, R>(qs, sg, qh, sc, d, x, y, rows, n_sub, (long long) blockIdx.x, lds);
}

// Q2_K for NT = 2..4 tokens (#126): the single-token kernel's 128-weight groups
// with the activations read from global memory (natural order) per token.
template <int NT, int R>
__device__ __forceinline__ void q2k_ntg_body(const uint8_t * __restrict__ sc, const uint8_t * __restrict__ qs,
                                    const uint8_t * __restrict__ d, const uint8_t * __restrict__ dmin,
                                    const __half * __restrict__ x, float * __restrict__ y,
                                    const long long rows, const long long n_sub, const long long blk,
        uint8_t * __restrict__ /* lds: none */) {
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blk * (blockDim.x / 32) + warp) * R;
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;
    const long long k = n_sub * 32;
    const long long n_groups = n_sub / 4;
    float acc[R][NT] = {};
    if (row0 < rows) {
        for (long long g = lane; g < n_groups; g += 32) {
            const long long blk = g >> 1;
            const int half = (int) (g & 1);
            constexpr uint32_t kOnes = 0x3C003C00u;  // half2 (1, 1)
            uint32_t wa[R][4];
            uint32_t wb[R][4];
            uint64_t scw[R];
            float dv[R];
            float mv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;
                const uint8_t * qrow = qs + row * blocks * 64 + g * 32;
                scw[r] = *reinterpret_cast<const uint64_t *>(sc + row * blocks * 16 + blk * 16 +
                                                             half * 8);
                dv[r] = __half2float(*reinterpret_cast<const __half *>(d + row * blocks * 2 + blk * 2));
                mv[r] = __half2float(
                    *reinterpret_cast<const __half *>(dmin + row * blocks * 2 + blk * 2));
                const uint4 qa = *reinterpret_cast<const uint4 *>(qrow);
                const uint4 qb = *reinterpret_cast<const uint4 *>(qrow + 16);
                wa[r][0] = qa.x; wa[r][1] = qa.y; wa[r][2] = qa.z; wa[r][3] = qa.w;
                wb[r][0] = qb.x; wb[r][1] = qb.y; wb[r][2] = qb.z; wb[r][3] = qb.w;
            }
            float pr[R][NT] = {};
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int shift = (u >> 1) * 2;
                // this 16-weight sub-block's activations, per token: 4 uint2 each
                uint2 xu[NT][4];
                float xsum[NT];
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint2 * xh = reinterpret_cast<const uint2 *>(x + t * k + g * 128);
                    float v = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        xu[t][q] = xh[u * 4 + q];
                        v = dot2(xu[t][q].x, kOnes, dot2(xu[t][q].y, kOnes, v));
                    }
                    xsum[t] = v;
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t scb = (uint32_t) (scw[r] >> (8 * u)) & 0xFFu;
                    float ca[NT] = {};
                    float cb[NT] = {};
#pragma unroll
                    for (int q = 0; q < 4; q += 2) {
                        const uint32_t c0 = (((u & 1) ? wb[r] : wa[r])[q] >> shift) & 0x03030303u;
                        const uint32_t c1 = (((u & 1) ? wb[r] : wa[r])[q + 1] >> shift) & 0x03030303u;
                        const uint32_t a0 = grid_pair_to_half2<0x04010400u>(c0);
                        const uint32_t b0 = grid_pair_to_half2<0x04010400u>(c1);
                        const uint32_t a1 = grid_pair_to_half2<0x04030402u>(c0);
                        const uint32_t b1 = grid_pair_to_half2<0x04030402u>(c1);
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            ca[t] = dot2(a0, xu[t][q].x, ca[t]);
                            cb[t] = dot2(b0, xu[t][q + 1].x, cb[t]);
                            ca[t] = dot2(a1, xu[t][q].y, ca[t]);
                            cb[t] = dot2(b1, xu[t][q + 1].y, cb[t]);
                        }
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        pr[r][t] = fmaf(dv[r] * (float) (scb & 0xFu), ca[t] + cb[t], pr[r][t]);
                        pr[r][t] = fmaf(-mv[r] * (float) (scb >> 4), xsum[t], pr[r][t]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[r][t] += pr[r][t];
                }
            }
        }
    }
    store_acc<NT, R>(acc, y, row0, rows, lane);
}

template <int NT, int R>
__global__ void gemv_q2k_ntg_kernel(const uint8_t * __restrict__ sc, const uint8_t * __restrict__ qs,
                                    const uint8_t * __restrict__ d, const uint8_t * __restrict__ dmin,
                                    const __half * __restrict__ x, float * __restrict__ y,
                                    const long long rows, const long long n_sub) {
    q2k_ntg_body<NT, R>(sc, qs, d, dmin, x, y, rows, n_sub, (long long) blockIdx.x, nullptr);
}

// IQ3_S on WMMA tiles (#178, M9 stage C): the tensor is stored in 16-row tiles
// (format/repack.hh's IQ3_S tiles) where each of a wave's 32 lanes (row
// l % 16, half h = l / 16) finds its bytes for a 256-weight block contiguous.
// A lane decodes its row's weights 16 h .. 16 h + 15 of each sub-block (grid
// in LDS as half2 pairs, the pair-ordered sign bits OR-ed in, the block scale
// applied in f16) straight into WMMA A operands; B holds up to 16 tokens' x
// with the same k permutation, so one launch serves 1..16 tokens. A WMMA
// output column does not depend on the other columns, and the k split over a
// workgroup's waves (summed in LDS in a fixed order) does not depend on the
// token count: every row is bit-identical whatever NT (speculative identity,
// #161). The weights enter the WMMAs as f16 (scale x grid value), as in the
// prefill GEMM. 1 token: 12.9 vs 13.0 ms, 4 tokens 13.3 vs 15.1, 16 tokens
// 13.8 for all 144 tensors (bench/gemv/iq3s_wil.hip).
using qd::tile_h8;
typedef float tile_f8 __attribute__((ext_vector_type(8)));
constexpr int kTileKW = 4;                  // waves per tile: the k split (fixed: identity)
constexpr int kTileTiles = 8 / kTileKW;     // tiles per 8-wave workgroup
constexpr int kTileMaxTokens = 16;

// KW: the waves that split a tile's k (the fixed kTileKW everywhere but the
// MoE down projections, #522: their k = 512 is 2 blocks, so 4 waves left 2
// idle; 2 waves sum the same 2 partials in the same order, plus no zeros)
template <class TD, int NT, int KW = kTileKW>
__device__ __forceinline__ void tiles_body(const uint8_t * __restrict__ wt, const __half * __restrict__ x,
                                           float * __restrict__ y, const long long rows, const long long blocks,
                                           const long long blk, uint8_t * __restrict__ lds) {
    constexpr int kTiles = 8 / KW;
    float (*red)[16][17] = reinterpret_cast<float (*)[16][17]>(lds + TD::kLds);
    const int tid = (int) threadIdx.x;
    TD::init(lds);
    __syncthreads();
    const int lane = tid & 31;
    const int wv = tid >> 5;
    const int tl = wv / KW;
    const int kp = wv % KW;
    const int h = lane >> 4;
    const int t = lane & 15;  // B column: the token
    const long long tile = (long long) blk * kTiles + tl;
    const bool valid = tile < rows / 16;
    const long long k = blocks * 256;
    const long long per = (blocks + KW - 1) / KW;
    const long long b0 = kp * per;
    const long long b1 = valid ? (b0 + per < blocks ? b0 + per : blocks) : b0;
    tile_f8 acc = {};
    for (long long b = b0; b < b1; ++b) {
        const typename TD::Blk kb = TD::load(wt + (tile * blocks + b) * TD::kBytes, lane);
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const long long s = b * 8 + sb;
#pragma unroll
            for (int gl = 0; gl < 2; ++gl) {
                const tile_h8 a = TD::frag(lds, kb, sb, gl, h);
                tile_h8 bv = {};
                if (t < NT) {
                    bv = *reinterpret_cast<const tile_h8 *>(x + t * k + s * 32 + h * 16 + gl * 8);
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, bv, acc);
            }
        }
    }
    // D: lane -> token lane % 16, rows h * 8 + v; the k slices summed in order
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        red[wv][h * 8 + v][t] = acc[v];
    }
    __syncthreads();
    // (tiles x 16 rows x NT tokens) sums: more than the 256 threads past 8 tokens
    for (int idx = tid; idx < kTiles * 16 * NT; idx += blockDim.x) {
        const int tt2 = idx / (16 * NT);
        const int m = (idx / NT) % 16;
        const int tt = idx % NT;
        float sum = red[tt2 * KW][m][tt];
#pragma unroll
        for (int i = 1; i < KW; ++i) {
            sum += red[tt2 * KW + i][m][tt];
        }
        const long long row = ((long long) blk * kTiles + tt2) * 16 + m;
        if (row < rows) {
            y[tt * rows + row] = sum;
        }
    }
}

template <class TD, int NT>
__global__ __launch_bounds__(256) void gemv_tiles_kernel(const uint8_t * __restrict__ wt,
                                                        const __half * __restrict__ x, float * __restrict__ y,
                                                        const long long rows, const long long blocks) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[TD::kLds + 8704];
    tiles_body<TD, NT>(wt, x, y, rows, blocks, (long long) blockIdx.x, lds);
}

template <class TD, int NT>
bool launch_tiles(const void * packed, const void * x_f16, float * y, const int64_t rows, const int64_t k,
                  hipStream_t stream) {
    if (rows % 16 != 0 || k % 256 != 0) {
        return false;
    }
    const unsigned grid = (unsigned) ((rows / 16 + kTileTiles - 1) / kTileTiles);
    gemv_tiles_kernel<TD, NT><<<grid, 256, 0, stream>>>(static_cast<const uint8_t *>(packed),
                                                        static_cast<const __half *>(x_f16), y, rows, k / 256);
    return hipGetLastError() == hipSuccess;
}

// Qwen4's hyper-connection gate (#578), a decode step's or a verification's
// (nt <= 16 B columns; each token's result does not depend on the others).
// down: lo = silu(W xn / hc) in f16, one 16-row tile per workgroup, its k split
// over the 8 waves.
template <class TD>
__global__ __launch_bounds__(256, 8) void gemv_hc_down_kernel(const uint8_t * __restrict__ wt,
                                                              const __half * __restrict__ x,
                                                              __half * __restrict__ y, const long long rows,
                                                              const long long blocks, const int nt,
                                                              const float scale) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[TD::kLds + 8704];
    float (*red)[16][17] = reinterpret_cast<float (*)[16][17]>(lds + TD::kLds);
    const int tid = (int) threadIdx.x;
    TD::init(lds);
    __syncthreads();
    const int lane = tid & 31;
    const int wv = tid >> 5;
    const int h = lane >> 4;
    const int t = lane & 15;
    const long long tile = blockIdx.x;
    const long long per = (blocks + 7) / 8;
    const long long b1 = (wv + 1) * per < blocks ? (wv + 1) * per : blocks;
    tile_f8 acc = {};
    for (long long b = wv * per; b < b1; ++b) {
        const typename TD::Blk kb = TD::load(wt + (tile * blocks + b) * TD::kBytes, lane);
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
#pragma unroll
            for (int gl = 0; gl < 2; ++gl) {
                const tile_h8 a = TD::frag(lds, kb, sb, gl, h);
                tile_h8 bv = {};
                if (t < nt) {
                    bv = *reinterpret_cast<const tile_h8 *>(x + (t * blocks + b) * 256 + sb * 32 + h * 16 + gl * 8);
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, bv, acc);
            }
        }
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        red[wv][h * 8 + v][t] = acc[v];
    }
    __syncthreads();
    const int m = tid & 15;
    const int tt = tid >> 4;
    if (tt < nt) {
        float sum = red[0][m][tt];
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            sum += red[i][m][tt];
        }
        const float v = sum * scale;
        y[tt * rows + tile * 16 + m] = __float2half(v / (1.0f + expf(-v)));
    }
}

// up + hc_gated_mean: the 256-wide lo is one block per tile, so a wave takes a
// whole tile; a workgroup holds the same 32 dims of the 4 streams and writes
// their mean, y + y_lo.
template <class TD>
__global__ __launch_bounds__(256, 8) void gemv_hc_up_kernel(const uint8_t * __restrict__ wt,
                                                            const __half * __restrict__ lo,
                                                            const float * __restrict__ xn, __half * __restrict__ y,
                                                            __half * __restrict__ y_lo, const long long ne,
                                                            const int nt) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[TD::kLds + 8704];
    float (*red)[16][17] = reinterpret_cast<float (*)[16][17]>(lds + TD::kLds);
    const int tid = (int) threadIdx.x;
    TD::init(lds);
    __syncthreads();
    const int lane = tid & 31;
    const int wv = tid >> 5;  // stream wv / 2, tile wv % 2 of the workgroup's two
    const int h = lane >> 4;
    const int t = lane & 15;
    const long long tile = (wv >> 1) * (ne / 16) + 2 * (long long) blockIdx.x + (wv & 1);
    tile_f8 acc = {};
    const typename TD::Blk kb = TD::load(wt + tile * TD::kBytes, lane);
#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
#pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            const tile_h8 a = TD::frag(lds, kb, sb, gl, h);
            tile_h8 bv = {};
            if (t < nt) {
                bv = *reinterpret_cast<const tile_h8 *>(lo + t * 256 + sb * 32 + h * 16 + gl * 8);
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, bv, acc);
        }
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        red[wv][h * 8 + v][t] = acc[v];
    }
    __syncthreads();
    for (int idx = tid; idx < 32 * nt; idx += blockDim.x) {
        const int m = idx & 31;
        const long long tt = idx >> 5;
        const long long d = 32 * (long long) blockIdx.x + m;
        float s = 0.0f;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            s += xn[(tt * 4 + st) * ne + d] / (1.0f + expf(-red[2 * st + (m >> 4)][m & 15][tt]));
        }
        const float v = s / 4.0f;
        const __half hv = __float2half(v);
        y[tt * ne + d] = hv;
        y_lo[tt * ne + d] = __float2half(v - __half2float(hv));
    }
}

// 1..16 tokens in one launch (a compile-time NT per count)
template <class TD>
bool launch_tiles_n(const int nt, const void * packed, const void * x_f16, float * y, const int64_t rows,
                    const int64_t k, hipStream_t stream) {
    switch (nt) {
        case 1: return launch_tiles<TD, 1>(packed, x_f16, y, rows, k, stream);
        case 2: return launch_tiles<TD, 2>(packed, x_f16, y, rows, k, stream);
        case 3: return launch_tiles<TD, 3>(packed, x_f16, y, rows, k, stream);
        case 4: return launch_tiles<TD, 4>(packed, x_f16, y, rows, k, stream);
        case 5: return launch_tiles<TD, 5>(packed, x_f16, y, rows, k, stream);
        case 6: return launch_tiles<TD, 6>(packed, x_f16, y, rows, k, stream);
        case 7: return launch_tiles<TD, 7>(packed, x_f16, y, rows, k, stream);
        case 8: return launch_tiles<TD, 8>(packed, x_f16, y, rows, k, stream);
        case 9: return launch_tiles<TD, 9>(packed, x_f16, y, rows, k, stream);
        case 10: return launch_tiles<TD, 10>(packed, x_f16, y, rows, k, stream);
        case 11: return launch_tiles<TD, 11>(packed, x_f16, y, rows, k, stream);
        case 12: return launch_tiles<TD, 12>(packed, x_f16, y, rows, k, stream);
        case 13: return launch_tiles<TD, 13>(packed, x_f16, y, rows, k, stream);
        case 14: return launch_tiles<TD, 14>(packed, x_f16, y, rows, k, stream);
        case 15: return launch_tiles<TD, 15>(packed, x_f16, y, rows, k, stream);
        case 16: return launch_tiles<TD, 16>(packed, x_f16, y, rows, k, stream);
        default: return false;
    }
}

// Q2_K: 84-byte blocks, sixteen 16-weight sub-blocks each with a 4-bit scale and
// a 4-bit min. A lane iteration covers one 128-weight group: the 32 quant bytes
// are read once (two uint4, extracted through explicit words so nothing depends
// on how the compiler treats an array) and eight sub-block scales.
constexpr long long kQ2kChunkSub = 256;
constexpr long long kQ2kRows = 4;
constexpr long long kQ2kXPitch = 132;  // halves per staged 128-weight group

__global__ void gemv_q2k_kernel(const uint8_t * __restrict__ sc, const uint8_t * __restrict__ qs,
                                const uint8_t * __restrict__ d, const uint8_t * __restrict__ dmin,
                                const __half * __restrict__ x, float * __restrict__ y,
                                const long long rows, const long long n_sub,
                                const long long chunk_sub) {
    extern __shared__ __half xs[];  // activation chunk

    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blockIdx.x * (blockDim.x / 32) + warp) * kQ2kRows;
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;

    float acc[kQ2kRows] = {};
    // persistent warps (#63): rows of one chunk stage x once, then the warps
    // take row groups of kQ2kRows in turn (the launch sizes the grid to what fits)
    if (n_sub <= chunk_sub) {
        {
            const long long base = 0;
            const long long len = n_sub;
            // Each lane reads its own 128-weight group: a 132-half pitch puts the
            // lanes' rows of x on different LDS banks (a 128-half pitch put them
            // all on one, #75).
            for (long long i = threadIdx.x; i < len * 32; i += blockDim.x) {
                xs[(i / 128) * kQ2kXPitch + (i % 128)] = x[base * 32 + i];
            }
        }
        __syncthreads();
        const long long n_groups = (rows + kQ2kRows - 1) / kQ2kRows;
        const long long stride = (long long) gridDim.x * (blockDim.x / 32);
        for (long long grp = (long long) blockIdx.x * (blockDim.x / 32) + warp; grp < n_groups; grp += stride) {
            const long long row0 = grp * kQ2kRows;
            float acc[kQ2kRows] = {};
            {
                const long long base = 0;
                const long long len = n_sub;
                const long long g_first = base / 4;
                const long long g_last = (base + len) / 4;
                for (long long g = g_first + lane; g < g_last; g += 32) {
                    const long long blk = g >> 1;
                    const int half = (int) (g & 1);
                    const long long xoff = (g - base / 4) * kQ2kXPitch;
                    // sum (dl * c - ml) * x = dl * sum c * x - ml * sum x per group of 16:
                    // the 8 sums of x are shared by the rows; four 2-bit codes come out of
                    // one word as bytes ((w >> shift) & 0x03030303), become two half2
                    // (v_perm + packed add) and go through v_dot2 (#75).
                    const uint2 * xh = reinterpret_cast<const uint2 *>(xs + xoff);  // 4 halves each
                    constexpr uint32_t kOnes = 0x3C003C00u;  // half2 (1, 1)
                    float xsum[8];
        #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        float t = 0.0f;
        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const uint2 xv2 = xh[u * 4 + q];
                            t = dot2(xv2.x, kOnes, dot2(xv2.y, kOnes, t));
                        }
                        xsum[u] = t;
                    }
                    float part[kQ2kRows] = {};
        #pragma unroll
                    for (int r = 0; r < kQ2kRows; ++r) {
                        const long long row = row0 + r <= rlast ? row0 + r : rlast;
                        const uint8_t * qrow = qs + row * blocks * 64 + g * 32;
                        const uint64_t scw =
                            *reinterpret_cast<const uint64_t *>(sc + row * blocks * 16 + blk * 16 + half * 8);
                        const float dv =
                            __half2float(*reinterpret_cast<const __half *>(d + row * blocks * 2 + blk * 2));
                        const float mv = __half2float(
                            *reinterpret_cast<const __half *>(dmin + row * blocks * 2 + blk * 2));
                        const uint4 qa = *reinterpret_cast<const uint4 *>(qrow);
                        const uint4 qb = *reinterpret_cast<const uint4 *>(qrow + 16);
                        const uint32_t wa[4] = {qa.x, qa.y, qa.z, qa.w};
                        const uint32_t wb[4] = {qb.x, qb.y, qb.z, qb.w};
                        float pr = 0.0f;
        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            const int shift = (u >> 1) * 2;
                            const uint32_t scb = (uint32_t) (scw >> (8 * u)) & 0xFFu;
                            float ca = 0.0f;
                            float cb = 0.0f;
        #pragma unroll
                            for (int q = 0; q < 4; q += 2) {
                                const uint32_t c0 = (((u & 1) ? wb : wa)[q] >> shift) & 0x03030303u;
                                const uint32_t c1 = (((u & 1) ? wb : wa)[q + 1] >> shift) & 0x03030303u;
                                const uint2 x0 = xh[u * 4 + q];
                                const uint2 x1 = xh[u * 4 + q + 1];
                                ca = dot2(grid_pair_to_half2<0x04010400u>(c0), x0.x, ca);
                                cb = dot2(grid_pair_to_half2<0x04010400u>(c1), x1.x, cb);
                                ca = dot2(grid_pair_to_half2<0x04030402u>(c0), x0.y, ca);
                                cb = dot2(grid_pair_to_half2<0x04030402u>(c1), x1.y, cb);
                            }
                            pr = fmaf(dv * (float) (scb & 0xFu), ca + cb, pr);
                            pr = fmaf(-mv * (float) (scb >> 4), xsum[u], pr);
                        }
                        part[r] = pr;
                    }
        #pragma unroll
                    for (int r = 0; r < kQ2kRows; ++r) {
                        acc[r] += part[r];
                    }
                }
            }
    #pragma unroll
        for (int r = 0; r < kQ2kRows; ++r) {
            float v = acc[r];
    #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down(v, off);
            }
            if (lane == 0 && row0 + r < rows) {
                y[row0 + r] = v;
            }
        }
        }
        return;
    }
    for (long long base = 0; base < n_sub; base += chunk_sub) {
        const long long len = n_sub - base < chunk_sub ? n_sub - base : chunk_sub;
        // Each lane reads its own 128-weight group: a 132-half pitch puts the
        // lanes' rows of x on different LDS banks (a 128-half pitch put them
        // all on one, #75).
        for (long long i = threadIdx.x; i < len * 32; i += blockDim.x) {
            xs[(i / 128) * kQ2kXPitch + (i % 128)] = x[base * 32 + i];
        }
        __syncthreads();
        if (row0 >= rows) {
            __syncthreads();  // keep the barrier count identical across warps
            continue;
        }
        const long long g_first = base / 4;
        const long long g_last = (base + len) / 4;
        for (long long g = g_first + lane; g < g_last; g += 32) {
            const long long blk = g >> 1;
            const int half = (int) (g & 1);
            const long long xoff = (g - base / 4) * kQ2kXPitch;
            // sum (dl * c - ml) * x = dl * sum c * x - ml * sum x per group of 16:
            // the 8 sums of x are shared by the rows; four 2-bit codes come out of
            // one word as bytes ((w >> shift) & 0x03030303), become two half2
            // (v_perm + packed add) and go through v_dot2 (#75).
            const uint2 * xh = reinterpret_cast<const uint2 *>(xs + xoff);  // 4 halves each
            constexpr uint32_t kOnes = 0x3C003C00u;  // half2 (1, 1)
            float xsum[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                float t = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint2 xv2 = xh[u * 4 + q];
                    t = dot2(xv2.x, kOnes, dot2(xv2.y, kOnes, t));
                }
                xsum[u] = t;
            }
            float part[kQ2kRows] = {};
#pragma unroll
            for (int r = 0; r < kQ2kRows; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;
                const uint8_t * qrow = qs + row * blocks * 64 + g * 32;
                const uint64_t scw =
                    *reinterpret_cast<const uint64_t *>(sc + row * blocks * 16 + blk * 16 + half * 8);
                const float dv =
                    __half2float(*reinterpret_cast<const __half *>(d + row * blocks * 2 + blk * 2));
                const float mv = __half2float(
                    *reinterpret_cast<const __half *>(dmin + row * blocks * 2 + blk * 2));
                const uint4 qa = *reinterpret_cast<const uint4 *>(qrow);
                const uint4 qb = *reinterpret_cast<const uint4 *>(qrow + 16);
                const uint32_t wa[4] = {qa.x, qa.y, qa.z, qa.w};
                const uint32_t wb[4] = {qb.x, qb.y, qb.z, qb.w};
                float pr = 0.0f;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int shift = (u >> 1) * 2;
                    const uint32_t scb = (uint32_t) (scw >> (8 * u)) & 0xFFu;
                    float ca = 0.0f;
                    float cb = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; q += 2) {
                        const uint32_t c0 = (((u & 1) ? wb : wa)[q] >> shift) & 0x03030303u;
                        const uint32_t c1 = (((u & 1) ? wb : wa)[q + 1] >> shift) & 0x03030303u;
                        const uint2 x0 = xh[u * 4 + q];
                        const uint2 x1 = xh[u * 4 + q + 1];
                        ca = dot2(grid_pair_to_half2<0x04010400u>(c0), x0.x, ca);
                        cb = dot2(grid_pair_to_half2<0x04010400u>(c1), x1.x, cb);
                        ca = dot2(grid_pair_to_half2<0x04030402u>(c0), x0.y, ca);
                        cb = dot2(grid_pair_to_half2<0x04030402u>(c1), x1.y, cb);
                    }
                    pr = fmaf(dv * (float) (scb & 0xFu), ca + cb, pr);
                    pr = fmaf(-mv * (float) (scb >> 4), xsum[u], pr);
                }
                part[r] = pr;
            }
#pragma unroll
            for (int r = 0; r < kQ2kRows; ++r) {
                acc[r] += part[r];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < kQ2kRows; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down(v, off);
        }
        if (lane == 0 && row0 + r < rows) {
            y[row0 + r] = v;
        }
    }
}


// Q6_K: 210-byte blocks. A lane iteration covers one 128-weight group: 64 bytes
// of low nibbles, 32 bytes with the upper 2 bits and eight signed scales. The
// four quarters of a group are contiguous weight runs (l, l+32, l+64, l+96): one
// ql word and one qh word give four 6-bit codes of a quarter as bytes, which
// become two half2 of (code - 32) (v_perm to 1024 + code, packed add of -1056,
// exact) and go through v_dot2; one accumulator per 16-weight sub-block takes
// its scale at the end (#95).
constexpr long long kQ6kChunkSub = 256;
constexpr long long kQ6kRows = 2;
constexpr long long kQ6kXPitch = 132;  // halves per staged 128-weight group (as Q2_K)

template <uint32_t Sel>
__device__ inline uint32_t q6_pair_to_half2(const uint32_t g) {
    const uint32_t biased = __builtin_amdgcn_perm(0x64646464u, g, Sel);
    const half2_v v =
        __builtin_bit_cast(half2_v, biased) - half2_v{(_Float16) 1056, (_Float16) 1056};
    return __builtin_bit_cast(uint32_t, v);
}

__global__ void gemv_q6k_kernel(const uint8_t * __restrict__ ql, const uint8_t * __restrict__ qh,
                                const uint8_t * __restrict__ sc, const uint8_t * __restrict__ d,
                                const __half * __restrict__ x, float * __restrict__ y,
                                const long long rows, const long long n_sub,
                                const long long chunk_sub) {
    extern __shared__ __half xs[];  // activation chunk

    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blockIdx.x * (blockDim.x / 32) + warp) * kQ6kRows;
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;

    float acc[kQ6kRows] = {};
    // persistent warps (#63): rows of one chunk stage x once, then the warps
    // take row groups of kQ6kRows in turn (the launch sizes the grid to what fits)
    if (n_sub <= chunk_sub) {
        {
            const long long base = 0;
            const long long len = n_sub;
            // Each lane reads its own 128-weight group: the 132-half pitch spreads
            // the lanes over the LDS banks (a 128-half pitch puts them on one, #75).
            for (long long i = threadIdx.x; i < len * 32; i += blockDim.x) {
                xs[(i / 128) * kQ6kXPitch + (i % 128)] = x[base * 32 + i];
            }
        }
        __syncthreads();
        const long long n_groups = (rows + kQ6kRows - 1) / kQ6kRows;
        const long long stride = (long long) gridDim.x * (blockDim.x / 32);
        for (long long grp = (long long) blockIdx.x * (blockDim.x / 32) + warp; grp < n_groups; grp += stride) {
            const long long row0 = grp * kQ6kRows;
            float acc[kQ6kRows] = {};
            {
                const long long base = 0;
                const long long len = n_sub;
                const long long g_first = base / 4;
                const long long g_last = (base + len) / 4;
                for (long long g = g_first + lane; g < g_last; g += 32) {
                    const long long blk = g >> 1;
                    const int half = (int) (g & 1);
                    const uint2 * xh =
                        reinterpret_cast<const uint2 *>(xs + (g - base / 4) * kQ6kXPitch);  // 4 halves
                    float part[kQ6kRows] = {};
        #pragma unroll
                    for (int r = 0; r < kQ6kRows; ++r) {
                        const long long row = row0 + r <= rlast ? row0 + r : rlast;
                        const uint4 * pql =
                            reinterpret_cast<const uint4 *>(ql + row * blocks * 128 + blk * 128 + half * 64);
                        const uint4 * pqh =
                            reinterpret_cast<const uint4 *>(qh + row * blocks * 64 + blk * 64 + half * 32);
                        const uint2 scw =
                            *reinterpret_cast<const uint2 *>(sc + row * blocks * 16 + blk * 16 + half * 8);
                        const float dv = __half2float(
                            *reinterpret_cast<const __half *>(d + row * blocks * 2 + blk * 2));
                        const uint4 l0 = pql[0], l1 = pql[1], l2 = pql[2], l3 = pql[3];
                        const uint4 h0 = pqh[0], h1 = pqh[1];
                        const uint32_t qlw[16] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w,
                                                  l2.x, l2.y, l2.z, l2.w, l3.x, l3.y, l3.z, l3.w};
                        const uint32_t qhw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
                        float sub[8] = {};
        #pragma unroll
                        for (int wi = 0; wi < 8; ++wi) {
                            const int is = wi >> 2;  // 16-weight sub-block within the quarter
                            const uint32_t lo = qlw[wi];
                            const uint32_t hi = qlw[wi + 8];
                            const uint32_t hb = qhw[wi];
                            // codes of weights 4wi..4wi+3 of each quarter, one per byte
                            const uint32_t c[4] = {
                                (lo & 0x0F0F0F0Fu) | ((hb & 0x03030303u) << 4),
                                (hi & 0x0F0F0F0Fu) | ((hb & 0x0C0C0C0Cu) << 2),
                                ((lo >> 4) & 0x0F0F0F0Fu) | (hb & 0x30303030u),
                                ((hi >> 4) & 0x0F0F0F0Fu) | ((hb >> 2) & 0x30303030u)};
        #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint2 xv = xh[j * 8 + wi];
                                float t = dot2(q6_pair_to_half2<0x04010400u>(c[j]), xv.x, sub[2 * j + is]);
                                sub[2 * j + is] = dot2(q6_pair_to_half2<0x04030402u>(c[j]), xv.y, t);
                            }
                        }
                        const uint32_t sw[2] = {scw.x, scw.y};
                        float pr = 0.0f;
        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float s8 = (float) (int8_t) (sw[i >> 2] >> (8 * (i & 3)));
                            pr = fmaf(s8, sub[i], pr);
                        }
                        part[r] = dv * pr;
                    }
        #pragma unroll
                    for (int r = 0; r < kQ6kRows; ++r) {
                        acc[r] += part[r];
                    }
                }
            }
    #pragma unroll
        for (int r = 0; r < kQ6kRows; ++r) {
            float v = acc[r];
    #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down(v, off);
            }
            if (lane == 0 && row0 + r < rows) {
                y[row0 + r] = v;
            }
        }
        }
        return;
    }
    for (long long base = 0; base < n_sub; base += chunk_sub) {
        const long long len = n_sub - base < chunk_sub ? n_sub - base : chunk_sub;
        // Each lane reads its own 128-weight group: the 132-half pitch spreads
        // the lanes over the LDS banks (a 128-half pitch puts them on one, #75).
        for (long long i = threadIdx.x; i < len * 32; i += blockDim.x) {
            xs[(i / 128) * kQ6kXPitch + (i % 128)] = x[base * 32 + i];
        }
        __syncthreads();
        if (row0 >= rows) {
            __syncthreads();  // keep the barrier count identical across warps
            continue;
        }
        const long long g_first = base / 4;
        const long long g_last = (base + len) / 4;
        for (long long g = g_first + lane; g < g_last; g += 32) {
            const long long blk = g >> 1;
            const int half = (int) (g & 1);
            const uint2 * xh =
                reinterpret_cast<const uint2 *>(xs + (g - base / 4) * kQ6kXPitch);  // 4 halves
            float part[kQ6kRows] = {};
#pragma unroll
            for (int r = 0; r < kQ6kRows; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;
                const uint4 * pql =
                    reinterpret_cast<const uint4 *>(ql + row * blocks * 128 + blk * 128 + half * 64);
                const uint4 * pqh =
                    reinterpret_cast<const uint4 *>(qh + row * blocks * 64 + blk * 64 + half * 32);
                const uint2 scw =
                    *reinterpret_cast<const uint2 *>(sc + row * blocks * 16 + blk * 16 + half * 8);
                const float dv = __half2float(
                    *reinterpret_cast<const __half *>(d + row * blocks * 2 + blk * 2));
                const uint4 l0 = pql[0], l1 = pql[1], l2 = pql[2], l3 = pql[3];
                const uint4 h0 = pqh[0], h1 = pqh[1];
                const uint32_t qlw[16] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w,
                                          l2.x, l2.y, l2.z, l2.w, l3.x, l3.y, l3.z, l3.w};
                const uint32_t qhw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
                float sub[8] = {};
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    const int is = wi >> 2;  // 16-weight sub-block within the quarter
                    const uint32_t lo = qlw[wi];
                    const uint32_t hi = qlw[wi + 8];
                    const uint32_t hb = qhw[wi];
                    // codes of weights 4wi..4wi+3 of each quarter, one per byte
                    const uint32_t c[4] = {
                        (lo & 0x0F0F0F0Fu) | ((hb & 0x03030303u) << 4),
                        (hi & 0x0F0F0F0Fu) | ((hb & 0x0C0C0C0Cu) << 2),
                        ((lo >> 4) & 0x0F0F0F0Fu) | (hb & 0x30303030u),
                        ((hi >> 4) & 0x0F0F0F0Fu) | ((hb >> 2) & 0x30303030u)};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint2 xv = xh[j * 8 + wi];
                        float t = dot2(q6_pair_to_half2<0x04010400u>(c[j]), xv.x, sub[2 * j + is]);
                        sub[2 * j + is] = dot2(q6_pair_to_half2<0x04030402u>(c[j]), xv.y, t);
                    }
                }
                const uint32_t sw[2] = {scw.x, scw.y};
                float pr = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float s8 = (float) (int8_t) (sw[i >> 2] >> (8 * (i & 3)));
                    pr = fmaf(s8, sub[i], pr);
                }
                part[r] = dv * pr;
            }
#pragma unroll
            for (int r = 0; r < kQ6kRows; ++r) {
                acc[r] += part[r];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < kQ6kRows; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down(v, off);
        }
        if (lane == 0 && row0 + r < rows) {
            y[row0 + r] = v;
        }
    }
}

// Q6_K for NT = 2..4 tokens (#174): the single-token kernel's operations per
// token (bit-identical results), the weights decoded once for all NT tokens and
// the activations read from global memory (L1 / L2), as the other NT kernels.
// Before it, a multi-token Q6_K matmul ran one launch per token.
template <int NT, int R>
__device__ __forceinline__ void q6k_ntg_body(const uint8_t * __restrict__ ql, const uint8_t * __restrict__ qh,
                                    const uint8_t * __restrict__ sc, const uint8_t * __restrict__ d,
                                    const __half * __restrict__ x, float * __restrict__ y,
                                    const long long rows, const long long n_sub, const long long blk,
        uint8_t * __restrict__ /* lds: none */) {
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blk * (blockDim.x / 32) + warp) * R;
    if (row0 >= rows) {
        return;
    }
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;
    const long long k = n_sub * 32;

    float acc[R][NT] = {};
    for (long long g = lane; g < n_sub / 4; g += 32) {
        const long long blk = g >> 1;
        const int half = (int) (g & 1);
        float part[R][NT];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const long long row = row0 + r <= rlast ? row0 + r : rlast;
            const uint4 * pql =
                reinterpret_cast<const uint4 *>(ql + row * blocks * 128 + blk * 128 + half * 64);
            const uint4 * pqh =
                reinterpret_cast<const uint4 *>(qh + row * blocks * 64 + blk * 64 + half * 32);
            const uint2 scw = *reinterpret_cast<const uint2 *>(sc + row * blocks * 16 + blk * 16 + half * 8);
            const float dv = __half2float(*reinterpret_cast<const __half *>(d + row * blocks * 2 + blk * 2));
            const uint4 l0 = pql[0], l1 = pql[1], l2 = pql[2], l3 = pql[3];
            const uint4 h0 = pqh[0], h1 = pqh[1];
            const uint32_t qlw[16] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w,
                                      l2.x, l2.y, l2.z, l2.w, l3.x, l3.y, l3.z, l3.w};
            const uint32_t qhw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
            float sub[NT][8] = {};
#pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                const int is = wi >> 2;
                const uint32_t lo = qlw[wi];
                const uint32_t hi = qlw[wi + 8];
                const uint32_t hb = qhw[wi];
                const uint32_t c[4] = {
                    (lo & 0x0F0F0F0Fu) | ((hb & 0x03030303u) << 4),
                    (hi & 0x0F0F0F0Fu) | ((hb & 0x0C0C0C0Cu) << 2),
                    ((lo >> 4) & 0x0F0F0F0Fu) | (hb & 0x30303030u),
                    ((hi >> 4) & 0x0F0F0F0Fu) | ((hb >> 2) & 0x30303030u)};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t w0 = q6_pair_to_half2<0x04010400u>(c[j]);
                    const uint32_t w1 = q6_pair_to_half2<0x04030402u>(c[j]);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const uint2 xv = reinterpret_cast<const uint2 *>(x + t * k + g * 128)[j * 8 + wi];
                        const float u = dot2(w0, xv.x, sub[t][2 * j + is]);
                        sub[t][2 * j + is] = dot2(w1, xv.y, u);
                    }
                }
            }
            const uint32_t sw[2] = {scw.x, scw.y};
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float pr = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float s8 = (float) (int8_t) (sw[i >> 2] >> (8 * (i & 3)));
                    pr = fmaf(s8, sub[t][i], pr);
                }
                part[r][t] = dv * pr;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                acc[r][t] += part[r][t];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down(v, off);
            }
            if (lane == 0 && row0 + r < rows) {
                y[t * rows + row0 + r] = v;
            }
        }
    }
}

template <int NT, int R>
__global__ void gemv_q6k_ntg_kernel(const uint8_t * __restrict__ ql, const uint8_t * __restrict__ qh,
                                    const uint8_t * __restrict__ sc, const uint8_t * __restrict__ d,
                                    const __half * __restrict__ x, float * __restrict__ y,
                                    const long long rows, const long long n_sub) {
    q6k_ntg_body<NT, R>(ql, qh, sc, d, x, y, rows, n_sub, (long long) blockIdx.x, nullptr);
}


// IQ2_XS: 74-byte blocks. Per 32-weight sub-block: four uint16 entries (9-bit
// grid index into a 512-entry grid + 7-bit sign index) and one byte with two
// 4-bit scales, the low nibble for the first two entries. Grid (4 KiB) and sign
// table in LDS; one lane iteration covers one sub-block for kIq2Rows rows.
constexpr long long kIq2ChunkSub = 256;
constexpr long long kIq2Rows = 4;

__global__ void gemv_iq2xs_kernel(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ sc,
                                  const uint8_t * __restrict__ d, const __half * __restrict__ x,
                                  float * __restrict__ y, const long long rows,
                                  const long long n_sub, const long long chunk_sub) {
    extern __shared__ uint8_t smem[];
    __half * xs = reinterpret_cast<__half *>(smem);
    uint64_t * grid = reinterpret_cast<uint64_t *>(smem + chunk_sub * kXPitch * 2);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        grid[i] = omph::quant::kIq2xsGrid[i];
    }

    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blockIdx.x * (blockDim.x / 32) + warp) * kIq2Rows;
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;

    float acc[kIq2Rows] = {};
    for (long long base = 0; base < n_sub; base += chunk_sub) {
        const long long len = n_sub - base < chunk_sub ? n_sub - base : chunk_sub;
        for (long long i = threadIdx.x; i < len * 32; i += blockDim.x) {
            xs[(i / 32) * kXPitch + (i % 32)] = x[base * 32 + i];
        }
        __syncthreads();
        if (row0 >= rows) {
            __syncthreads();  // keep the barrier count identical across warps
            continue;
        }
        for (long long s = base + lane; s < base + len; s += 32) {
            const __half * xv = xs + (s - base) * kXPitch;
            const long long blk = s / 8;
            const int ib = (int) (s % 8);
            uint32_t ent[kIq2Rows][2];
            float dbl[kIq2Rows][2];
#pragma unroll
            for (int r = 0; r < kIq2Rows; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;
                const uint16_t * e =
                    reinterpret_cast<const uint16_t *>(qs + row * blocks * 64 + s * 8);
                ent[r][0] = (uint32_t) e[0] | ((uint32_t) e[1] << 16);
                ent[r][1] = (uint32_t) e[2] | ((uint32_t) e[3] << 16);
                const uint8_t scb = sc[row * blocks * 8 + blk * 8 + ib];
                const float dv =
                    __half2float(*reinterpret_cast<const __half *>(d + row * blocks * 2 + blk * 2));
                dbl[r][0] = dv * (0.5f + (float) (scb & 0xF)) * 0.25f;
                dbl[r][1] = dv * (0.5f + (float) (scb >> 4)) * 0.25f;
            }
            // Same scheme as IQ2_S / IQ3_XXS (#75): codebook bytes -> half2,
            // the pair-ordered sign word from the permuted entry (repack.cc:
            // evens reversed in bits 9-12, odds in 13-15; weight 7's sign is
            // the parity), two independent dot2 chains.
            float sub[kIq2Rows][2] = {};
            const uint4 * xq4 = reinterpret_cast<const uint4 *>(xv);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint4 xq = xq4[l];
#pragma unroll
                for (int r = 0; r < kIq2Rows; ++r) {
                    const uint32_t e = (ent[r][l >> 1] >> (16 * (l & 1))) & 0xFFFFu;
                    const uint64_t g = grid[e & 511u];
                    const uint32_t g1 = (uint32_t) g;
                    const uint32_t g2 = (uint32_t) (g >> 32);
                    const uint32_t f = e >> 9;
                    const uint32_t par = (uint32_t) __builtin_popcount(f) & 1u;
                    const uint32_t sgn = ((f & 0xFu) << 12) | ((f >> 4) << 29) | (par << 28);
                    constexpr uint32_t kSign2 = 0x80008000u;
                    float pa = dot2((sgn & kSign2) | grid_pair_to_half2<0x04010400u>(g1), xq.x, 0.0f);
                    float pb = dot2(((sgn << 2) & kSign2) | grid_pair_to_half2<0x04010400u>(g2), xq.z, 0.0f);
                    pa = dot2(((sgn << 1) & kSign2) | grid_pair_to_half2<0x04030402u>(g1), xq.y, pa);
                    pb = dot2(((sgn << 3) & kSign2) | grid_pair_to_half2<0x04030402u>(g2), xq.w, pb);
                    sub[r][l >> 1] += pa + pb;
                }
            }
#pragma unroll
            for (int r = 0; r < kIq2Rows; ++r) {
                acc[r] = fmaf(dbl[r][0], sub[r][0], acc[r]);
                acc[r] = fmaf(dbl[r][1], sub[r][1], acc[r]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < kIq2Rows; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down(v, off);
        }
        if (lane == 0 && row0 + r < rows) {
            y[row0 + r] = v;
        }
    }
}

// IQ2_XXS: 66-byte blocks. Per 32-weight sub-block: one word with four grid
// byte-indices into a 256-entry grid, and one word carrying four 7-bit sign
// indices plus the 4-bit scale in the top nibble.
__global__ void gemv_iq2xxs_kernel(const uint8_t * __restrict__ qs,
                                   const uint8_t * __restrict__ d, const __half * __restrict__ x,
                                   float * __restrict__ y, const long long rows,
                                   const long long n_sub, const long long chunk_sub) {
    extern __shared__ uint8_t smem[];
    __half * xs = reinterpret_cast<__half *>(smem);
    uint64_t * grid = reinterpret_cast<uint64_t *>(smem + chunk_sub * 64);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        grid[i] = omph::quant::kIq2xxsGrid[i];
    }

    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blockIdx.x * (blockDim.x / 32) + warp) * kIq2Rows;
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;

    float acc[kIq2Rows] = {};
    for (long long base = 0; base < n_sub; base += chunk_sub) {
        const long long len = n_sub - base < chunk_sub ? n_sub - base : chunk_sub;
        for (long long i = threadIdx.x; i < len * 32; i += blockDim.x) {
            xs[i] = x[base * 32 + i];
        }
        __syncthreads();
        if (row0 >= rows) {
            __syncthreads();
            continue;
        }
        for (long long s = base + lane; s < base + len; s += 32) {
            const __half * xv = xs + (s - base) * 32;
            const long long blk = s / 8;
            uint32_t aux0[kIq2Rows];
            uint32_t aux1[kIq2Rows];
            float db[kIq2Rows];
#pragma unroll
            for (int r = 0; r < kIq2Rows; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;
                const uint32_t * w =
                    reinterpret_cast<const uint32_t *>(qs + row * blocks * 64 + s * 8);
                aux0[r] = w[0];
                aux1[r] = w[1];
                const float dv =
                    __half2float(*reinterpret_cast<const __half *>(d + row * blocks * 2 + blk * 2));
                db[r] = dv * (0.5f + (float) (aux1[r] >> 28)) * 0.25f;
            }
            // Same scheme as IQ3_XXS (#75): codebook bytes -> half2, the
            // pair-ordered sign word from the permuted aux, two dot2 chains.
            float part[kIq2Rows] = {};
            const uint4 * xq4 = reinterpret_cast<const uint4 *>(xv);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint4 xq = xq4[l];
#pragma unroll
                for (int r = 0; r < kIq2Rows; ++r) {
                    const uint64_t g = grid[(aux0[r] >> (8 * l)) & 0xFFu];
                    const uint32_t g1 = (uint32_t) g;
                    const uint32_t g2 = (uint32_t) (g >> 32);
                    const uint32_t sgn = iq3xxs_group_signs(aux1[r], l);
                    constexpr uint32_t kSign2 = 0x80008000u;
                    float pa = dot2((sgn & kSign2) | grid_pair_to_half2<0x04010400u>(g1), xq.x, 0.0f);
                    float pb = dot2(((sgn << 2) & kSign2) | grid_pair_to_half2<0x04010400u>(g2), xq.z, 0.0f);
                    pa = dot2(((sgn << 1) & kSign2) | grid_pair_to_half2<0x04030402u>(g1), xq.y, pa);
                    pb = dot2(((sgn << 3) & kSign2) | grid_pair_to_half2<0x04030402u>(g2), xq.w, pb);
                    part[r] += pa + pb;
                }
            }
#pragma unroll
            for (int r = 0; r < kIq2Rows; ++r) {
                acc[r] = fmaf(db[r], part[r], acc[r]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < kIq2Rows; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down(v, off);
        }
        if (lane == 0 && row0 + r < rows) {
            y[row0 + r] = v;
        }
    }
}


// IQ2_S: 82-byte blocks. Per 32-weight sub-block: four low index bytes, four
// sign-mask bytes, one byte carrying the 2-bit index extension per entry and one
// byte with two 4-bit scales. Grid is 1024 x 8 B -> 8 KiB of LDS.
constexpr long long kIq2sChunkSub = 256;
constexpr long long kIq2sRows = 4;

__global__ void gemv_iq2s_kernel(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ sg,
                                 const uint8_t * __restrict__ qh, const uint8_t * __restrict__ sc,
                                 const uint8_t * __restrict__ d, const __half * __restrict__ x,
                                 float * __restrict__ y, const long long rows,
                                 const long long n_sub, const long long chunk_sub) {
    extern __shared__ uint8_t smem[];
    __half * xs = reinterpret_cast<__half *>(smem);
    uint64_t * grid = reinterpret_cast<uint64_t *>(smem + chunk_sub * kXPitch * 2);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        grid[i] = omph::quant::kIq2sGrid[i];
    }

    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blockIdx.x * (blockDim.x / 32) + warp) * kIq2sRows;
    const long long blocks = n_sub / 8;
    const long long rlast = rows - 1;

    float acc[kIq2sRows] = {};
    for (long long base = 0; base < n_sub; base += chunk_sub) {
        const long long len = n_sub - base < chunk_sub ? n_sub - base : chunk_sub;
        for (long long i = threadIdx.x; i < len * 32; i += blockDim.x) {
            xs[(i / 32) * kXPitch + (i % 32)] = x[base * 32 + i];
        }
        __syncthreads();
        if (row0 >= rows) {
            __syncthreads();  // keep the barrier count identical across warps
            continue;
        }
        for (long long s = base + lane; s < base + len; s += 32) {
            const __half * xv = xs + (s - base) * kXPitch;
            const long long blk = s / 8;
            const int ib = (int) (s % 8);
            uint32_t qsw[kIq2sRows];
            uint32_t sgw[kIq2sRows];
            uint32_t qhb[kIq2sRows];
            float dbl[kIq2sRows][2];
#pragma unroll
            for (int r = 0; r < kIq2sRows; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;
                qsw[r] = *reinterpret_cast<const uint32_t *>(qs + row * blocks * 32 + s * 4);
                sgw[r] = *reinterpret_cast<const uint32_t *>(sg + row * blocks * 32 + s * 4);
                qhb[r] = qh[row * blocks * 8 + s];
                const uint8_t scb = sc[row * blocks * 8 + blk * 8 + ib];
                const float dv =
                    __half2float(*reinterpret_cast<const __half *>(d + row * blocks * 2 + blk * 2));
                dbl[r][0] = dv * (0.5f + (float) (scb & 0xF)) * 0.25f;
                dbl[r][1] = dv * (0.5f + (float) (scb >> 4)) * 0.25f;
            }
            // Same scheme as IQ3_S: codebook byte pairs -> half2, pair-ordered
            // signs OR-ed in, v_dot2; one u64 codebook entry per 8 weights.
            float sub[kIq2sRows][2] = {};
            const uint4 * xq4 = reinterpret_cast<const uint4 *>(xv);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint4 xq = xq4[l];
#pragma unroll
                for (int r = 0; r < kIq2sRows; ++r) {
                    const uint32_t lo = (qsw[r] >> (8 * l)) & 0xFFu;
                    const uint32_t hi = ((qhb[r] >> (2 * l)) & 3u) << 8;
                    const uint64_t g = grid[lo | hi];
                    const uint32_t g1 = (uint32_t) g;
                    const uint32_t g2 = (uint32_t) (g >> 32);
                    constexpr uint32_t kSign2 = 0x80008000u;
                    // two independent dot2 chains, so they do not stall on each other
                    float pa = dot2(((sgw[r] << (4 * l)) & kSign2) | grid_pair_to_half2<0x04010400u>(g1), xq.x, 0.0f);
                    float pb = dot2(((sgw[r] << (4 * l + 2)) & kSign2) | grid_pair_to_half2<0x04010400u>(g2), xq.z, 0.0f);
                    pa = dot2(((sgw[r] << (4 * l + 1)) & kSign2) | grid_pair_to_half2<0x04030402u>(g1), xq.y, pa);
                    pb = dot2(((sgw[r] << (4 * l + 3)) & kSign2) | grid_pair_to_half2<0x04030402u>(g2), xq.w, pb);
                    sub[r][l >> 1] += pa + pb;
                }
            }
#pragma unroll
            for (int r = 0; r < kIq2sRows; ++r) {
                acc[r] = fmaf(dbl[r][0], sub[r][0], acc[r]);
                acc[r] = fmaf(dbl[r][1], sub[r][1], acc[r]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < kIq2sRows; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down(v, off);
        }
        if (lane == 0 && row0 + r < rows) {
            y[row0 + r] = v;
        }
    }
}

// BF16 weights, single token: bf16 is the top half of an f32, so the conversion
// is a shift and the kernel is a plain bandwidth-bound dot product. This exists
// because the f16 path has to convert these small matrices and then runs a tiny
// M = 1 GEMM, which costs ~40 us per call regardless of the size.
__device__ inline float bf16_to_f32(const uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

constexpr long long kBf16Threads = 256;  // eight warps per row

// One workgroup per output row, the k dimension split across the warps with an
// LDS reduction: with 48 rows there is no other way to fill the GPU, and the row
// at 10 KB is far too small for a warp-per-row scheme.
__global__ void gemv_bf16_kernel(const uint16_t * __restrict__ w, const __half * __restrict__ x,
                                 float * __restrict__ y, const long long rows, const long long k) {
    __shared__ float red[kBf16Threads / 32];
    const long long row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const int nwarp = (int) (blockDim.x / 32);
    const uint16_t * wrow = w + row * k;

    const long long per_warp = (k + nwarp - 1) / nwarp;
    const long long begin = (long long) warp * per_warp;
    const long long end = begin + per_warp < k ? begin + per_warp : k;

    float acc = 0.0f;
    for (long long i = begin + lane * 8; i < end; i += 32 * 8) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (i + j < end) {
                acc = fmaf(bf16_to_f32(wrow[i + j]), __half2float(x[i + j]), acc);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down(acc, off);
    }
    if (lane == 0) {
        red[warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < nwarp; ++i) {
            total += red[i];
        }
        y[row] = total;
    }
}

// IQ1_M straight from the GGUF blocks (56 bytes per 256 weights: qs[32],
// qh[16], four u16 scale words whose top nibbles hold the f16 block scale).
// One lane per 32-weight sub-block, four rows per warp; the 2048-entry int8
// codebook (16 KiB) in LDS. Per group of 8 weights the value is
// dl * (g_j + delta), so the dot is dl * (sum g_j x_j + delta * sum x_j).
constexpr long long kIq1mChunkSub = 160;  // 5120 weights staged per LDS refill
constexpr long long kIq1mRows = 4;

__global__ void gemv_iq1_m_kernel(const uint8_t * __restrict__ blocks_in,
                                  const __half * __restrict__ x, float * __restrict__ y,
                                  const long long rows, const long long n_sub,
                                  const long long chunk_sub) {
    extern __shared__ uint8_t smem[];
    uint64_t * grid = reinterpret_cast<uint64_t *>(smem);                 // 2048 x 8 int8
    __half * xs = reinterpret_cast<__half *>(smem + 2048 * sizeof(uint64_t));
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        grid[i] = omph::quant::kIq1sGrid[i];
    }
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blockIdx.x * (blockDim.x / 32) + warp) * kIq1mRows;
    const long long nblk = n_sub / 8;
    const long long rlast = rows - 1;

    float acc[kIq1mRows] = {};
    for (long long base = 0; base < n_sub; base += chunk_sub) {
        const long long len = n_sub - base < chunk_sub ? n_sub - base : chunk_sub;
        for (long long i = threadIdx.x; i < len * 32; i += blockDim.x) {
            xs[i] = x[base * 32 + i];
        }
        __syncthreads();
        if (row0 < rows) {
            for (long long s = base + lane; s < base + len; s += 32) {
                const long long blk = s / 8;
                const int ib = (int) (s % 8);
                const __half * xv = xs + (s - base) * 32;
                float xsum[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    float t = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        t += __half2float(xv[8 * l + j]);
                    }
                    xsum[l] = t;
                }
#pragma unroll
                for (int r = 0; r < kIq1mRows; ++r) {
                    const long long row = row0 + r <= rlast ? row0 + r : rlast;
                    const uint8_t * b = blocks_in + (row * nblk + blk) * 56;
                    const uint32_t qs4 = *reinterpret_cast<const uint32_t *>(b + 4 * ib);
                    const uint32_t qh2 = *reinterpret_cast<const uint16_t *>(b + 32 + 2 * ib);
                    const uint64_t sc = *reinterpret_cast<const uint64_t *>(b + 48);
                    const uint16_t s0 = (uint16_t) sc;
                    const uint16_t s1 = (uint16_t) (sc >> 16);
                    const uint16_t s2 = (uint16_t) (sc >> 32);
                    const uint16_t s3 = (uint16_t) (sc >> 48);
                    const uint16_t dbits = (uint16_t) ((s0 >> 12) | ((s1 >> 8) & 0x00F0) |
                                                       ((s2 >> 4) & 0x0F00) | (s3 & 0xF000));
                    const float d = __half2float(__builtin_bit_cast(__half, dbits));
                    const uint16_t scw = (uint16_t) (sc >> (16 * (ib >> 1)));
                    const int sh = 6 * (ib & 1);
                    const float dl1 = d * (2.0f * (float) ((scw >> sh) & 7) + 1.0f);
                    const float dl2 = d * (2.0f * (float) ((scw >> (sh + 3)) & 7) + 1.0f);
                    float p12 = 0.0f;  // groups 0, 1 (scale dl1)
                    float p34 = 0.0f;  // groups 2, 3 (scale dl2)
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t qh = (qh2 >> (8 * (l >> 1))) & 0xFFu;
                        const uint32_t idx =
                            ((qs4 >> (8 * l)) & 0xFFu) | ((qh << ((l & 1) ? 4 : 8)) & 0x700u);
                        const float delta = (qh & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
                        const uint64_t g = grid[idx];
                        float t = delta * xsum[l];
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            t = fmaf((float) (int8_t) (g >> (8 * j)), __half2float(xv[8 * l + j]), t);
                        }
                        if (l < 2) {
                            p12 += t;
                        } else {
                            p34 += t;
                        }
                    }
                    acc[r] = fmaf(dl1, p12, fmaf(dl2, p34, acc[r]));
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < kIq1mRows; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down(v, off);
        }
        if (lane == 0 && row0 + r < rows) {
            y[row0 + r] = v;
        }
    }
}

// IQ1_M for NT = 2..4 tokens (#226): the one-token kernel's lanes, sub-blocks
// and float operations per row (x read from global memory instead of LDS),
// so every token's result is the one-token call's bit for bit.
template <int NT, int R>
__device__ __forceinline__ void iq1m_ntg_body(const uint8_t * __restrict__ blocks_in, const __half * __restrict__ x,
                                              float * __restrict__ y, const long long rows, const long long n_sub,
                                              const long long blk, uint8_t * __restrict__ lds) {
    uint64_t * grid = reinterpret_cast<uint64_t *>(lds);  // 2048 x 8 int8
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        grid[i] = omph::quant::kIq1sGrid[i];
    }
    __syncthreads();
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const long long row0 = ((long long) blk * (blockDim.x / 32) + warp) * R;
    const long long nblk = n_sub / 8;
    const long long rlast = rows - 1;
    const long long k = n_sub * 32;

    float acc[R][NT] = {};
    if (row0 < rows) {
        for (long long s = lane; s < n_sub; s += 32) {
            const long long bk = s / 8;
            const int ib = (int) (s % 8);
            __half xv[NT][32];
            float xsum[NT][4];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint4 * src = reinterpret_cast<const uint4 *>(x + t * k + s * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    *reinterpret_cast<uint4 *>(&xv[t][8 * i]) = src[i];
                }
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    float u = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        u += __half2float(xv[t][8 * l + j]);
                    }
                    xsum[t][l] = u;
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const long long row = row0 + r <= rlast ? row0 + r : rlast;
                const uint8_t * b = blocks_in + (row * nblk + bk) * 56;
                const uint32_t qs4 = *reinterpret_cast<const uint32_t *>(b + 4 * ib);
                const uint32_t qh2 = *reinterpret_cast<const uint16_t *>(b + 32 + 2 * ib);
                const uint64_t sc = *reinterpret_cast<const uint64_t *>(b + 48);
                const uint16_t s0 = (uint16_t) sc;
                const uint16_t s1 = (uint16_t) (sc >> 16);
                const uint16_t s2 = (uint16_t) (sc >> 32);
                const uint16_t s3 = (uint16_t) (sc >> 48);
                const uint16_t dbits = (uint16_t) ((s0 >> 12) | ((s1 >> 8) & 0x00F0) | ((s2 >> 4) & 0x0F00) |
                                                   (s3 & 0xF000));
                const float d = __half2float(__builtin_bit_cast(__half, dbits));
                const uint16_t scw = (uint16_t) (sc >> (16 * (ib >> 1)));
                const int sh = 6 * (ib & 1);
                const float dl1 = d * (2.0f * (float) ((scw >> sh) & 7) + 1.0f);
                const float dl2 = d * (2.0f * (float) ((scw >> (sh + 3)) & 7) + 1.0f);
                float p12[NT] = {};
                float p34[NT] = {};
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t qh = (qh2 >> (8 * (l >> 1))) & 0xFFu;
                    const uint32_t idx = ((qs4 >> (8 * l)) & 0xFFu) | ((qh << ((l & 1) ? 4 : 8)) & 0x700u);
                    const float delta = (qh & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
                    const uint64_t g = grid[idx];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        float u = delta * xsum[t][l];
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            u = fmaf((float) (int8_t) (g >> (8 * j)), __half2float(xv[t][8 * l + j]), u);
                        }
                        if (l < 2) {
                            p12[t] += u;
                        } else {
                            p34[t] += u;
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[r][t] = fmaf(dl1, p12[t], fmaf(dl2, p34[t], acc[r][t]));
                }
            }
        }
    }
    store_acc<NT, R>(acc, y, row0, rows, lane);
}

template <int NT, int R>
__global__ void gemv_iq1m_ntg_kernel(const uint8_t * __restrict__ blocks_in, const __half * __restrict__ x,
                                     float * __restrict__ y, const long long rows, const long long n_sub) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[2048 * 8];
    iq1m_ntg_body<NT, R>(blocks_in, x, y, rows, n_sub, (long long) blockIdx.x, lds);
}

// --- 5..16 tokens per launch for the row-wise types (#244) --------------------
//
// The NT = 1..4 bodies run back to back in one block on its rows, token
// groups of 4 (and the remainder): every token's row comes out of the same
// code as before, so it stays bit-identical to the single-token GEMV, and only
// the first group reads the weights from DRAM; the next groups find the
// block's rows in L2 / the Infinity Cache. (Bodies widened to 16 tokens would
// need 16 x 16 VGPRs of activations alone.)
template <class F>
__device__ __forceinline__ void nt_groups(const int nt, F && f) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int g = nt - t0 < 4 ? nt - t0 : 4;
        if (g == 4) {
            f(std::integral_constant<int, 4>{}, t0);
        } else if (g == 3) {
            f(std::integral_constant<int, 3>{}, t0);
        } else if (g == 2) {
            f(std::integral_constant<int, 2>{}, t0);
        } else {
            f(std::integral_constant<int, 1>{}, t0);
        }
    }
}

template <int R>
__global__ void gemv_q4k_ntw_kernel(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ meta,
                                    const __half * __restrict__ x, float * __restrict__ y, const long long rows,
                                    const long long n_sub, const int nt) {
    nt_groups(nt, [&](auto g, const int t0) {
        q4k_ntg_body<decltype(g)::value, R>(qs, meta, x + t0 * n_sub * 32, y + t0 * rows, rows, n_sub,
                                            (long long) blockIdx.x, nullptr);
    });
}

template <int R>
__global__ void gemv_iq4_ntw_kernel(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ meta,
                                    const __half * __restrict__ x, float * __restrict__ y, const long long rows,
                                    const long long n_sub, const int nt) {
    nt_groups(nt, [&](auto g, const int t0) {
        iq4_ntg_body<decltype(g)::value, R>(qs, meta, x + t0 * n_sub * 32, y + t0 * rows, rows, n_sub,
                                            (long long) blockIdx.x, nullptr);
    });
}

template <int R>
__global__ void gemv_iq2xs_ntw_kernel(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ sc,
                                      const uint8_t * __restrict__ d, const __half * __restrict__ x,
                                      float * __restrict__ y, const long long rows, const long long n_sub,
                                      const int nt) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[4096];
    nt_groups(nt, [&](auto g, const int t0) {
        iq2xs_ntg_body<decltype(g)::value, R>(qs, sc, d, x + t0 * n_sub * 32, y + t0 * rows, rows, n_sub,
                                              (long long) blockIdx.x, lds);
    });
}

template <int R>
__global__ void gemv_iq2xxs_ntw_kernel(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ d,
                                       const __half * __restrict__ x, float * __restrict__ y,
                                       const long long rows, const long long n_sub, const int nt) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[2048];
    nt_groups(nt, [&](auto g, const int t0) {
        iq2xxs_ntg_body<decltype(g)::value, R>(qs, d, x + t0 * n_sub * 32, y + t0 * rows, rows, n_sub,
                                               (long long) blockIdx.x, lds);
    });
}

template <int R>
__global__ void gemv_iq2s_ntw_kernel(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ sg,
                                     const uint8_t * __restrict__ qh, const uint8_t * __restrict__ sc,
                                     const uint8_t * __restrict__ d, const __half * __restrict__ x,
                                     float * __restrict__ y, const long long rows, const long long n_sub,
                                     const int nt) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[8192];
    nt_groups(nt, [&](auto g, const int t0) {
        iq2s_ntg_body<decltype(g)::value, R>(qs, sg, qh, sc, d, x + t0 * n_sub * 32, y + t0 * rows, rows,
                                             n_sub, (long long) blockIdx.x, lds);
    });
}

template <int R>
__global__ void gemv_q2k_ntw_kernel(const uint8_t * __restrict__ sc, const uint8_t * __restrict__ qs,
                                    const uint8_t * __restrict__ d, const uint8_t * __restrict__ dmin,
                                    const __half * __restrict__ x, float * __restrict__ y, const long long rows,
                                    const long long n_sub, const int nt) {
    nt_groups(nt, [&](auto g, const int t0) {
        q2k_ntg_body<decltype(g)::value, R>(sc, qs, d, dmin, x + t0 * n_sub * 32, y + t0 * rows, rows, n_sub,
                                            (long long) blockIdx.x, nullptr);
    });
}

template <int R>
__global__ void gemv_q6k_ntw_kernel(const uint8_t * __restrict__ ql, const uint8_t * __restrict__ qh,
                                    const uint8_t * __restrict__ sc, const uint8_t * __restrict__ d,
                                    const __half * __restrict__ x, float * __restrict__ y, const long long rows,
                                    const long long n_sub, const int nt) {
    nt_groups(nt, [&](auto g, const int t0) {
        q6k_ntg_body<decltype(g)::value, R>(ql, qh, sc, d, x + t0 * n_sub * 32, y + t0 * rows, rows, n_sub,
                                            (long long) blockIdx.x, nullptr);
    });
}

template <int R>
__global__ void gemv_iq1m_ntw_kernel(const uint8_t * __restrict__ blocks_in, const __half * __restrict__ x,
                                     float * __restrict__ y, const long long rows, const long long n_sub,
                                     const int nt) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[2048 * 8];
    nt_groups(nt, [&](auto g, const int t0) {
        iq1m_ntg_body<decltype(g)::value, R>(blocks_in, x + t0 * n_sub * 32, y + t0 * rows, rows, n_sub,
                                             (long long) blockIdx.x, lds);
    });
}

} // namespace

// Workgroups of `kernel` (256 threads, `smem` bytes of LDS) the GPU holds at
// once: the grid of a persistent-warp launch (#63). Cached per kernel and LDS size.
int persistent_wgs(const void * kernel, const size_t smem) {
    static std::vector<std::pair<std::pair<const void *, size_t>, int>> cache;
    for (const auto & e : cache) {
        if (e.first.first == kernel && e.first.second == smem) return e.second;
    }
    int per_cu = 0;
    int dev = 0;
    hipDeviceProp_t prop{};
    (void) hipGetDevice(&dev);
    (void) hipGetDeviceProperties(&prop, dev);
    (void) hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu, kernel, 256, smem);
    const int n = (per_cu > 0 ? per_cu : 1) * prop.multiProcessorCount;
    cache.push_back({{kernel, smem}, n});
    return n;
}

// The grid of a single-token GEMV: every row group's workgroup, or (rows of
// one x chunk: the persistent-warp path) no more than fit at once.
unsigned gemv_grid(const void * kernel, const size_t smem, const int64_t rows, const int64_t rows_per_wg,
                   const bool one_chunk) {
    const int64_t need = (rows + rows_per_wg - 1) / rows_per_wg;
    if (!one_chunk) return (unsigned) need;
    const int64_t fit = persistent_wgs(kernel, smem);
    return (unsigned) (need < fit ? need : fit);
}

bool gemv_iq1_m(const void * blocks, const void * x_f16, float * y, const int64_t rows,
                const int64_t k, hipStream_t stream) {
    if (blocks == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 ||
        k % 256 != 0) {
        return false;
    }
    if (rows % 16 == 0) {
        return launch_tiles<qd::TileIq1m, 1>(blocks, x_f16, y, rows, k, stream);  // #275
    }
    const int64_t n_sub = k / 32;
    const int64_t chunk = n_sub < kIq1mChunkSub ? n_sub : kIq1mChunkSub;
    const size_t smem = 2048 * sizeof(uint64_t) + (size_t) chunk * 64;
    const dim3 grid((unsigned) ((rows + 8 * kIq1mRows - 1) / (8 * kIq1mRows)));
    gemv_iq1_m_kernel<<<grid, 256, smem, stream>>>(static_cast<const uint8_t *>(blocks),
                                                   static_cast<const __half *>(x_f16), y, rows,
                                                   n_sub, chunk);
    return hipGetLastError() == hipSuccess;
}

bool gemv_q4k(const void * packed, const void * x_f16, float * y, const int64_t rows,
              const int64_t k, hipStream_t stream) {
    return gemv_q4k_prefix(packed, x_f16, y, rows, rows, k, stream);
}

bool gemv_q4k_prefix(const void * packed, const void * x_f16, float * y, const int64_t total_rows,
                     const int64_t rows, const int64_t k, hipStream_t stream) {
    if (packed == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 ||
        k % 256 != 0 || rows > total_rows) {
        return false;
    }
    if (total_rows % 16 == 0) {  // the tiles (#244): the first rows are the first tiles
        return rows % 16 == 0 && launch_tiles<qd::TileQ4k, 1>(packed, x_f16, y, rows, k, stream);
    }
    const int64_t n_blocks = total_rows * (k / 256);  // the layout is the whole tensor's
    const omph::format::Q4kLayout l = omph::format::q4k_layout(n_blocks);
    const size_t smem = (size_t) kQ4kChunkSub * 64;
    const auto * base = static_cast<const uint8_t *>(packed);
    const int64_t n_sub = k / 32;
    const dim3 grid(gemv_grid(reinterpret_cast<const void *>(gemv_q4k_kernel), smem, rows, 8 * kQ4kRows, n_sub <= kQ4kChunkSub));
    gemv_q4k_kernel<<<grid, 256, smem, stream>>>(
        base + l.qs_off, base + l.meta_off,
        static_cast<const __half *>(x_f16), y, rows, n_sub);
    return hipGetLastError() == hipSuccess;
}

bool gemv_iq2_s(const void * packed, const void * x_f16, float * y, const int64_t rows,
                const int64_t k, hipStream_t stream) {
    if (packed == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 ||
        k % 256 != 0) {
        return false;
    }
    if (rows % 16 == 0) {
        return launch_tiles<qd::TileIq2s, 1>(packed, x_f16, y, rows, k, stream);  // #253
    }
    const int64_t n_blocks = rows * (k / 256);
    const omph::format::Iq2sLayout l = omph::format::iq2s_layout(n_blocks);
    const int64_t n_sub = k / 32;
    const int64_t chunk = n_sub < kIq2sChunkSub ? n_sub : kIq2sChunkSub;
    const size_t smem = (size_t) chunk * kXPitch * 2 + 1024 * 8;
    const auto * base = static_cast<const uint8_t *>(packed);
    const dim3 grid((unsigned) ((rows + 8 * kIq2sRows - 1) / (8 * kIq2sRows)));
    gemv_iq2s_kernel<<<grid, 256, smem, stream>>>(base + l.qs_off, base + l.signs_off,
                                                  base + l.qh_off, base + l.sc_off, base + l.d_off,
                                                  static_cast<const __half *>(x_f16), y, rows,
                                                  n_sub, chunk);
    return hipGetLastError() == hipSuccess;
}

bool gemv_iq2_xs(const void * packed, const void * x_f16, float * y, const int64_t rows,
                 const int64_t k, hipStream_t stream) {
    if (packed == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 ||
        k % 256 != 0) {
        return false;
    }
    if (rows % 16 == 0) {
        return launch_tiles<qd::TileIq2xs, 1>(packed, x_f16, y, rows, k, stream);  // #253
    }
    const int64_t n_blocks = rows * (k / 256);
    const omph::format::Iq2Layout l = omph::format::iq2_xs_layout(n_blocks);
    const int64_t n_sub = k / 32;
    const int64_t chunk = n_sub < kIq2ChunkSub ? n_sub : kIq2ChunkSub;
    const size_t smem = (size_t) chunk * kXPitch * 2 + 512 * 8;
    const auto * base = static_cast<const uint8_t *>(packed);
    const dim3 grid((unsigned) ((rows + 8 * kIq2Rows - 1) / (8 * kIq2Rows)));
    gemv_iq2xs_kernel<<<grid, 256, smem, stream>>>(base + l.qs_off, base + l.sc_off,
                                                   base + l.d_off,
                                                   static_cast<const __half *>(x_f16), y, rows,
                                                   n_sub, chunk);
    return hipGetLastError() == hipSuccess;
}

bool gemv_iq2_xxs(const void * packed, const void * x_f16, float * y, const int64_t rows,
                  const int64_t k, hipStream_t stream) {
    if (packed == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 ||
        k % 256 != 0) {
        return false;
    }
    if (rows % 16 == 0) {
        return launch_tiles<qd::TileIq2xxs, 1>(packed, x_f16, y, rows, k, stream);  // #253
    }
    const int64_t n_blocks = rows * (k / 256);
    const omph::format::Iq2Layout l = omph::format::iq2_xxs_layout(n_blocks);
    const int64_t n_sub = k / 32;
    const int64_t chunk = n_sub < kIq2ChunkSub ? n_sub : kIq2ChunkSub;
    const size_t smem = (size_t) chunk * 64 + 256 * 8;
    const auto * base = static_cast<const uint8_t *>(packed);
    const dim3 grid((unsigned) ((rows + 8 * kIq2Rows - 1) / (8 * kIq2Rows)));
    gemv_iq2xxs_kernel<<<grid, 256, smem, stream>>>(base + l.qs_off, base + l.d_off,
                                                    static_cast<const __half *>(x_f16), y, rows,
                                                    n_sub, chunk);
    return hipGetLastError() == hipSuccess;
}

bool gemv_q6k(const void * packed, const void * x_f16, float * y, const int64_t rows,
              const int64_t k, hipStream_t stream) {
    if (packed == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 ||
        k % 256 != 0) {
        return false;
    }
    if (rows % 16 == 0) {
        return launch_tiles<qd::TileQ6k, 1>(packed, x_f16, y, rows, k, stream);  // #258
    }
    const int64_t n_blocks = rows * (k / 256);
    const omph::format::Q6kLayout l = omph::format::q6k_layout(n_blocks);
    const int64_t n_sub = k / 32;
    const int64_t chunk = n_sub < kQ6kChunkSub ? n_sub : kQ6kChunkSub;
    const size_t smem = (size_t) (chunk / 4) * kQ6kXPitch * 2;  // padded groups
    const auto * base = static_cast<const uint8_t *>(packed);
    const dim3 grid(gemv_grid(reinterpret_cast<const void *>(gemv_q6k_kernel), smem, rows, 8 * kQ6kRows, n_sub <= chunk));
    gemv_q6k_kernel<<<grid, 256, smem, stream>>>(base + l.ql_off, base + l.qh_off,
                                                 base + l.sc_off, base + l.d_off,
                                                 static_cast<const __half *>(x_f16), y, rows,
                                                 n_sub, chunk);
    return hipGetLastError() == hipSuccess;
}

bool gemv_q2k(const void * packed, const void * x_f16, float * y, const int64_t rows,
              const int64_t k, hipStream_t stream) {
    if (packed == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 ||
        k % 256 != 0) {
        return false;
    }
    if (rows % 16 == 0) {
        return launch_tiles<qd::TileQ2k, 1>(packed, x_f16, y, rows, k, stream);  // #253
    }
    const int64_t n_blocks = rows * (k / 256);
    const omph::format::Q2kLayout l = omph::format::q2k_layout(n_blocks);
    const int64_t n_sub = k / 32;
    const int64_t chunk = n_sub < kQ2kChunkSub ? n_sub : kQ2kChunkSub;
    const size_t smem = (size_t) (chunk / 4) * kQ2kXPitch * 2;  // padded groups
    const auto * base = static_cast<const uint8_t *>(packed);
    const dim3 grid(gemv_grid(reinterpret_cast<const void *>(gemv_q2k_kernel), smem, rows, 8 * kQ2kRows, n_sub <= chunk));
    gemv_q2k_kernel<<<grid, 256, smem, stream>>>(base + l.sc_off, base + l.qs_off,
                                                 base + l.d_off, base + l.dmin_off,
                                                 static_cast<const __half *>(x_f16), y, rows,
                                                 n_sub, chunk);
    return hipGetLastError() == hipSuccess;
}

bool gemv_iq3_s(const void * packed, const void * x_f16, float * y, const int64_t rows,
                const int64_t k, hipStream_t stream) {
    if (packed == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0) {
        return false;
    }
    return launch_tiles<qd::TileIq3s, 1>(packed, x_f16, y, rows, k, stream);
}

// Launches an NT-token kernel: activations in LDS for NT tokens, so the chunk
// shrinks by NT to stay inside the 64 KB the single-token kernels assume.
template <int NT, int R = 4>
bool launch_iq2xs_ntg(const void * packed, const void * x_f16, float * y, const int64_t rows,
                      const int64_t k, hipStream_t stream) {
    const omph::format::Iq2Layout l = omph::format::iq2_xs_layout(rows * (k / 256));
    const auto * base = static_cast<const uint8_t *>(packed);
    gemv_iq2xs_ntg_kernel<NT, R><<<(unsigned) ((rows + 8 * R - 1) / (8 * R)), 256, 0, stream>>>(
        base + l.qs_off, base + l.sc_off, base + l.d_off, static_cast<const __half *>(x_f16), y,
        rows, k / 32);
    return hipGetLastError() == hipSuccess;
}

template <int NT, int R = 4>
bool launch_iq2xxs_ntg(const void * packed, const void * x_f16, float * y, const int64_t rows,
                       const int64_t k, hipStream_t stream) {
    const omph::format::Iq2Layout l = omph::format::iq2_xxs_layout(rows * (k / 256));
    const auto * base = static_cast<const uint8_t *>(packed);
    gemv_iq2xxs_ntg_kernel<NT, R><<<(unsigned) ((rows + 8 * R - 1) / (8 * R)), 256, 0, stream>>>(
        base + l.qs_off, base + l.d_off, static_cast<const __half *>(x_f16), y, rows, k / 32);
    return hipGetLastError() == hipSuccess;
}

template <int NT, int R = 4>
bool launch_iq2s_ntg(const void * packed, const void * x_f16, float * y, const int64_t rows,
                     const int64_t k, hipStream_t stream) {
    const omph::format::Iq2sLayout l = omph::format::iq2s_layout(rows * (k / 256));
    const auto * base = static_cast<const uint8_t *>(packed);
    gemv_iq2s_ntg_kernel<NT, R><<<(unsigned) ((rows + 8 * R - 1) / (8 * R)), 256, 0, stream>>>(
        base + l.qs_off, base + l.signs_off, base + l.qh_off, base + l.sc_off, base + l.d_off,
        static_cast<const __half *>(x_f16), y, rows, k / 32);
    return hipGetLastError() == hipSuccess;
}

template <int NT, int R = 4>
bool launch_q2k_ntg(const void * packed, const void * x_f16, float * y, const int64_t rows,
                    const int64_t k, hipStream_t stream) {
    const omph::format::Q2kLayout l = omph::format::q2k_layout(rows * (k / 256));
    const auto * base = static_cast<const uint8_t *>(packed);
    gemv_q2k_ntg_kernel<NT, R><<<(unsigned) ((rows + 8 * R - 1) / (8 * R)), 256, 0, stream>>>(
        base + l.sc_off, base + l.qs_off, base + l.d_off, base + l.dmin_off,
        static_cast<const __half *>(x_f16), y, rows, k / 32);
    return hipGetLastError() == hipSuccess;
}

template <int NT, int R = 4>
bool launch_q4k_ntg(const void * packed, const void * x_f16, float * y, const int64_t rows,
                    const int64_t k, hipStream_t stream) {
    const omph::format::Q4kLayout l = omph::format::q4k_layout(rows * (k / 256));
    const auto * base = static_cast<const uint8_t *>(packed);
    gemv_q4k_ntg_kernel<NT, R><<<(unsigned) ((rows + 8 * R - 1) / (8 * R)), 256, 0, stream>>>(
        base + l.qs_off, base + l.meta_off, static_cast<const __half *>(x_f16), y, rows, k / 32);
    return hipGetLastError() == hipSuccess;
}

template <int NT, int R = 4>
bool launch_iq4_ntg(const void * packed, const void * x_f16, float * y, const int64_t rows,
                    const int64_t k, hipStream_t stream) {
    const omph::format::Iq4Layout l = omph::format::iq4_layout(rows * (k / 256));
    const auto * base = static_cast<const uint8_t *>(packed);
    gemv_iq4_ntg_kernel<NT, R><<<(unsigned) ((rows + 8 * R - 1) / (8 * R)), 256, 0, stream>>>(
        base + l.qs_off, base + l.meta_off, static_cast<const __half *>(x_f16), y, rows, k / 32);
    return hipGetLastError() == hipSuccess;
}

bool gemv_iq3_xxs(const void * packed, const void * x_f16, float * y, const int64_t rows,
                  const int64_t k, hipStream_t stream) {
    if (packed == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0) {
        return false;
    }
    return launch_tiles<qd::TileIq3xxs, 1>(packed, x_f16, y, rows, k, stream);  // #219
}

bool gemv_iq4_xs(const void * packed, const void * x_f16, float * y, const int64_t rows,
                 const int64_t k, hipStream_t stream) {
    if (packed == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 ||
        k % 256 != 0) {
        return false;
    }
    if (rows % 16 == 0) {
        return launch_tiles<qd::TileIq4xs, 1>(packed, x_f16, y, rows, k, stream);  // #244
    }
    const int64_t n_blocks = rows * (k / 256);
    const omph::format::Iq4Layout l = omph::format::iq4_layout(n_blocks);
    const int64_t n_sub = k / 32;
    const int64_t chunk = n_sub < kIq4ChunkSub ? n_sub : kIq4ChunkSub;
    const size_t smem = (size_t) chunk * 64;
    if (smem > 64 * 1024) {
        return false;
    }
    const auto * base = static_cast<const uint8_t *>(packed);
    const dim3 grid(gemv_grid(reinterpret_cast<const void *>(gemv_iq4_kernel), smem, rows, 8 * kIq4Rows,
                              n_sub <= chunk));
    gemv_iq4_kernel<<<grid, 256, smem, stream>>>(base + l.qs_off, base + l.meta_off,
                                                 static_cast<const __half *>(x_f16), y, rows,
                                                 n_sub, chunk);
    return hipGetLastError() == hipSuccess;
}

GemvOccupancy gemv_occupancy() {
    GemvOccupancy o;
    const void * kernels[4] = {(const void *) gemv_q4k_kernel, (const void *) gemv_iq4_kernel,
                               (const void *) gemv_tiles_kernel<qd::TileIq3xxs, 1>,
                               (const void *) gemv_tiles_kernel<qd::TileIq3s, 1>};
    o.smem_q4k = (size_t) kQ4kChunkSub * 64;
    o.smem_iq4 = (size_t) kIq4ChunkSub * 64;
    o.smem_iq3 = 0;   // static LDS (the tile kernel, #219)
    o.smem_iq3s = 0;  // static LDS (the tile kernel)
    int n = 0;
    const size_t smems[4] = {o.smem_q4k, o.smem_iq4, o.smem_iq3, o.smem_iq3s};
    int results[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        (void) hipOccupancyMaxActiveBlocksPerMultiprocessor(&results[i], kernels[i], 256,
                                                            smems[i]);
    }
    o.q4k = results[0];
    o.iq4 = results[1];
    o.iq3 = results[2];
    o.iq3s = results[3];
    o.block = 256;
    (void) n;
    return o;
}

bool gemv_bf16(const void * w, const void * x_f16, float * y, const int64_t rows, const int64_t k,
               hipStream_t stream) {
    if (w == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 || k % 256 != 0) {
        return false;
    }
    gemv_bf16_kernel<<<(unsigned) rows, kBf16Threads, 0, stream>>>(
        static_cast<const uint16_t *>(w), static_cast<const __half *>(x_f16), y, rows, k);
    return hipGetLastError() == hipSuccess;
}

template <int NT, int R = 2>
bool launch_q6k_ntg(const void * packed, const void * x_f16, float * y, const int64_t rows,
                    const int64_t k, hipStream_t stream) {
    const omph::format::Q6kLayout l = omph::format::q6k_layout(rows * (k / 256));
    const auto * base = static_cast<const uint8_t *>(packed);
    gemv_q6k_ntg_kernel<NT, R><<<(unsigned) ((rows + 8 * R - 1) / (8 * R)), 256, 0, stream>>>(
        base + l.ql_off, base + l.qh_off, base + l.sc_off, base + l.d_off, static_cast<const __half *>(x_f16), y,
        rows, k / 32);
    return hipGetLastError() == hipSuccess;
}

template <int NT, int R = 4>
bool launch_iq1m_ntg(const void * blocks, const void * x_f16, float * y, const int64_t rows, const int64_t k,
                     hipStream_t stream) {
    gemv_iq1m_ntg_kernel<NT, R><<<(unsigned) ((rows + 8 * R - 1) / (8 * R)), 256, 0, stream>>>(
        static_cast<const uint8_t *>(blocks), static_cast<const __half *>(x_f16), y, rows, k / 32);
    return hipGetLastError() == hipSuccess;
}

bool gemv_multi(const uint32_t type, const void * packed, const void * x_f16, float * y,
                const int64_t rows, const int64_t k, const int nt, hipStream_t stream) {
    if (packed == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 ||
        k % 256 != 0 || nt < 2 || nt > 4) {
        return false;
    }
    switch (type) {
        case 8:
        case 13:
            // in tiles when rows % 16 == 0 (#563), else the GGUF blocks
            if (rows % 16 == 0) {
                return type == 8 ? launch_tiles_n<qd::TileQ8>(nt, packed, x_f16, y, rows, k, stream)
                                 : launch_tiles_n<qd::TileQ5k>(nt, packed, x_f16, y, rows, k, stream);
            }
            return gemv_legacy_n(type, packed, x_f16, y, rows, k, nt, stream);
        case 2:
            // the GGUF-block types (#492): their NT kernels (#496)
            return gemv_legacy_n(type, packed, x_f16, y, rows, k, nt, stream);
        case 21:
            return launch_tiles_n<qd::TileIq3s>(nt, packed, x_f16, y, rows, k, stream);
        case 18:
            return launch_tiles_n<qd::TileIq3xxs>(nt, packed, x_f16, y, rows, k, stream);
        case 12:
            if (rows % 16 == 0) return launch_tiles_n<qd::TileQ4k>(nt, packed, x_f16, y, rows, k, stream);
            if (nt == 2) return launch_q4k_ntg<2>(packed, x_f16, y, rows, k, stream);
            if (nt == 3) return launch_q4k_ntg<3>(packed, x_f16, y, rows, k, stream);
            return launch_q4k_ntg<4>(packed, x_f16, y, rows, k, stream);
        case 23:
            if (rows % 16 == 0) return launch_tiles_n<qd::TileIq4xs>(nt, packed, x_f16, y, rows, k, stream);
            if (nt == 2) return launch_iq4_ntg<2>(packed, x_f16, y, rows, k, stream);
            if (nt == 3) return launch_iq4_ntg<3>(packed, x_f16, y, rows, k, stream);
            return launch_iq4_ntg<4>(packed, x_f16, y, rows, k, stream);
        case 17:
            if (rows % 16 == 0) return launch_tiles_n<qd::TileIq2xs>(nt, packed, x_f16, y, rows, k, stream);
            if (nt == 2) return launch_iq2xs_ntg<2>(packed, x_f16, y, rows, k, stream);
            if (nt == 3) return launch_iq2xs_ntg<3>(packed, x_f16, y, rows, k, stream);
            return launch_iq2xs_ntg<4>(packed, x_f16, y, rows, k, stream);
        case 16:
            if (rows % 16 == 0) return launch_tiles_n<qd::TileIq2xxs>(nt, packed, x_f16, y, rows, k, stream);
            if (nt == 2) return launch_iq2xxs_ntg<2>(packed, x_f16, y, rows, k, stream);
            if (nt == 3) return launch_iq2xxs_ntg<3>(packed, x_f16, y, rows, k, stream);
            return launch_iq2xxs_ntg<4>(packed, x_f16, y, rows, k, stream);
        case 22:
            if (rows % 16 == 0) return launch_tiles_n<qd::TileIq2s>(nt, packed, x_f16, y, rows, k, stream);
            if (nt == 2) return launch_iq2s_ntg<2>(packed, x_f16, y, rows, k, stream);
            if (nt == 3) return launch_iq2s_ntg<3>(packed, x_f16, y, rows, k, stream);
            return launch_iq2s_ntg<4>(packed, x_f16, y, rows, k, stream);
        case 10:
            if (rows % 16 == 0) return launch_tiles_n<qd::TileQ2k>(nt, packed, x_f16, y, rows, k, stream);
            if (nt == 2) return launch_q2k_ntg<2>(packed, x_f16, y, rows, k, stream);
            if (nt == 3) return launch_q2k_ntg<3>(packed, x_f16, y, rows, k, stream);
            return launch_q2k_ntg<4>(packed, x_f16, y, rows, k, stream);
        case 14:
            if (rows % 16 == 0) return launch_tiles_n<qd::TileQ6k>(nt, packed, x_f16, y, rows, k, stream);
            if (nt == 2) return launch_q6k_ntg<2>(packed, x_f16, y, rows, k, stream);
            if (nt == 3) return launch_q6k_ntg<3>(packed, x_f16, y, rows, k, stream);
            return launch_q6k_ntg<4>(packed, x_f16, y, rows, k, stream);
        case 29:  // #226
            if (rows % 16 == 0) return launch_tiles_n<qd::TileIq1m>(nt, packed, x_f16, y, rows, k, stream);
            if (nt == 2) return launch_iq1m_ntg<2>(packed, x_f16, y, rows, k, stream);
            if (nt == 3) return launch_iq1m_ntg<3>(packed, x_f16, y, rows, k, stream);
            return launch_iq1m_ntg<4>(packed, x_f16, y, rows, k, stream);
        default: return false;
    }
}

bool gemv_hc(const uint32_t down_type, const void * down, const uint32_t up_type, const void * up, const void * x_f16,
             const float * xn, void * lo_f16, void * y_f16, void * y_lo_f16, const int64_t ne, const int64_t hc,
             const int64_t lr, const int nt, hipStream_t stream) {
    if (down_type != 8 || up_type != 8 || hc != 4 || lr != 256 || ne % 256 != 0 || nt < 1 || nt > kTileMaxTokens) {
        return false;
    }
    gemv_hc_down_kernel<qd::TileQ8><<<(unsigned) (lr / 16), 256, 0, stream>>>(
        static_cast<const uint8_t *>(down), static_cast<const __half *>(x_f16), static_cast<__half *>(lo_f16), lr,
        hc * ne / 256, nt, 1.0f / (float) hc);
    gemv_hc_up_kernel<qd::TileQ8><<<(unsigned) (ne / 32), 256, 0, stream>>>(
        static_cast<const uint8_t *>(up), static_cast<const __half *>(lo_f16), xn, static_cast<__half *>(y_f16),
        static_cast<__half *>(y_lo_f16), ne, nt);
    return hipGetLastError() == hipSuccess;
}

bool gemv_tokens(const uint32_t type, const void * packed, const void * x_f16, float * y, const int64_t rows,
                 const int64_t k, const int nt, hipStream_t stream) {
    if (packed == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || nt < 1 || nt > kTileMaxTokens) {
        return false;
    }
    if (type == 21) return launch_tiles_n<qd::TileIq3s>(nt, packed, x_f16, y, rows, k, stream);
    if (type == 18) return launch_tiles_n<qd::TileIq3xxs>(nt, packed, x_f16, y, rows, k, stream);
    if (rows % 16 == 0 && type == 12) return launch_tiles_n<qd::TileQ4k>(nt, packed, x_f16, y, rows, k, stream);
    if (rows % 16 == 0 && type == 23) return launch_tiles_n<qd::TileIq4xs>(nt, packed, x_f16, y, rows, k, stream);
    if (rows % 16 == 0 && type == 22) return launch_tiles_n<qd::TileIq2s>(nt, packed, x_f16, y, rows, k, stream);
    if (rows % 16 == 0 && type == 10) return launch_tiles_n<qd::TileQ2k>(nt, packed, x_f16, y, rows, k, stream);
    if (rows % 16 == 0 && type == 17) return launch_tiles_n<qd::TileIq2xs>(nt, packed, x_f16, y, rows, k, stream);
    if (rows % 16 == 0 && type == 16) return launch_tiles_n<qd::TileIq2xxs>(nt, packed, x_f16, y, rows, k, stream);
    if (rows % 16 == 0 && type == 14) return launch_tiles_n<qd::TileQ6k>(nt, packed, x_f16, y, rows, k, stream);
    if (rows % 16 == 0 && type == 29) return launch_tiles_n<qd::TileIq1m>(nt, packed, x_f16, y, rows, k, stream);
    if (rows % 16 == 0 && type == 8) return launch_tiles_n<qd::TileQ8>(nt, packed, x_f16, y, rows, k, stream);
    if (rows % 16 == 0 && type == 13) return launch_tiles_n<qd::TileQ5k>(nt, packed, x_f16, y, rows, k, stream);
    if (nt <= 4 || k % 256 != 0) {
        return false;  // 2..4: gemv_multi's kernels (and gemv_group); 5..16 below (#244)
    }
    const auto * base = static_cast<const uint8_t *>(packed);
    const auto * x = static_cast<const __half *>(x_f16);
    const long long n_sub = k / 32;
    const int64_t nb = rows * (k / 256);
    constexpr int R = 4;
    const unsigned grid = (unsigned) ((rows + 8 * R - 1) / (8 * R));
    switch (type) {
        case 12: {
            const omph::format::Q4kLayout l = omph::format::q4k_layout(nb);
            gemv_q4k_ntw_kernel<R><<<grid, 256, 0, stream>>>(base + l.qs_off, base + l.meta_off, x, y, rows, n_sub,
                                                             nt);
            break;
        }
        case 23: {
            const omph::format::Iq4Layout l = omph::format::iq4_layout(nb);
            gemv_iq4_ntw_kernel<R><<<grid, 256, 0, stream>>>(base + l.qs_off, base + l.meta_off, x, y, rows, n_sub,
                                                             nt);
            break;
        }
        case 17: {
            const omph::format::Iq2Layout l = omph::format::iq2_xs_layout(nb);
            gemv_iq2xs_ntw_kernel<R><<<grid, 256, 0, stream>>>(base + l.qs_off, base + l.sc_off, base + l.d_off, x,
                                                               y, rows, n_sub, nt);
            break;
        }
        case 16: {
            const omph::format::Iq2Layout l = omph::format::iq2_xxs_layout(nb);
            gemv_iq2xxs_ntw_kernel<R><<<grid, 256, 0, stream>>>(base + l.qs_off, base + l.d_off, x, y, rows, n_sub,
                                                                nt);
            break;
        }
        case 22: {
            const omph::format::Iq2sLayout l = omph::format::iq2s_layout(nb);
            gemv_iq2s_ntw_kernel<R><<<grid, 256, 0, stream>>>(base + l.qs_off, base + l.signs_off, base + l.qh_off,
                                                              base + l.sc_off, base + l.d_off, x, y, rows, n_sub, nt);
            break;
        }
        case 10: {
            const omph::format::Q2kLayout l = omph::format::q2k_layout(nb);
            gemv_q2k_ntw_kernel<R><<<grid, 256, 0, stream>>>(base + l.sc_off, base + l.qs_off, base + l.d_off,
                                                             base + l.dmin_off, x, y, rows, n_sub, nt);
            break;
        }
        case 14: {  // R = 2, as launch_q6k_ntg
            const omph::format::Q6kLayout l = omph::format::q6k_layout(nb);
            gemv_q6k_ntw_kernel<2><<<(unsigned) ((rows + 15) / 16), 256, 0, stream>>>(
                base + l.ql_off, base + l.qh_off, base + l.sc_off, base + l.d_off, x, y, rows, n_sub, nt);
            break;
        }
        case 29:  // #226
            gemv_iq1m_ntw_kernel<R><<<grid, 256, 0, stream>>>(base, x, y, rows, n_sub, nt);
            break;
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

// --- sibling GEMVs in one launch (#214) ------------------------------------
//
// The 2-3 GEMVs a layer runs on one input (ffn_gate + ffn_up, attn_qkv +
// attn_gate, attn_q + attn_k + attn_v) as one launch of 1..16 tokens (#214,
// #255): each launch costs ~6-10 us of fill / drain plus the gap to the next
// (omph-gemv-bench --group). The grid is the members' grids back to back; a
// block finds its member and runs that type's tile body (the same code as the
// type's own tile kernel, so the outputs are bit-identical), with one LDS
// buffer sized for the largest (the IQ2_S grid). Carrying every body costs
// occupancy (8 waves per SIMD), which the tile GEMVs absorb (#214).
namespace {

constexpr int kGroupLds = qd::TileIq2s::kLds + 8704;  // the IQ2_S tiles (the largest grid) + reduction

struct GroupItem {
    uint32_t type;
    unsigned blocks;          // this member's blocks
    const uint8_t * w;        // the tiles
    float * y;
    long long rows;
    long long n;              // k / 256
};

struct GroupArgs {
    GroupItem it[kGemvGroupMax];
    int n;
};

// The type's body, inlined. Left alone the allocator gave the switch more
// registers than any one body needs (NT = 4: 230 VGPRs; NT = 2, 3: 256 with
// spills), and non-inlined calls cost more still (256 VGPRs plus scratch); the
// kernel asks for 8 waves per SIMD instead (<= 192 VGPRs, no spills).
template <int NT>
__device__ __forceinline__ void group_body(const GroupItem & t, const __half * __restrict__ x, const long long b,
                                        uint8_t * __restrict__ lds) {
    switch (t.type) {
        case 21: tiles_body<qd::TileIq3s, NT>(t.w, x, t.y, t.rows, t.n, b, lds); break;
        case 18: tiles_body<qd::TileIq3xxs, NT>(t.w, x, t.y, t.rows, t.n, b, lds); break;
        case 12: tiles_body<qd::TileQ4k, NT>(t.w, x, t.y, t.rows, t.n, b, lds); break;
        case 23: tiles_body<qd::TileIq4xs, NT>(t.w, x, t.y, t.rows, t.n, b, lds); break;
        case 17: tiles_body<qd::TileIq2xs, NT>(t.w, x, t.y, t.rows, t.n, b, lds); break;
        case 16: tiles_body<qd::TileIq2xxs, NT>(t.w, x, t.y, t.rows, t.n, b, lds); break;
        case 22: tiles_body<qd::TileIq2s, NT>(t.w, x, t.y, t.rows, t.n, b, lds); break;
        case 10: tiles_body<qd::TileQ2k, NT>(t.w, x, t.y, t.rows, t.n, b, lds); break;
        case 14: tiles_body<qd::TileQ6k, NT>(t.w, x, t.y, t.rows, t.n, b, lds); break;
        case 8: tiles_body<qd::TileQ8, NT>(t.w, x, t.y, t.rows, t.n, b, lds); break;
        case 13: tiles_body<qd::TileQ5k, NT>(t.w, x, t.y, t.rows, t.n, b, lds); break;
        default: break;
    }
}

template <int NT>
__global__ __launch_bounds__(256, 8) void gemv_group_kernel(const GroupArgs g, const __half * __restrict__ x) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[kGroupLds];
    long long b = blockIdx.x;
    int m = 0;
    while (m + 1 < g.n && b >= (long long) g.it[m].blocks) {
        b -= g.it[m].blocks;
        ++m;
    }
    group_body<NT>(g.it[m], x, b, lds);
}

// One member's device record; false for a type without a tile body (the tiles
// take any token count; IQ1_M is left out: its 16 KiB codebook in the shared
// LDS cost the grouped launch more than the one launch it saves, #226).
bool group_item(const GemvGroupItem & in, GroupItem & o) {
    switch (in.type) {
        case 21: case 18: case 12: case 23: case 22: case 10: case 17: case 16: case 14: case 8: case 13: break;
        default: return false;
    }
    if (in.rows % 16 != 0) return false;
    o = GroupItem{};
    o.type = in.type;
    o.w = static_cast<const uint8_t *>(in.packed);
    o.y = in.y;
    o.rows = in.rows;
    o.n = in.k / 256;
    o.blocks = (unsigned) ((in.rows / 16 + kTileTiles - 1) / kTileTiles);
    return true;
}

} // namespace

bool gemv_group(const GemvGroupItem * items, const int n, const void * x_f16, const int nt, hipStream_t stream) {
    // NT = 4 only: at 2 and 3 tokens the grouped kernel is no faster (2) or
    // slower (3: -1.5 ms over the model's groups, spills), #214
    if (items == nullptr || x_f16 == nullptr || n < 2 || n > kGemvGroupMax || nt < 1 || nt > kTileMaxTokens) {
        return false;
    }
    GroupArgs g{};
    g.n = n;
    unsigned total = 0;
    for (int i = 0; i < n; ++i) {
        const GemvGroupItem & in = items[i];
        if (in.packed == nullptr || in.y == nullptr || in.rows <= 0 || in.k <= 0 || in.k % 256 != 0 ||
            in.k != items[0].k || !group_item(in, g.it[i])) {
            return false;
        }
        total += g.it[i].blocks;
    }
    const auto * x = static_cast<const __half *>(x_f16);
    switch (nt) {
#define OMPH_GROUP_NT(N) case N: gemv_group_kernel<N><<<total, 256, 0, stream>>>(g, x); break;
        OMPH_GROUP_NT(1) OMPH_GROUP_NT(2) OMPH_GROUP_NT(3) OMPH_GROUP_NT(4) OMPH_GROUP_NT(5) OMPH_GROUP_NT(6)
        OMPH_GROUP_NT(7) OMPH_GROUP_NT(8) OMPH_GROUP_NT(9) OMPH_GROUP_NT(10) OMPH_GROUP_NT(11) OMPH_GROUP_NT(12)
        OMPH_GROUP_NT(13) OMPH_GROUP_NT(14) OMPH_GROUP_NT(15) OMPH_GROUP_NT(16)
#undef OMPH_GROUP_NT
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

// --- dequantization from the repacked layouts (M8) --------------------------
//
// f16 rows of a repacked tensor for the GEMM path, read from VRAM: a --gemv
// runner keeps no GGUF bytes, and staging them from the file costs PCIe time.
// One thread per 32-weight sub-block: the GEMV kernels' decode, then each
// weight as the raw dequant kernels compute it (dequant.hip: same float
// expressions, same order), written as four uint4. The grid values come out
// of the decode signed (exact in f16), and db * (+-g) == +-(db * g) exactly, so
// the f16 output is bit-identical to dequantizing the GGUF bytes.
namespace {

// Thread i of a launch over rows row0 .. row0 + nrows - 1: its tensor row and
// sub-block, and the output row (relative to row0).
__device__ inline bool rp_index(const long long row0, const long long nrows,
                                const long long n_sub, long long & row, long long & s,
                                long long & out_row) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrows * n_sub) {
        return false;
    }
    out_row = i / n_sub;
    row = row0 + out_row;
    s = i % n_sub;
    return true;
}

// One sub-block per thread, decoded by the type's decoder (quant_decode.hh)
// and written as four uint4.
template <class Dec>
__global__ void rp_kernel(const Dec dec, __half * __restrict__ dst, const long long row0,
                          const long long rows, const long long n_sub) {
    long long row, s, out_row;
    if (!rp_index(row0, rows, n_sub, row, s, out_row)) return;
    float v[32];
    dec.decode(dec.load(row, s), s, v);
    uint4 o[4];
    qd::pack32(v, o);
    uint4 * out = reinterpret_cast<uint4 *>(dst + out_row * n_sub * 32 + s * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = o[i];
    }
}

} // namespace

bool dequant_repacked(const uint32_t type, const void * packed, void * dst_f16,
                      const int64_t rows, const int64_t k, hipStream_t stream, int64_t row0,
                      int64_t nrows) {
    if (nrows < 0) {
        nrows = rows - row0;
    }
    if (packed == nullptr || dst_f16 == nullptr || rows <= 0 || k <= 0 || k % 256 != 0 ||
        row0 < 0 || nrows <= 0 || row0 + nrows > rows) {
        return false;
    }
    const auto * base = static_cast<const uint8_t *>(packed);
    auto * dst = static_cast<__half *>(dst_f16);
    const int64_t n_blocks = rows * (k / 256);
    const long long n_sub = k / 32;
    const unsigned grid = (unsigned) ((nrows * n_sub + 255) / 256);
    const long long blocks = k / 256;
    const auto launch = [&](const auto dec) {
        rp_kernel<<<grid, 256, 0, stream>>>(dec, dst, row0, nrows, n_sub);
    };
    switch (type) {
        case 21: launch(qd::DecIq3sTile::make(base, n_blocks, blocks)); break;
        case 18: launch(qd::DecIq3xxsTile::make(base, n_blocks, blocks)); break;
        case 16:
            if (rows % 16 == 0) launch(qd::DecIq2xxsTile::make(base, n_blocks, blocks));
            else launch(qd::DecIq2xxs::make(base, n_blocks, blocks));
            break;
        case 17:
            if (rows % 16 == 0) launch(qd::DecIq2xsTile::make(base, n_blocks, blocks));
            else launch(qd::DecIq2xs::make(base, n_blocks, blocks));
            break;
        case 22:
            if (rows % 16 == 0) launch(qd::DecIq2sTile::make(base, n_blocks, blocks));
            else launch(qd::DecIq2s::make(base, n_blocks, blocks));
            break;
        case 23:
            if (rows % 16 == 0) launch(qd::DecIq4xsTile::make(base, n_blocks, blocks));
            else launch(qd::DecIq4xs::make(base, n_blocks, blocks));
            break;
        case 12:
            if (rows % 16 == 0) launch(qd::DecQ4kTile::make(base, n_blocks, blocks));
            else launch(qd::DecQ4k::make(base, n_blocks, blocks));
            break;
        case 10:
            if (rows % 16 == 0) launch(qd::DecQ2kTile::make(base, n_blocks, blocks));
            else launch(qd::DecQ2k::make(base, n_blocks, blocks));
            break;
        case 14:
            if (rows % 16 == 0) launch(qd::DecQ6kTile::make(base, n_blocks, blocks));
            else launch(qd::DecQ6k::make(base, n_blocks, blocks));
            break;
        case 29:
            if (rows % 16 == 0) launch(qd::DecIq1mTile::make(base, n_blocks, blocks));
            else launch(qd::DecIq1m::make(base, n_blocks, blocks));
            break;
        case 8:  // #563: tiles only (other row counts keep the GGUF blocks: dequantize)
            if (rows % 16 != 0) return false;
            launch(qd::DecQ8Tile::make(base, n_blocks, blocks));
            break;
        case 13:
            if (rows % 16 != 0) return false;
            launch(qd::DecQ5kTile::make(base, n_blocks, blocks));
            break;
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}


// ---------------------------------------------------------- MoE expert GEMV
//
// One launch for every selected expert of one matrix of a 3-D tensor (#497):
// grid.z is the expert *slot* (the router's ranking), ids[slot] picks the
// expert, exps[expert] its slice (VRAM or pinned host memory, #512) and the slot's rows of output go to y + slot * rows. `PerSlotX` is the
// down projections, whose input rows are per slot; the gate / up read the same
// token. The tile layout's offsets are a function of the tile and block index
// alone, so an expert is a contiguous run of tiles and one launch covers all
// of them.

namespace {

template <class TD, int KW>
__global__ __launch_bounds__(256, 8) void gemv_moe_tile_kernel(
    const uint8_t * const * __restrict__ exps, const int * __restrict__ ids,
    const __half * __restrict__ x, float * __restrict__ y, const long long rows,
    const long long blocks, const int slots_per_x) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[TD::kLds + 8704];
    const long long slot = blockIdx.z;
    const uint8_t * w = exps[ids[slot]];
    const __half * xs = x + (slot / slots_per_x) * (blocks * 256);
    tiles_body<TD, 1, KW>(w, xs, y + slot * rows, rows, blocks, (long long) blockIdx.x, lds);
}

template <class TD>
bool launch_moe_tile(const uint8_t * const * exps, const int * ids, const __half * x,
                     float * y, const int64_t rows, const int64_t k, const int slots, const int slots_per_x,
                     hipStream_t stream) {
    if (rows % 16 != 0 || k % 256 != 0 || slots <= 0 || slots > kMoeMaxSlots || slots_per_x <= 0) {
        return false;
    }
    // k of 2 blocks or fewer (the down projections, #522): 2 waves per tile
    if (k / 256 <= 2) {
        const unsigned grid = (unsigned) ((rows / 16 + 3) / 4);
        gemv_moe_tile_kernel<TD, 2><<<dim3(grid, 1, (unsigned) slots), 256, 0, stream>>>(
            exps, ids, x, y, rows, k / 256, slots_per_x);
    } else {
        const unsigned grid = (unsigned) ((rows / 16 + kTileTiles - 1) / kTileTiles);
        gemv_moe_tile_kernel<TD, kTileKW><<<dim3(grid, 1, (unsigned) slots), 256, 0, stream>>>(
            exps, ids, x, y, rows, k / 256, slots_per_x);
    }
    return hipGetLastError() == hipSuccess;
}

// The experts' gate and up projections and their SwiGLU in one launch (#522):
// a workgroup's two tiles are the gate and the up of the same 16 rows of one
// slot (4 waves each: tiles_body's k split and summation order, so the sums
// are bit for bit those of two gemv_moe calls), and the epilogue writes
// f16(silu(g) * u) as swiglu_f16 does.
template <class TD>
__global__ __launch_bounds__(256, 8) void gemv_moe_gu_kernel(
    const uint8_t * const * __restrict__ gate, const uint8_t * const * __restrict__ up,
    const int * __restrict__ ids, const __half * __restrict__ x, __half * __restrict__ out,
    const long long rows, const long long blocks, const int slots_per_x) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[TD::kLds + 8704];
    float (*red)[16][17] = reinterpret_cast<float (*)[16][17]>(lds + TD::kLds);
    const long long slot = blockIdx.z;
    const int e = ids[slot];
    const __half * xs = x + (slot / slots_per_x) * (blocks * 256);
    const int tid = (int) threadIdx.x;
    TD::init(lds);
    __syncthreads();
    const int lane = tid & 31;
    const int wv = tid >> 5;
    const int tl = wv / kTileKW;  // 0: the gate, 1: the up
    const int kp = wv % kTileKW;
    const int h = lane >> 4;
    const int t = lane & 15;
    const long long tile = blockIdx.x;
    const bool valid = tile < rows / 16;
    const uint8_t * wt = tl == 0 ? gate[e] : up[e];
    const long long per = (blocks + kTileKW - 1) / kTileKW;
    const long long b0 = kp * per;
    const long long b1 = valid ? (b0 + per < blocks ? b0 + per : blocks) : b0;
    tile_f8 acc = {};
    for (long long b = b0; b < b1; ++b) {
        const typename TD::Blk kb = TD::load(wt + (tile * blocks + b) * TD::kBytes, lane);
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const long long s = b * 8 + sb;
#pragma unroll
            for (int gl = 0; gl < 2; ++gl) {
                const tile_h8 a = TD::frag(lds, kb, sb, gl, h);
                tile_h8 bv = {};
                if (t < 1) {
                    bv = *reinterpret_cast<const tile_h8 *>(xs + s * 32 + h * 16 + gl * 8);
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, bv, acc);
            }
        }
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        red[wv][h * 8 + v][t] = acc[v];
    }
    __syncthreads();
    if (tid < 16) {
        const int m = tid;
        float g = red[0][m][0];
        float u = red[kTileKW][m][0];
#pragma unroll
        for (int i = 1; i < kTileKW; ++i) {
            g += red[i][m][0];
            u += red[kTileKW + i][m][0];
        }
        const long long row = tile * 16 + m;
        if (row < rows) {
            out[slot * rows + row] = __float2half((g / (1.0f + expf(-g))) * u);
        }
    }
}

template <class TD>
bool launch_moe_gu(const uint8_t * const * gate, const uint8_t * const * up, const int * ids, const __half * x,
                   __half * out, const int64_t rows, const int64_t k, const int slots, const int slots_per_x,
                   hipStream_t stream) {
    if (rows % 16 != 0 || k % 256 != 0 || slots <= 0 || slots > kMoeMaxSlots || slots_per_x <= 0) {
        return false;
    }
    gemv_moe_gu_kernel<TD><<<dim3((unsigned) (rows / 16), 1, (unsigned) slots), 256, 0, stream>>>(
        gate, up, ids, x, out, rows, k / 256, slots_per_x);
    return hipGetLastError() == hipSuccess;
}


// The verification's experts grouped (#551): grid.z is the a-th chosen expert
// (act[1 + a], act[0] of them), whose n = counts[e] <= 16 * NC gathered rows
// offs[e] .. offs[e] + n - 1 are the WMMA's B columns, NC tiles of 16 (#555:
// 2 for a 17..32-token block): the expert's weights are read once for all of
// its tokens. Column t reads x row xrows[r0 + t] (a token, for gate / up) or
// r0 + t (a gathered row, for the down projection) and writes row r0 + t. A
// WMMA output column does not depend on the other columns and the k split's
// sums do not depend on n, so each (token, expert) is gemv_moe's /
// gemv_moe_gu's result for that slot bit for bit.
template <class TD, int KW, int NC>
__global__ __launch_bounds__(256, 8) void gemv_moe_rows_kernel(
    const uint8_t * const * __restrict__ exps, const int * __restrict__ act, const int * __restrict__ offs,
    const int * __restrict__ counts, const int * __restrict__ xrows, const __half * __restrict__ x,
    float * __restrict__ y, const long long rows, const long long blocks) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[TD::kLds + 8704];
    if ((int) blockIdx.z >= act[0]) {
        return;  // the whole workgroup: no barrier is skipped
    }
    constexpr int kTiles = 8 / KW;
    const int e = act[1 + blockIdx.z];
    const long long r0 = offs[e];
    const int n = counts[e];
    float (*red)[16][17] = reinterpret_cast<float (*)[16][17]>(lds + TD::kLds);
    const int tid = (int) threadIdx.x;
    TD::init(lds);
    __syncthreads();
    const int lane = tid & 31;
    const int wv = tid >> 5;
    const int tl = wv / KW;
    const int kp = wv % KW;
    const int h = lane >> 4;
    const int t = lane & 15;
    const long long tile = (long long) blockIdx.x * kTiles + tl;
    const bool valid = tile < rows / 16;
    const long long k = blocks * 256;
    const long long per = (blocks + KW - 1) / KW;
    const long long b0 = kp * per;
    const long long b1 = valid ? (b0 + per < blocks ? b0 + per : blocks) : b0;
    const __half * xc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int col = c * 16 + t;
        xc[c] = col < n ? x + (xrows != nullptr ? (long long) xrows[r0 + col] : r0 + col) * k : nullptr;
    }
    const uint8_t * wt = exps[e];
    tile_f8 acc[NC] = {};
    for (long long b = b0; b < b1; ++b) {
        const typename TD::Blk kb = TD::load(wt + (tile * blocks + b) * TD::kBytes, lane);
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const long long s = b * 8 + sb;
#pragma unroll
            for (int gl = 0; gl < 2; ++gl) {
                const tile_h8 a = TD::frag(lds, kb, sb, gl, h);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    tile_h8 bv = {};
                    if (xc[c] != nullptr) {
                        bv = *reinterpret_cast<const tile_h8 *>(xc[c] + s * 32 + h * 16 + gl * 8);
                    }
                    acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, bv, acc[c]);
                }
            }
        }
    }
    // one column tile at a time through the same LDS sums
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int nc = n - c * 16 < 16 ? n - c * 16 : 16;
        if (c > 0) {
            __syncthreads();
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            red[wv][h * 8 + v][t] = acc[c][v];
        }
        __syncthreads();
        for (int idx = tid; idx < kTiles * 16 * nc; idx += blockDim.x) {
            const int tt2 = idx / (16 * nc);
            const int m = (idx / nc) % 16;
            const int tt = idx % nc;
            float sum = red[tt2 * KW][m][tt];
#pragma unroll
            for (int i = 1; i < KW; ++i) {
                sum += red[tt2 * KW + i][m][tt];
            }
            const long long row = ((long long) blockIdx.x * kTiles + tt2) * 16 + m;
            if (row < rows) {
                y[(r0 + c * 16 + tt) * rows + row] = sum;
            }
        }
    }
}

// ... gate, up and SwiGLU, gemv_moe_gu_kernel's arithmetic per column
template <class TD, int NC>
__global__ __launch_bounds__(256, 8) void gemv_moe_rows_gu_kernel(
    const uint8_t * const * __restrict__ gate, const uint8_t * const * __restrict__ up, const int * __restrict__ act,
    const int * __restrict__ offs, const int * __restrict__ counts, const int * __restrict__ xrows,
    const __half * __restrict__ x, __half * __restrict__ out, const long long rows, const long long blocks) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[TD::kLds + 8704];
    if ((int) blockIdx.z >= act[0]) {
        return;
    }
    const int e = act[1 + blockIdx.z];
    const long long r0 = offs[e];
    const int n = counts[e];
    float (*red)[16][17] = reinterpret_cast<float (*)[16][17]>(lds + TD::kLds);
    const int tid = (int) threadIdx.x;
    TD::init(lds);
    __syncthreads();
    const int lane = tid & 31;
    const int wv = tid >> 5;
    const int tl = wv / kTileKW;  // 0: the gate, 1: the up
    const int kp = wv % kTileKW;
    const int h = lane >> 4;
    const int t = lane & 15;
    const long long tile = blockIdx.x;
    const bool valid = tile < rows / 16;
    const long long k = blocks * 256;
    const uint8_t * wt = tl == 0 ? gate[e] : up[e];
    const long long per = (blocks + kTileKW - 1) / kTileKW;
    const long long b0 = kp * per;
    const long long b1 = valid ? (b0 + per < blocks ? b0 + per : blocks) : b0;
    const __half * xc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int col = c * 16 + t;
        xc[c] = col < n ? x + (long long) xrows[r0 + col] * k : nullptr;
    }
    tile_f8 acc[NC] = {};
    for (long long b = b0; b < b1; ++b) {
        const typename TD::Blk kb = TD::load(wt + (tile * blocks + b) * TD::kBytes, lane);
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const long long s = b * 8 + sb;
#pragma unroll
            for (int gl = 0; gl < 2; ++gl) {
                const tile_h8 a = TD::frag(lds, kb, sb, gl, h);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    tile_h8 bv = {};
                    if (xc[c] != nullptr) {
                        bv = *reinterpret_cast<const tile_h8 *>(xc[c] + s * 32 + h * 16 + gl * 8);
                    }
                    acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, bv, acc[c]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int nc = n - c * 16 < 16 ? n - c * 16 : 16;
        if (c > 0) {
            __syncthreads();
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            red[wv][h * 8 + v][t] = acc[c][v];
        }
        __syncthreads();
        for (int idx = tid; idx < 16 * nc; idx += blockDim.x) {
            const int m = idx / nc;
            const int tt = idx % nc;
            float g = red[0][m][tt];
            float u = red[kTileKW][m][tt];
#pragma unroll
            for (int i = 1; i < kTileKW; ++i) {
                g += red[i][m][tt];
                u += red[kTileKW + i][m][tt];
            }
            const long long row = tile * 16 + m;
            if (row < rows) {
                out[(r0 + c * 16 + tt) * rows + row] = __float2half((g / (1.0f + expf(-g))) * u);
            }
        }
    }
}

template <class TD>
bool launch_moe_rows(const uint8_t * const * exps, const int * act, const int * offs, const int * counts,
                     const int * xrows, const __half * x, float * y, const int64_t rows, const int64_t k,
                     const int max_act, const int max_n, hipStream_t stream) {
    if (rows % 16 != 0 || k % 256 != 0 || max_act <= 0 || max_n <= 0 || max_n > 32) {
        return false;
    }
    // the same k split as launch_moe_tile, so the sums are its own
    const auto run = [&](auto kw, auto nc) {
        constexpr int KW = decltype(kw)::value;
        const unsigned grid = (unsigned) ((rows / 16 + 8 / KW - 1) / (8 / KW));
        gemv_moe_rows_kernel<TD, KW, decltype(nc)::value><<<dim3(grid, 1, (unsigned) max_act), 256, 0, stream>>>(
            exps, act, offs, counts, xrows, x, y, rows, k / 256);
    };
    if (k / 256 <= 2) {
        if (max_n > 16) run(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        else run(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    } else {
        if (max_n > 16) run(std::integral_constant<int, kTileKW>{}, std::integral_constant<int, 2>{});
        else run(std::integral_constant<int, kTileKW>{}, std::integral_constant<int, 1>{});
    }
    return hipGetLastError() == hipSuccess;
}

template <class TD>
bool launch_moe_rows_gu(const uint8_t * const * gate, const uint8_t * const * up, const int * act, const int * offs,
                        const int * counts, const int * xrows, const __half * x, __half * out, const int64_t rows,
                        const int64_t k, const int max_act, const int max_n, hipStream_t stream) {
    if (rows % 16 != 0 || k % 256 != 0 || max_act <= 0 || max_n <= 0 || max_n > 32) {
        return false;
    }
    const dim3 grid((unsigned) (rows / 16), 1, (unsigned) max_act);
    if (max_n > 16) {
        gemv_moe_rows_gu_kernel<TD, 2><<<grid, 256, 0, stream>>>(gate, up, act, offs, counts, xrows, x, out, rows,
                                                                 k / 256);
    } else {
        gemv_moe_rows_gu_kernel<TD, 1><<<grid, 256, 0, stream>>>(gate, up, act, offs, counts, xrows, x, out, rows,
                                                                 k / 256);
    }
    return hipGetLastError() == hipSuccess;
}

} // namespace

// Q8_0 / Q4_0 experts (#540: the MoE MTP block's) and Q3_K ones (#541: the
// Q2_K_L's down projections), defined with their kernels below
bool moe_legacy32(bool q8, const uint8_t * const * exps, const int * ids, const __half * x, float * y, int64_t rows,
                  int64_t k, int64_t slots, int64_t slots_per_x, hipStream_t stream);
bool moe_legacy32_gu(bool q8, const uint8_t * const * gate, const uint8_t * const * up, const int * ids,
                     const __half * x, __half * out, int64_t rows, int64_t k, int64_t slots, int64_t slots_per_x,
                     hipStream_t stream);
bool moe_q3k(const uint8_t * const * exps, const int * ids, const __half * x, float * y, int64_t rows, int64_t k,
             int64_t slots, int64_t slots_per_x, hipStream_t stream);

bool gemv_moe_gu(const uint32_t type, const void * const * gate, const void * const * up, const void * ids,
                 const void * x_f16, void * out_f16, const int64_t rows, const int64_t k, const int64_t slots,
                 const int64_t slots_per_x, hipStream_t stream) {
    if (gate == nullptr || up == nullptr || ids == nullptr || x_f16 == nullptr || out_f16 == nullptr ||
        rows <= 0 || k <= 0 || slots <= 0 || slots > kMoeMaxSlots || slots_per_x <= 0) {
        return false;
    }
    const auto * g = reinterpret_cast<const uint8_t * const *>(gate);
    const auto * u = reinterpret_cast<const uint8_t * const *>(up);
    const auto * id = static_cast<const int *>(ids);
    const auto * x = static_cast<const __half *>(x_f16);
    auto * o = static_cast<__half *>(out_f16);
    const auto run = [&](const auto td) {
        return launch_moe_gu<decltype(td)>(g, u, id, x, o, rows, k, (int) slots, (int) slots_per_x, stream);
    };
    switch (type) {
        case 21: return run(qd::TileIq3s{});
        case 18: return run(qd::TileIq3xxs{});
        case 12: return run(qd::TileQ4k{});
        case 23: return run(qd::TileIq4xs{});
        case 17: return run(qd::TileIq2xs{});
        case 16: return run(qd::TileIq2xxs{});
        case 22: return run(qd::TileIq2s{});
        case 10: return run(qd::TileQ2k{});
        case 14: return run(qd::TileQ6k{});
        case 13: return run(qd::TileQ5k{});
        case 8:
            if (rows % 16 == 0) return run(qd::TileQ8{});  // #563
            [[fallthrough]];
        case 2: return moe_legacy32_gu(type == 8, g, u, id, x, o, rows, k, slots, slots_per_x, stream);
        default: return false;
    }
}

bool gemv_moe(const uint32_t type, const void * const * exps, const void * ids,
              const void * x_f16, float * y, const int64_t rows, const int64_t k, const int64_t slots,
              const int64_t slots_per_x, hipStream_t stream) {
    if (exps == nullptr || ids == nullptr || x_f16 == nullptr || y == nullptr ||
        rows <= 0 || k <= 0 || slots <= 0 || slots > kMoeMaxSlots || slots_per_x <= 0) {
        return false;
    }
    const auto * wt = reinterpret_cast<const uint8_t * const *>(exps);
    const auto * id = static_cast<const int *>(ids);
    const auto * x = static_cast<const __half *>(x_f16);
    const auto run = [&](const auto td) {
        return launch_moe_tile<decltype(td)>(wt, id, x, y, rows, k, (int) slots, (int) slots_per_x, stream);
    };
    switch (type) {
        case 21: return run(qd::TileIq3s{});
        case 18: return run(qd::TileIq3xxs{});
        case 12: return run(qd::TileQ4k{});
        case 23: return run(qd::TileIq4xs{});
        case 17: return run(qd::TileIq2xs{});
        case 16: return run(qd::TileIq2xxs{});
        case 22: return run(qd::TileIq2s{});
        case 10: return run(qd::TileQ2k{});
        case 14: return run(qd::TileQ6k{});
        case 13: return run(qd::TileQ5k{});
        case 8:
            if (rows % 16 == 0) return run(qd::TileQ8{});  // #563
            [[fallthrough]];
        case 2: return moe_legacy32(type == 8, wt, id, x, y, rows, k, slots, slots_per_x, stream);
        case 11: return moe_q3k(wt, id, x, y, rows, k, slots, slots_per_x, stream);
        default: return false;
    }
}

bool gemv_moe_rows_type(const uint32_t type) {
    switch (type) {
        case 21: case 18: case 12: case 23: case 17: case 16: case 22: case 10: case 14: case 8: case 13: return true;
        default: return false;
    }
}

bool gemv_moe_rows(const uint32_t type, const void * const * exps, const void * act, const void * offs,
                   const void * counts, const void * xrows, const void * x_f16, float * y, const int64_t rows,
                   const int64_t k, const int64_t max_act, const int64_t max_n, hipStream_t stream) {
    if (exps == nullptr || act == nullptr || offs == nullptr || counts == nullptr || x_f16 == nullptr || y == nullptr ||
        rows <= 0 || k <= 0 || max_act <= 0 || max_act > 65535) {
        return false;
    }
    const auto * wt = reinterpret_cast<const uint8_t * const *>(exps);
    const auto run = [&](const auto td) {
        return launch_moe_rows<decltype(td)>(wt, static_cast<const int *>(act), static_cast<const int *>(offs),
                                             static_cast<const int *>(counts), static_cast<const int *>(xrows),
                                             static_cast<const __half *>(x_f16), y, rows, k, (int) max_act,
                                             (int) max_n, stream);
    };
    switch (type) {
        case 21: return run(qd::TileIq3s{});
        case 18: return run(qd::TileIq3xxs{});
        case 12: return run(qd::TileQ4k{});
        case 23: return run(qd::TileIq4xs{});
        case 17: return run(qd::TileIq2xs{});
        case 16: return run(qd::TileIq2xxs{});
        case 22: return run(qd::TileIq2s{});
        case 10: return run(qd::TileQ2k{});
        case 14: return run(qd::TileQ6k{});
        case 8: return rows % 16 == 0 && run(qd::TileQ8{});
        case 13: return run(qd::TileQ5k{});
        default: return false;
    }
}

bool gemv_moe_rows_gu(const uint32_t type, const void * const * gate, const void * const * up, const void * act,
                      const void * offs, const void * counts, const void * xrows, const void * x_f16, void * out_f16,
                      const int64_t rows, const int64_t k, const int64_t max_act, const int64_t max_n,
                      hipStream_t stream) {
    if (gate == nullptr || up == nullptr || act == nullptr || offs == nullptr || counts == nullptr ||
        xrows == nullptr || x_f16 == nullptr || out_f16 == nullptr || rows <= 0 || k <= 0 || max_act <= 0 ||
        max_act > 65535) {
        return false;
    }
    const auto * g = reinterpret_cast<const uint8_t * const *>(gate);
    const auto * u = reinterpret_cast<const uint8_t * const *>(up);
    const auto run = [&](const auto td) {
        return launch_moe_rows_gu<decltype(td)>(g, u, static_cast<const int *>(act), static_cast<const int *>(offs),
                                                static_cast<const int *>(counts), static_cast<const int *>(xrows),
                                                static_cast<const __half *>(x_f16), static_cast<__half *>(out_f16),
                                                rows, k, (int) max_act, (int) max_n, stream);
    };
    switch (type) {
        case 21: return run(qd::TileIq3s{});
        case 18: return run(qd::TileIq3xxs{});
        case 12: return run(qd::TileQ4k{});
        case 23: return run(qd::TileIq4xs{});
        case 17: return run(qd::TileIq2xs{});
        case 16: return run(qd::TileIq2xxs{});
        case 22: return run(qd::TileIq2s{});
        case 10: return run(qd::TileQ2k{});
        case 14: return run(qd::TileQ6k{});
        case 8: return rows % 16 == 0 && run(qd::TileQ8{});
        case 13: return run(qd::TileQ5k{});
        default: return false;
    }
}

// -------------------------------------------------------------- Q8_0 / Q4_0
//
// The two legacy 32-wide types of the second model (#492): Q4_0 (and Q8_0 whose
// rows are not a multiple of 16; the rest is in tiles, #563) keeps the GGUF
// blocks, so the kernels read the blocks as they are - the
// same shape as IQ1_M's kernel. Q8_0: 34 bytes per 32 weights (d f16 + 32
// int8); Q4_0: 18 bytes (d f16 + 16 bytes of nibbles, the low ones first).
constexpr long long kLegacyRows = 4;

// The k split (#563): one workgroup per 32 rows (a warp per 4 rows walking all
// of k) left a 512-row matrix 16 workgroups on 32 CUs. The 8 warps now take KS
// slices of the sub-blocks of 8 / KS row groups (KS from k alone: 1 up to 32
// sub-blocks, 2 up to 64, else 4), each lane the sub-blocks s = lane mod 32 of
// its slice in increasing order, and the slices are added in order through
// LDS. Every body below (1..4 tokens, the fused gate + up, the MoE slots,
// Q5_K) sums this way, so a token's result is the same in each and decode and
// verification stay bit-identical; KS = 1 is the order of the kernels before.
__host__ __device__ inline int legacy_ks(const long long n_sub) {
    return n_sub <= 32 ? 1 : n_sub <= 64 ? 2 : 4;
}

inline unsigned legacy_grid(const int64_t rows, const int64_t n_sub) {
    const int64_t per = (8 / legacy_ks(n_sub)) * kLegacyRows;
    return (unsigned) ((rows + per - 1) / per);
}

struct LegacySplit {
    int ks;
    long long row0;  // the warp's first row
    long long s0;    // its slice of sub-blocks [s0, s1)
    long long s1;
};

__device__ inline LegacySplit legacy_split(const long long n_sub) {
    const int ks = legacy_ks(n_sub);
    const int warp = (int) threadIdx.x / 32;
    const long long per = (n_sub + ks - 1) / ks;
    const long long s0 = (warp % ks) * per;
    return {ks, ((long long) blockIdx.x * (8 / ks) + warp / ks) * kLegacyRows, s0,
            s0 + per < n_sub ? s0 + per : n_sub};
}

// each (M, row) sum: the warp's lanes, then the slices in order; f(m, row, v)
// stores it (lane-level work done, every warp reaches the barrier)
template <int M, class F>
__device__ inline void legacy_sum(float (&acc)[M][kLegacyRows], const int ks, const long long rows, F f) {
    __shared__ float red[8][M][kLegacyRows];
    const int warp = (int) threadIdx.x / 32;
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int r = 0; r < kLegacyRows; ++r) {
            float v = acc[m][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down(v, off);
            }
            if (threadIdx.x % 32 == 0) {
                red[warp][m][r] = v;
            }
        }
    }
    __syncthreads();
    for (int idx = (int) threadIdx.x; idx < (8 / ks) * M * kLegacyRows; idx += (int) blockDim.x) {
        const int g = idx / (M * (int) kLegacyRows);
        const int m = (idx / (int) kLegacyRows) % M;
        const int r = idx % (int) kLegacyRows;
        float v = red[g * ks][m][r];
        for (int i = 1; i < ks; ++i) {
            v += red[g * ks + i][m][r];
        }
        const long long row = ((long long) blockIdx.x * (8 / ks) + g) * kLegacyRows + r;
        if (row < rows) {
            f(m, row, v);
        }
    }
}

// one 32-weight block's dot with 32 halves of x (Q8_0: d f16 + 32 int8; Q4_0: d f16 + 16 bytes, low nibbles first)
template <bool Q8>
__device__ inline float legacy_part(const uint8_t * __restrict__ b, const __half * __restrict__ xv) {
    float part = 0.0f;
    if (Q8) {
        const auto * q = reinterpret_cast<const int8_t *>(b + 2);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            part = fmaf((float) q[j], __half2float(xv[j]), part);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int q = b[2 + j];
            part = fmaf((float) ((q & 15) - 8), __half2float(xv[j]), part);
            part = fmaf((float) ((q >> 4) - 8), __half2float(xv[16 + j]), part);
        }
    }
    return part;
}

// NT tokens per weight read (#496: a verification): token t's x at x + t * k
// and its y at y + t * rows, each token's sums the one-token kernel's.
template <bool Q8, int NT>
__device__ inline void legacy32_body(const uint8_t * __restrict__ blocks, const __half * __restrict__ x,
                                     float * __restrict__ y, const long long rows, const long long n_sub) {
    const LegacySplit sp = legacy_split(n_sub);
    const int lane = (int) threadIdx.x % 32;
    const long long rlast = rows - 1;
    const long long blk_bytes = Q8 ? 34 : 18;
    const long long k = n_sub * 32;
    float acc[NT][kLegacyRows] = {};
    if (sp.row0 < rows) {
        for (long long s = sp.s0 + lane; s < sp.s1; s += 32) {
#pragma unroll
            for (int r = 0; r < kLegacyRows; ++r) {
                const long long row = sp.row0 + r <= rlast ? sp.row0 + r : rlast;
                const uint8_t * b = blocks + (row * n_sub + s) * blk_bytes;
                const float d = __half2float(*reinterpret_cast<const __half *>(b));
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[t][r] = fmaf(d, legacy_part<Q8>(b, x + t * k + s * 32), acc[t][r]);
                }
            }
        }
    }
    legacy_sum<NT>(acc, sp.ks, rows, [&](const int t, const long long row, const float v) { y[t * rows + row] = v; });
}

template <bool Q8, int NT>
__global__ void gemv_legacy32_kernel(const uint8_t * __restrict__ blocks,
                                     const __half * __restrict__ x, float * __restrict__ y,
                                     const long long rows, const long long n_sub) {
    legacy32_body<Q8, NT>(blocks, x, y, rows, n_sub);
}

// gemv_moe's legacy body (#540): grid.z is the slot, its expert's blocks from
// exps[ids[slot]]; each slot is the one-token kernel, so its sums are
// gemv_q8_0 / gemv_q4_0's bit for bit.
template <bool Q8>
__global__ void gemv_moe_legacy32_kernel(const uint8_t * const * __restrict__ exps, const int * __restrict__ ids,
                                         const __half * __restrict__ x, float * __restrict__ y,
                                         const long long rows, const long long n_sub, const int slots_per_x) {
    const long long slot = blockIdx.z;
    legacy32_body<Q8, 1>(exps[ids[slot]], x + (slot / slots_per_x) * (n_sub * 32), y + slot * rows, rows, n_sub);
}

template <bool Q8, int NT>
bool gemv_legacy32(const void * blocks, const void * x_f16, float * y, const int64_t rows,
                   const int64_t k, hipStream_t stream) {
    if (blocks == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 || k % 256 != 0) {
        return false;
    }
    const int64_t n_sub = k / 32;
    gemv_legacy32_kernel<Q8, NT><<<legacy_grid(rows, n_sub), 256, 0, stream>>>(
        static_cast<const uint8_t *>(blocks), static_cast<const __half *>(x_f16), y, rows, n_sub);
    return hipGetLastError() == hipSuccess;
}

// Two Q8_0 / Q4_0 matrices of the same shape on one x and their SwiGLU (#522:
// the MoE shared expert's gate and up): each summed in gemv_legacy32_kernel's
// order, then f16(silu(g) * u) as swiglu_f16 writes it.
template <bool Q8>
__device__ inline void legacy32_gu_body(const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up,
                                        const __half * __restrict__ x, __half * __restrict__ out,
                                        const long long rows, const long long n_sub) {
    const LegacySplit sp = legacy_split(n_sub);
    const int lane = (int) threadIdx.x % 32;
    const long long rlast = rows - 1;
    const long long blk_bytes = Q8 ? 34 : 18;
    float acc[2][kLegacyRows] = {};
    if (sp.row0 < rows) {
        for (long long s = sp.s0 + lane; s < sp.s1; s += 32) {
            const __half * xv = x + s * 32;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint8_t * blocks = m == 0 ? gate : up;
#pragma unroll
                for (int r = 0; r < kLegacyRows; ++r) {
                    const long long row = sp.row0 + r <= rlast ? sp.row0 + r : rlast;
                    const uint8_t * b = blocks + (row * n_sub + s) * blk_bytes;
                    const float d = __half2float(*reinterpret_cast<const __half *>(b));
                    acc[m][r] = fmaf(d, legacy_part<Q8>(b, xv), acc[m][r]);
                }
            }
        }
    }
    // the gate and the up of a row land on different threads: through LDS
    __shared__ float gu[2][8 * kLegacyRows];
    legacy_sum<2>(acc, sp.ks, rows, [&](const int m, const long long row, const float v) {
        gu[m][row - (long long) blockIdx.x * (8 / sp.ks) * kLegacyRows] = v;
    });
    __syncthreads();
    const int n = (8 / sp.ks) * (int) kLegacyRows;
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) {
        const long long row = (long long) blockIdx.x * n + i;
        if (row < rows) {
            const float g = gu[0][i];
            const float u = gu[1][i];
            out[row] = __float2half((g / (1.0f + expf(-g))) * u);
        }
    }
}

template <bool Q8>
__global__ void gemv_legacy32_gu_kernel(const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up,
                                        const __half * __restrict__ x, __half * __restrict__ out,
                                        const long long rows, const long long n_sub) {
    legacy32_gu_body<Q8>(gate, up, x, out, rows, n_sub);
}

// gemv_moe_gu's legacy body (#540): the slot's expert from gate / up[ids[slot]]
template <bool Q8>
__global__ void gemv_moe_legacy32_gu_kernel(const uint8_t * const * __restrict__ gate,
                                            const uint8_t * const * __restrict__ up, const int * __restrict__ ids,
                                            const __half * __restrict__ x, __half * __restrict__ out,
                                            const long long rows, const long long n_sub, const int slots_per_x) {
    const long long slot = blockIdx.z;
    const int e = ids[slot];
    legacy32_gu_body<Q8>(gate[e], up[e], x + (slot / slots_per_x) * (n_sub * 32), out + slot * rows, rows, n_sub);
}

bool gemv_legacy_gu(const uint32_t type, const void * gate, const void * up, const void * x_f16, void * out_f16,
                    const int64_t rows, const int64_t k, hipStream_t stream) {
    if (gate == nullptr || up == nullptr || x_f16 == nullptr || out_f16 == nullptr || rows <= 0 || k <= 0 ||
        k % 256 != 0 || (type != 8 && type != 2)) {
        return false;
    }
    const int64_t n_sub = k / 32;
    const auto * g = static_cast<const uint8_t *>(gate);
    const auto * u = static_cast<const uint8_t *>(up);
    const auto * x = static_cast<const __half *>(x_f16);
    auto * o = static_cast<__half *>(out_f16);
    if (type == 8) {
        gemv_legacy32_gu_kernel<true><<<legacy_grid(rows, n_sub), 256, 0, stream>>>(g, u, x, o, rows, n_sub);
    } else {
        gemv_legacy32_gu_kernel<false><<<legacy_grid(rows, n_sub), 256, 0, stream>>>(g, u, x, o, rows, n_sub);
    }
    return hipGetLastError() == hipSuccess;
}

bool moe_legacy32(const bool q8, const uint8_t * const * exps, const int * ids, const __half * x, float * y,
                  const int64_t rows, const int64_t k, const int64_t slots, const int64_t slots_per_x,
                  hipStream_t stream) {
    if (k % 256 != 0) {
        return false;
    }
    const int64_t n_sub = k / 32;
    const dim3 grid(legacy_grid(rows, n_sub), 1, (unsigned) slots);
    if (q8) {
        gemv_moe_legacy32_kernel<true><<<grid, 256, 0, stream>>>(exps, ids, x, y, rows, n_sub, (int) slots_per_x);
    } else {
        gemv_moe_legacy32_kernel<false><<<grid, 256, 0, stream>>>(exps, ids, x, y, rows, n_sub, (int) slots_per_x);
    }
    return hipGetLastError() == hipSuccess;
}

bool moe_legacy32_gu(const bool q8, const uint8_t * const * gate, const uint8_t * const * up, const int * ids,
                     const __half * x, __half * out, const int64_t rows, const int64_t k, const int64_t slots,
                     const int64_t slots_per_x, hipStream_t stream) {
    if (k % 256 != 0) {
        return false;
    }
    const int64_t n_sub = k / 32;
    const dim3 grid(legacy_grid(rows, n_sub), 1, (unsigned) slots);
    if (q8) {
        gemv_moe_legacy32_gu_kernel<true><<<grid, 256, 0, stream>>>(gate, up, ids, x, out, rows, n_sub,
                                                                    (int) slots_per_x);
    } else {
        gemv_moe_legacy32_gu_kernel<false><<<grid, 256, 0, stream>>>(gate, up, ids, x, out, rows, n_sub,
                                                                     (int) slots_per_x);
    }
    return hipGetLastError() == hipSuccess;
}

bool gemv_q8_0(const void * blocks, const void * x_f16, float * y, const int64_t rows, const int64_t k,
               hipStream_t stream) {
    if (rows % 16 == 0) {
        return launch_tiles<qd::TileQ8, 1>(blocks, x_f16, y, rows, k, stream);  // #563
    }
    return gemv_legacy32<true, 1>(blocks, x_f16, y, rows, k, stream);
}

bool gemv_q4_0(const void * blocks, const void * x_f16, float * y, const int64_t rows, const int64_t k,
               hipStream_t stream) {
    return gemv_legacy32<false, 1>(blocks, x_f16, y, rows, k, stream);
}

bool gemv_legacy_n(const uint32_t type, const void * blocks, const void * x_f16, float * y,
                   const int64_t rows, const int64_t k, const int nt, hipStream_t stream) {
    const auto run = [&](const auto q8) {
        constexpr bool Q8 = decltype(q8)::value;
        switch (nt) {
            case 2: return gemv_legacy32<Q8, 2>(blocks, x_f16, y, rows, k, stream);
            case 3: return gemv_legacy32<Q8, 3>(blocks, x_f16, y, rows, k, stream);
            case 4: return gemv_legacy32<Q8, 4>(blocks, x_f16, y, rows, k, stream);
            default: return false;
        }
    };
    switch (type) {
        case 8: return run(std::true_type{});
        case 2: return run(std::false_type{});
        case 13: return gemv_q5k_n(blocks, x_f16, y, rows, k, nt, stream);
        default: return false;
    }
}


// -------------------------------------------------------------- Q5_K
//
// 176-byte blocks (d, dmin, 12 scale bytes, 32 qh bytes, 128 qs bytes) read
// from the GGUF layout (#492, like the legacy 32-wide ones): the fifth bit of
// each weight comes from qh and the 6-bit scales from get_scale_min_k4.
template <int NT>
__global__ void gemv_q5k_kernel(const uint8_t * __restrict__ blocks,
                                const __half * __restrict__ x, float * __restrict__ y,
                                const long long rows, const long long n_sub) {
    // the k split of the legacy bodies (#563)
    const LegacySplit sp = legacy_split(n_sub);
    const long long k = n_sub * 32;
    const int lane = (int) threadIdx.x % 32;
    const long long rlast = rows - 1;
    const long long nblk = n_sub / 8;  // 256-weight blocks per row
    float acc[NT][kLegacyRows] = {};
    if (sp.row0 < rows) {
        for (long long s = sp.s0 + lane; s < sp.s1; s += 32) {
            const long long blk = s / 8;   // the 256-weight block
            const int ib = (int) (s % 8);  // the sub-block in it
            float xsum[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const __half * xv = x + t * k + s * 32;
                xsum[t] = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    xsum[t] += __half2float(xv[j]);
                }
            }
            // the sub-block's 64-weight group and nibble half
            const int grp = ib / 2;
            const bool high = (ib % 2) != 0;
#pragma unroll
            for (int r = 0; r < kLegacyRows; ++r) {
                const long long row = sp.row0 + r <= rlast ? sp.row0 + r : rlast;
                const uint8_t * b = blocks + (row * nblk + blk) * 176;
                const float d = __half2float(*reinterpret_cast<const __half *>(b));
                const float dmin = __half2float(*reinterpret_cast<const __half *>(b + 2));
                uint8_t sc = 0;
                uint8_t mn = 0;
                qd::scale_min_k4(ib, b + 4, sc, mn);
                const float dl = d * (float) sc;
                const float ml = dmin * (float) mn;
                const uint8_t * qs = b + 48 + grp * 32;
                const int bit = 2 * grp + (high ? 1 : 0);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const __half * xv = x + t * k + s * 32;
                    float part = 0.0f;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const int q = (high ? (qs[j] >> 4) : (qs[j] & 15)) + (((b[16 + j] >> bit) & 1) ? 16 : 0);
                        part = fmaf((float) q, __half2float(xv[j]), part);
                    }
                    acc[t][r] = fmaf(dl, part, fmaf(-ml, xsum[t], acc[t][r]));
                }
            }
        }
    }
    legacy_sum<NT>(acc, sp.ks, rows, [&](const int t, const long long row, const float v) { y[t * rows + row] = v; });
}

bool gemv_q5k(const void * blocks, const void * x_f16, float * y, const int64_t rows,
              const int64_t k, hipStream_t stream) {
    if (blocks == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 ||
        k % 256 != 0) {
        return false;
    }
    if (rows % 16 == 0) {
        return launch_tiles<qd::TileQ5k, 1>(blocks, x_f16, y, rows, k, stream);  // #563
    }
    return gemv_q5k_n(blocks, x_f16, y, rows, k, 1, stream);
}

bool gemv_q5k_n(const void * blocks, const void * x_f16, float * y, const int64_t rows,
                const int64_t k, const int nt, hipStream_t stream) {
    if (blocks == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 ||
        k % 256 != 0 || nt < 1 || nt > 4) {
        return false;
    }
    const int64_t n_sub = k / 32;
    const unsigned grid = legacy_grid(rows, n_sub);
    const auto * b = static_cast<const uint8_t *>(blocks);
    const auto * x = static_cast<const __half *>(x_f16);
    switch (nt) {
        case 1: gemv_q5k_kernel<1><<<grid, 256, 0, stream>>>(b, x, y, rows, n_sub); break;
        case 2: gemv_q5k_kernel<2><<<grid, 256, 0, stream>>>(b, x, y, rows, n_sub); break;
        case 3: gemv_q5k_kernel<3><<<grid, 256, 0, stream>>>(b, x, y, rows, n_sub); break;
        default: gemv_q5k_kernel<4><<<grid, 256, 0, stream>>>(b, x, y, rows, n_sub); break;
    }
    return hipGetLastError() == hipSuccess;
}


// -------------------------------------------------------------- Q3_K
//
// 110-byte blocks (32 hmask bytes, 64 qs bytes, 12 scale bytes, d) read from
// the GGUF layout (#541: the Q2_K_L's down experts, which mostly sit in pinned
// host memory, #512). A warp takes a row's blocks one at a time and lane
// (hb, l) = (lane / 16, lane % 16) the bytes qs[hb * 32 + l], qs[hb * 32 + 16 +
// l], hmask[l], hmask[16 + l]: the 32 lanes read the block's bytes back to
// back, one PCIe read per block instead of one per byte. Each qs byte holds the
// four 2-bit planes j, so a lane has weights hb * 128 + j * 32 + h * 16 + l
// (h = 0, 1): ((q >> 2j) & 3) - 4, plus 4 when hmask bit hb * 4 + j is set,
// times d * (scale[hb * 8 + 2j + h] - 32).
__device__ inline void q3k_body(const uint8_t * __restrict__ blocks, const __half * __restrict__ x,
                                float * __restrict__ y, const long long rows, const long long nblk) {
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const int hb = lane >> 4;
    const int l = lane & 15;
    const long long row0 = ((long long) blockIdx.x * (blockDim.x / 32) + warp) * kLegacyRows;
    for (int r = 0; r < kLegacyRows && row0 + r < rows; ++r) {
        const long long row = row0 + r;
        float acc = 0.0f;
        for (long long bi = 0; bi < nblk; ++bi) {
            const uint8_t * b = blocks + (row * nblk + bi) * 110;
            const __half * xb = x + bi * 256 + hb * 128 + l;
            const float d = __half2float(*reinterpret_cast<const __half *>(b + 108));
            const int q0 = b[32 + hb * 32 + l];
            const int q1 = b[32 + hb * 32 + 16 + l];
            const int m0 = b[l];
            const int m1 = b[16 + l];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int bit = hb * 4 + j;
                const int v0 = ((q0 >> (2 * j)) & 3) - ((m0 >> bit) & 1 ? 0 : 4);
                const int v1 = ((q1 >> (2 * j)) & 3) - ((m1 >> bit) & 1 ? 0 : 4);
                const float s0 = (float) ((int) qd::q3k_scale(b + 96, hb * 8 + 2 * j) - 32);
                const float s1 = (float) ((int) qd::q3k_scale(b + 96, hb * 8 + 2 * j + 1) - 32);
                acc = fmaf(d * s0, (float) v0 * __half2float(xb[j * 32]), acc);
                acc = fmaf(d * s1, (float) v1 * __half2float(xb[j * 32 + 16]), acc);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down(acc, off);
        }
        if (lane == 0) {
            y[row] = acc;
        }
    }
}

__global__ void gemv_q3k_kernel(const uint8_t * __restrict__ blocks, const __half * __restrict__ x,
                                float * __restrict__ y, const long long rows, const long long nblk) {
    q3k_body(blocks, x, y, rows, nblk);
}

// gemv_moe's Q3_K body (#541): grid.z is the slot, as gemv_moe_legacy32_kernel
__global__ void gemv_moe_q3k_kernel(const uint8_t * const * __restrict__ exps, const int * __restrict__ ids,
                                    const __half * __restrict__ x, float * __restrict__ y, const long long rows,
                                    const long long nblk, const int slots_per_x) {
    const long long slot = blockIdx.z;
    q3k_body(exps[ids[slot]], x + (slot / slots_per_x) * (nblk * 256), y + slot * rows, rows, nblk);
}

bool gemv_q3k(const void * blocks, const void * x_f16, float * y, const int64_t rows, const int64_t k,
              hipStream_t stream) {
    if (blocks == nullptr || x_f16 == nullptr || y == nullptr || rows <= 0 || k <= 0 || k % 256 != 0) {
        return false;
    }
    const dim3 grid((unsigned) ((rows + 8 * kLegacyRows - 1) / (8 * kLegacyRows)));
    gemv_q3k_kernel<<<grid, 256, 0, stream>>>(static_cast<const uint8_t *>(blocks),
                                              static_cast<const __half *>(x_f16), y, rows, k / 256);
    return hipGetLastError() == hipSuccess;
}

bool moe_q3k(const uint8_t * const * exps, const int * ids, const __half * x, float * y, const int64_t rows,
             const int64_t k, const int64_t slots, const int64_t slots_per_x, hipStream_t stream) {
    if (k % 256 != 0) {
        return false;
    }
    const dim3 grid((unsigned) ((rows + 8 * kLegacyRows - 1) / (8 * kLegacyRows)), 1, (unsigned) slots);
    gemv_moe_q3k_kernel<<<grid, 256, 0, stream>>>(exps, ids, x, y, rows, k / 256, (int) slots_per_x);
    return hipGetLastError() == hipSuccess;
}

} // namespace omph::kernels
