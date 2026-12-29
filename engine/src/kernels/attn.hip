// Attention block kernels: the fused prep (Q/gate split, QK-norm, partial NeoX
// RoPE, Hadamard rotation, quantized KV writer) and the GQA-grouped flash
// attention over either cache (PLAN.md §10.4, §13).
#include "kernels/attn.hh"
#include "kernels/qsa.hh"
#include "kernels/shapes.hh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace omph::kernels {

// OMPH_TEST_FA_ABL: the prefill attention's phases ablated for the profile
// (#191, #422): diagnostic only, wrong results, valid timings. Bits: 1 K
// staging, 2 V staging, 4 K q^T, 8 softmax (mask + max + exp2 + sum + P),
// 16 V^T P, 32 O rescale, 64 the K staging's loads/dequant only (its stores
// stay), 128 K from the f16 ring for every position (the f16-K-cache probe).
// attention_set_ablation() sets it; the launcher
// passes it down as a kernel argument.
int g_fa_abl = 0;

namespace {

constexpr long long kKvBlock = 32;  // quantized KV block along head_dim (PLAN.md §13)

} // namespace

// ------------------------------------------------------- fused attention prep

namespace {

constexpr int kPrepHd = kHeadDim;  // head_dim: one thread per dimension, 8 waves = 8 quant blocks

// Block-wide sum over the 256 threads (8 wave32s).
__device__ inline float prep_block_sum(float v, float * red) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    if ((threadIdx.x & 31) == 0) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < kPrepHd / 32; ++i) {
        t += red[i];
    }
    __syncthreads();
    return t;
}

// RoPE positions of one token: t, h, w (equal for text), and whether they
// are the interleaved M-RoPE's (#160).
struct RopePos {
    long long t, h, w;
    bool mrope;
};

// NeoX RoPE on the first n_rot dimensions of a head held one value per thread.
__device__ inline float prep_rope(const float x, float * buf, const RopePos rp, const int * sections,
                                  const int n_rot, const float freq_base) {
    const int d = (int) threadIdx.x;
    buf[d] = x;
    __syncthreads();
    float y = x;
    const int half = n_rot / 2;
    if (d < n_rot) {
        const int i = d < half ? d : d - half;
        long long pos = rp.t;
        if (rp.mrope) {  // llama.cpp's IMROPE sector rule; the 4th section is unused
            pos = (i % 3 == 1 && i < 3 * sections[1])   ? rp.h
                  : (i % 3 == 2 && i < 3 * sections[2]) ? rp.w
                  : (i % 3 == 0 && i < 3 * sections[0]) ? rp.t
                                                        : 0;
        }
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

// Orthonormal fast Walsh-Hadamard over the 256 values of a head.
__device__ inline float prep_hadamard(const float x, float * buf) {
    const int d = (int) threadIdx.x;
    buf[d] = x;
    __syncthreads();
    for (int len = 1; len < kPrepHd; len <<= 1) {
        if (d < kPrepHd / 2) {
            const int a = (d / len) * 2 * len + (d % len);
            const int b = a + len;
            const float u = buf[a];
            const float v = buf[b];
            buf[a] = u + v;
            buf[b] = u - v;
        }
        __syncthreads();
    }
    const float y = buf[d] * rsqrtf((float) kPrepHd);
    __syncthreads();
    return y;
}

// grid: (tokens, nh + 2 * nkv); 256 threads. Workgroup y < nh: query head
// (split q / gate, RMSNorm, RoPE, rotation); < nh + nkv: key head (RMSNorm,
// RoPE, rotation, written back and, with a quantized cache, quantized into
// it); else value head (rotation, written back, quantized). Each wave is one
// 32-element quantization block, so the block max is a wave reduction. The
// arithmetic is that of the separate kernels it replaced (split_qg, rms_norm,
// rope_neox, a Hadamard kernel and the KV quantizer, #79).
__global__ __launch_bounds__(kPrepHd) void attn_prep_kernel(const AttnPrep a) {
    __shared__ float buf[kPrepHd];
    __shared__ float red[kPrepHd / 32];
    const long long t = blockIdx.x;
    const long long role = blockIdx.y;
    const int d = (int) threadIdx.x;
    const long long pos = a.pos0 + t;
    RopePos rp{pos + a.rope_delta, pos + a.rope_delta, pos + a.rope_delta, false};
    if (a.mpos != nullptr) {
        rp = {a.mpos[3 * t], a.mpos[3 * t + 1], a.mpos[3 * t + 2], true};
    }
    if (role < a.nh) {
        if (a.skip_q) {
            return;
        }
        const long long h = role;
        const float * src = a.qg + (t * a.nh + h) * 2 * kPrepHd;
        a.gate[(t * a.nh + h) * kPrepHd + d] = src[kPrepHd + d];
        float x = src[d];
        const float inv = 1.0f / sqrtf(prep_block_sum(x * x, red) / (float) kPrepHd + a.eps);
        x = x * inv * a.q_norm[d] * 1.0f;
        x = prep_rope(x, buf, rp, a.sections, a.n_rot, a.freq_base);
        if (a.rotate) {
            x = prep_hadamard(x, buf);
        }
        a.q[(t * a.nh + h) * kPrepHd + d] = x;
        return;
    }
    const bool is_k = role < a.nh + a.nkv;
    const long long h = is_k ? role - a.nh : role - a.nh - a.nkv;
    float * row = (is_k ? a.k : a.v) + (t * a.nkv + h) * kPrepHd;
    float x = row[d];
    if (is_k) {
        const float inv = 1.0f / sqrtf(prep_block_sum(x * x, red) / (float) kPrepHd + a.eps);
        x = x * inv * a.k_norm[d] * 1.0f;
        x = prep_rope(x, buf, rp, a.sections, a.n_rot, a.freq_base);
    }
    if (a.rotate) {
        x = prep_hadamard(x, buf);
    }
    row[d] = x;
    if (a.k_q8 == nullptr) {
        return;  // f32 cache: the caller copies the rows
    }
    // #409 step 3: a row at or beyond kv_split goes to the staged buffer, at
    // this call's token index, instead of the cache's position.
    const bool staged = a.kv_split > 0 && pos >= a.kv_split;
    uint8_t * kq8 = staged ? a.kst_q8 : a.k_q8;
    __half * ksc = staged ? a.kst_scales : a.k_scales;
    uint8_t * vq4 = staged ? a.vst_q4 : a.v_q4;
    __half * vsc = staged ? a.vst_scales : a.v_scales;
    const long long rpos = staged ? t : pos;
    const long long dst = (rpos * a.nkv + h) * kPrepHd;               // element offset
    const long long sdst = (rpos * a.nkv + h) * (kPrepHd / kKvBlock);  // scale offset
    const int b = d / (int) kKvBlock;
    const int lane = d & 31;
    if (a.k16 != nullptr && pos + a.ring >= a.pos0 + a.tokens) {  // FP16 ring (#48, #161)
        const long long slot = (pos % a.ring) * a.nkv + h;
        (is_k ? a.k16 : a.v16)[slot * kPrepHd + d] = __float2half(x);
    }
    float amax = fabsf(x);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, s));
    }
    if (is_k && !a.k_q4) {
        const float sc = amax / 127.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        if (lane == 0) {
            ksc[sdst + b] = __float2half(sc);
        }
        const int q = (int) rintf(x * inv);
        kq8[dst + d] = (uint8_t) (int8_t) (q > 127 ? 127 : (q < -127 ? -127 : q));
    } else {
        const float vsc_v = amax / 7.0f;
        const float vinv = amax > 0.0f ? 7.0f / amax : 0.0f;
        if (lane == 0) {
            (is_k ? ksc : vsc)[sdst + b] = __float2half(vsc_v);
        }
        const float x_hi = __shfl(x, (lane + 16) & 31);  // value lane + 16 of the block
        if (lane < (int) kKvBlock / 2) {
            const int q0 = (int) rintf(x * vinv);
            const int q1 = (int) rintf(x_hi * vinv);
            const int c0 = q0 > 7 ? 7 : (q0 < -8 ? -8 : q0);
            const int c1 = q1 > 7 ? 7 : (q1 < -8 ? -8 : q1);
            (is_k ? kq8 : vq4)[dst / 2 + b * (kKvBlock / 2) + lane] =
                (uint8_t) (((c0 + 8) & 0xF) | (((c1 + 8) & 0xF) << 4));
        }
    }
}

} // namespace

bool attn_prep(const AttnPrep & a, hipStream_t stream) {
    if (a.qg == nullptr || a.q == nullptr || a.gate == nullptr || a.k == nullptr ||
        a.v == nullptr || a.q_norm == nullptr || a.k_norm == nullptr || a.tokens <= 0 ||
        a.hd != kPrepHd || a.nh <= 0 || a.nkv <= 0 || a.n_rot <= 0 || a.n_rot % 2 != 0 ||
        a.n_rot > a.hd || (a.k_q8 != nullptr && (a.k_scales == nullptr || a.v_q4 == nullptr ||
                                                 a.v_scales == nullptr)) ||
        (a.k16 == nullptr) != (a.v16 == nullptr) || (a.k16 != nullptr && a.ring <= 0)) {
        return false;
    }
    const dim3 grid((unsigned) a.tokens, (unsigned) (a.nh + 2 * a.nkv));
    attn_prep_kernel<<<grid, kPrepHd, 0, stream>>>(a);
    return hipGetLastError() == hipSuccess;
}

// ------------------------------------------------- GQA-grouped flash attention

namespace {

constexpr int kGqaHd = kHeadDim;  // head_dim: one thread per dimension
constexpr int kGqaKb = 16;      // keys per block: 256 threads = 16 keys x 16 chunks
// kGqaGroup (query heads per KV head, 24 / 4) comes from kernels/shapes.hh: the
// model loader checks the metadata against it.
constexpr int kGqaTargetWgs = 128;  // split the keys until a launch has this many
constexpr int kGqaMaxSplits = 256;  // the merge kernel's LDS
constexpr int64_t kDecTargetSplits = 128;  // key chunks at the context capacity (#136, #169)
constexpr int64_t kDecMinChunk = 32;       // keys per chunk at least (one WMMA key tile)

struct KvArgs {
    const float * k_f32;
    const float * v_f32;
    const uint8_t * k_q8;
    const __half * k_scales;
    const uint8_t * v_q4;
    const __half * v_scales;
    const __half * k16;
    const __half * v16;
    long long window;  // a query reads its last `window` keys from the ring
    long long ring;    // the ring's slots
    bool k_q4;
    long long kbase;  // cache position of the quantized buffers' row 0 (#409)
    const unsigned long long * qsa;  // QSA block bitmap per query (#573)
    long long qsa_stride;
    const unsigned long long * qsa_union;  // per prefill workgroup: the OR of its queries' rows (#578)
};

// Is key `pos` selected for the call's query `t`? (dense when qsa is null)
__device__ inline bool qsa_sel(const KvArgs & kv, const long long t, const long long pos) {
    if (kv.qsa == nullptr) {
        return true;
    }
    const long long b = pos >> 2;  // a QSA block is `compress_ratio` = 4 positions
    return (kv.qsa[t * kv.qsa_stride + (b >> 6)] >> (b & 63)) & 1ull;
}

// The first 32-key tile from `kt` on with a selected block (#578): 8 blocks, one
// byte of the workgroup's union row. A tile no query selects would only add
// zero weights, so skipping it leaves every bit of the result as it was.
__device__ inline long long fa_next_tile(const unsigned long long * un, long long kt, const long long n_tiles) {
    while (kt < n_tiles) {
        const unsigned long long w = un[kt >> 3] >> ((kt & 7) * 8);
        if (w != 0) {
            const long long at = kt + (__ffsll((long long) w) - 1) / 8;
            return at < n_tiles ? at : n_tiles;
        }
        kt = (kt | 7) + 1;
    }
    return n_tiles;
}

// Dimensions [16c, 16c + 16) of the K row of position p for KV head kvh, as one
// 16-byte load for Q8 (dequantized; from position wstart on: the exact copy in
// the FP16 ring).
template <bool Q8, int ABL = 0>
__device__ inline void gqa_load_k16(const KvArgs & kv, const long long p, const long long kvh,
                                    const long long nkv, const int c, const long long wstart,
                                    float * k) {
    const long long row = (p - kv.kbase) * nkv + kvh;
    if constexpr (Q8) {
        if constexpr ((ABL & 128) != 0) {
            // OMPH_TEST_FA_ABL=128: read K as f16 for *every* position (#191's
            // f16-cache probe): the ring's data at the wrong positions, right
            // instructions. The timing is what an f16 K cache would buy.
            if (kv.k16 != nullptr) {
                const __half * src = kv.k16 + ((p % kv.ring) * nkv + kvh) * kGqaHd + c * 16;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    k[i] = __half2float(src[i]);
                }
                return;
            }
        }
        if (kv.k16 != nullptr && p >= wstart) {
            const uint4 * src = reinterpret_cast<const uint4 *>(
                kv.k16 + ((p % kv.ring) * nkv + kvh) * kGqaHd + c * 16);
            uint4 h[2] = {src[0], src[1]};
            const __half * hv = reinterpret_cast<const __half *>(h);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                k[i] = __half2float(hv[i]);
            }
            return;
        }
        const float sc = __half2float(kv.k_scales[row * (kGqaHd / kKvBlock) + c / 2]);
        if (kv.k_q4) {
            // V's Q4 format: byte j of the block holds element j (low nibble) and
            // j + 16 (high); chunk c is the low or high half of block c / 2.
            const uint4 b4 = *reinterpret_cast<const uint4 *>(kv.k_q8 + row * (kGqaHd / 2) +
                                                              (c / 2) * (kKvBlock / 2));
            const uint8_t * bv4 = reinterpret_cast<const uint8_t *>(&b4);
            const int sh = (c & 1) ? 4 : 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                k[i] = (float) ((int) ((bv4[i] >> sh) & 0xF) - 8) * sc;
            }
            return;
        }
        const uint4 b = *reinterpret_cast<const uint4 *>(kv.k_q8 + row * kGqaHd + c * 16);
        const int8_t * bv = reinterpret_cast<const int8_t *>(&b);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            k[i] = (float) bv[i] * sc;
        }
    } else {
        const float4 * src = reinterpret_cast<const float4 *>(kv.k_f32 + row * kGqaHd + c * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = src[i];
            k[4 * i] = f.x;
            k[4 * i + 1] = f.y;
            k[4 * i + 2] = f.z;
            k[4 * i + 3] = f.w;
        }
    }
}

// Dimensions [16c, 16c + 16) of the V row of position p (dequantized; from
// position wstart on: the exact copy in the FP16 ring).
template <bool Q8>
__device__ inline void gqa_load_v16(const KvArgs & kv, const long long p, const long long kvh,
                                    const long long nkv, const int c, const long long wstart,
                                    float * v) {
    const long long row = (p - kv.kbase) * nkv + kvh;
    if constexpr (Q8) {
        if (kv.v16 != nullptr && p >= wstart) {
            const uint4 * src = reinterpret_cast<const uint4 *>(
                kv.v16 + ((p % kv.ring) * nkv + kvh) * kGqaHd + c * 16);
            uint4 h[2] = {src[0], src[1]};
            const __half * hv = reinterpret_cast<const __half *>(h);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                v[i] = __half2float(hv[i]);
            }
            return;
        }
        // byte j of block b holds dims 32b + j (low nibble) and 32b + 16 + j (high)
        const float sc = __half2float(kv.v_scales[row * (kGqaHd / kKvBlock) + c / 2]);
        const uint4 b4 = *reinterpret_cast<const uint4 *>(kv.v_q4 + row * (kGqaHd / 2) +
                                                          (c / 2) * (kKvBlock / 2));
        const uint8_t * bv4 = reinterpret_cast<const uint8_t *>(&b4);
        const int sh = (c & 1) ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = (float) ((int) ((bv4[i] >> sh) & 0xF) - 8) * sc;
        }
    } else {
        const float4 * src = reinterpret_cast<const float4 *>(kv.v_f32 + row * kGqaHd + c * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = src[i];
            v[4 * i] = f.x;
            v[4 * i + 1] = f.y;
            v[4 * i + 2] = f.z;
            v[4 * i + 3] = f.w;
        }
    }
}

// xor-shuffles within the 16 lanes of a row through DPP (row_xmask): the
// ds_bpermute of __shfl_xor serialized the softmax on LDS round trips (#97).
template <int Mask>
__device__ inline float row_xor(const float x) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x160 | Mask, 0xF, 0xF,
                                                   false));
}
__device__ inline float row_max16(float x) {
    x = fmaxf(x, row_xor<1>(x));
    x = fmaxf(x, row_xor<2>(x));
    x = fmaxf(x, row_xor<4>(x));
    return fmaxf(x, row_xor<8>(x));
}
__device__ inline float row_sum16(float x) {
    x += row_xor<1>(x);
    x += row_xor<2>(x);
    x += row_xor<4>(x);
    return x + row_xor<8>(x);
}

// The value of lane l ^ 16 (the other half of the wave), through v_permlanex16.
__device__ inline float half_xor(const float x) {
    const int v = __float_as_int(x);
    return __int_as_float(__builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false));
}

// grid: (query tiles of TQ tokens, nkv, splits); 256 threads. Row r of the tile
// is query token t0 + r / G, query head kvh * G + r % G; the row count is a
// compile-time constant so the accumulators stay in registers (TQ = 1 for a
// decode step, 4 for a prefill chunk). Rows past the last token are computed on
// zero queries and not stored. Writes one partial (m, l, acc) per (token, head,
// split) to `work`.
template <bool Q8, int TQ, int G = kGqaGroup>
__global__ __launch_bounds__(kGqaHd) void attention_gqa_kernel(
    const float * __restrict__ q, const KvArgs kv, float * __restrict__ work,
    const long long tokens, const long long seq, const int nh, const int nkv,
    const float scale, const int splits, const long long blocks_per_split, const bool per_query,
    const int split0) {
    constexpr int kRows = TQ * G;
    // Q rows in 16-dimension chunks padded to 20 floats: 16-byte aligned, so a
    // chunk is four ds_read_b128, and the 16 lanes of a key (different chunks)
    // land on disjoint banks (it was 17: sixteen 4-byte reads, #97 / #136).
    constexpr int kQc = 20;
    __shared__ float qs[kRows][16 * kQc];
    __shared__ float sc[kRows][kGqaKb];
    __shared__ float corr[kRows];
    __shared__ float vs[kGqaKb][kGqaHd];  // the block's V, staged by 16-byte loads (#136)
    __shared__ float vs_q8[TQ][kGqaHd];   // the window-edge keys' Q8 V (#161)

    const int d = (int) threadIdx.x;
    const long long t0 = (long long) blockIdx.x * TQ;
    const int kvh = (int) blockIdx.y;
    const int split = split0 + (int) blockIdx.z;  // global index of this split (#409)
    const int nt = (int) (tokens - t0 < TQ ? tokens - t0 : TQ);
    const int R = nt * G;
    const long long qpos0 = seq - tokens + t0;  // cache position of the tile's first query
    // The FP16 window per query (#161): token t of the tile reads keys from
    // w_lo + t on from the ring, so the keys w_lo .. w_hi - 1 (fewer than nt)
    // are FP16 for its earlier tokens and Q8 for its later ones, exactly as
    // each token's own decode step reads them. A chunk longer than the ring
    // allows shares one window, ending at seq.
    const long long w_lo = per_query ? qpos0 - kv.window + 1 : seq - kv.window;
    const long long w_hi = per_query ? qpos0 + nt - kv.window : seq - kv.window;

    for (int r = 0; r < kRows; ++r) {
        const long long h = (long long) kvh * G + r % G;
        // scores in log2 units: exp2 in the softmax and the merge (#136)
        qs[r][(d / 16) * kQc + d % 16] =
            r < R ? q[((t0 + r / G) * nh + h) * kGqaHd + d] * (scale * 1.44269504088896341f)
                  : 0.0f;
    }

    // Keys up to the tile's last query; this split's share of their blocks.
    const long long n_keys = qpos0 + nt;
    const long long kb_total = (n_keys + kGqaKb - 1) / kGqaKb;
    const long long kb0 = (long long) split * blocks_per_split;
    const long long kb1 = kb0 + blocks_per_split < kb_total ? kb0 + blocks_per_split : kb_total;

    float acc[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        acc[r] = 0.0f;
    }
    // The 16 lanes of group d / 16 own rows d / 16 + 16 i: their running max
    // and sum, the same in the 16 lanes (#136; one thread per row, looping
    // over the keys, was the latency of every block).
    constexpr int kRowSets = (kRows + 15) / 16;
    float m_run[kRowSets];
    float l_run[kRowSets];
#pragma unroll
    for (int i = 0; i < kRowSets; ++i) {
        m_run[i] = -INFINITY;
        l_run[i] = 0.0f;
    }
    __syncthreads();

    // Thread (key d / 16, chunk d % 16) loads 16 dims of one key's K and V with
    // 16-byte reads (V was 32 scalar loads per thread, #136). Loading a block
    // ahead measured no faster.
    const int jj = d / 16;
    const int c = d % 16;
    float kc[16];
    float vc[16];
    const auto load_block = [&](const long long kb, float * kd, float * vd) {
        const long long s = kb * kGqaKb + jj;
        if (kb < kb1 && s < n_keys) {
            gqa_load_k16<Q8>(kv, s, kvh, nkv, c, w_lo, kd);
            gqa_load_v16<Q8>(kv, s, kvh, nkv, c, w_lo, vd);
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                kd[i] = 0.0f;
                vd[i] = 0.0f;
            }
        }
    };
    for (long long kb = kb0; kb < kb1; ++kb) {
        load_block(kb, kc, vc);
        const long long s0 = kb * kGqaKb;
        const int bs = (int) (n_keys - s0 < kGqaKb ? n_keys - s0 : kGqaKb);
        // a block holding window-edge keys (uniform): their Q8 versions too
        const bool edge = Q8 && kv.k16 != nullptr && w_hi > w_lo && s0 < w_hi && s0 + kGqaKb > w_lo;
        const long long sk = s0 + jj;  // this thread's key
        const bool mine_edge = edge && sk >= w_lo && sk < w_hi && sk < n_keys;
        // this block's V into LDS for the per-dimension accumulation below
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            *reinterpret_cast<float4 *>(&vs[jj][c * 16 + i]) =
                make_float4(vc[i], vc[i + 1], vc[i + 2], vc[i + 3]);
        }
        if (mine_edge) {  // and a window-edge key's Q8 V (through vc: no more registers)
            gqa_load_v16<Q8>(kv, sk, kvh, nkv, c, 0x7fffffffffffffffLL, vc);
#pragma unroll
            for (int i = 0; i < 16; i += 4) {
                *reinterpret_cast<float4 *>(&vs_q8[sk - w_lo][c * 16 + i]) =
                    make_float4(vc[i], vc[i + 1], vc[i + 2], vc[i + 3]);
            }
        }
        // Scores: each thread dots its 16 dimensions of K with the matching
        // chunk of every row; the 16 lanes of a key then reduce through DPP.
        // At the window's edge a row past the key's last FP16 token takes Q8.
        {
            // At a window-edge key, rows in token order: once a row is past the
            // key's last FP16 token, so are the rest, and kc becomes its Q8 K.
            bool q8_loaded = false;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                if (mine_edge && !q8_loaded && sk < w_lo + r / G) {
                    gqa_load_k16<Q8>(kv, sk, kvh, nkv, c, 0x7fffffffffffffffLL, kc);
                    q8_loaded = true;
                }
                float part = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    part = fmaf(qs[r][c * kQc + i], kc[i], part);
                }
                part = row_sum16(part);  // the 16 chunks of the key, through DPP
                if (c == 0) {
                    sc[r][jj] = (jj < bs && s0 + jj <= qpos0 + r / G &&
                                 qsa_sel(kv, t0 + r / G, s0 + jj))
                                    ? part
                                    : -INFINITY;
                }
            }
        }
        __syncthreads();
        // Online softmax, 16 lanes per row (DPP reductions); scores become
        // weights in place. A row with no key yet keeps m = -inf, weights 0.
#pragma unroll
        for (int i = 0; i < kRowSets; ++i) {
            const int r = d / 16 + 16 * i;
            if (r < kRows) {  // uniform in the 16 lanes
                const int j = d % 16;
                const float x = sc[r][j];
                const float m_new = fmaxf(m_run[i], row_max16(x));
                const bool none = m_new == -INFINITY;
                const float m_use = none ? 0.0f : m_new;
                const float c = none ? 1.0f : exp2f(m_run[i] - m_use);
                const float w = exp2f(x - m_use);  // exp2(-inf) = 0
                sc[r][j] = w;
                l_run[i] = l_run[i] * c + row_sum16(w);
                m_run[i] = m_new;
                if (j == 0) {
                    corr[r] = c;
                }
            }
        }
        __syncthreads();
        // Each V value is read once and applied to every row of the tile.
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            acc[r] *= corr[r];
        }
        if (edge) {
#pragma unroll 1
            for (int j = 0; j < kGqaKb; ++j) {
                const long long m = s0 + j - w_lo;  // the key's place in the edge
                const bool in_edge = m >= 0 && s0 + j < w_hi;
                const float vj = vs[j][d];
                const float vq = in_edge ? vs_q8[m][d] : vj;
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    acc[r] = fmaf(sc[r][j], in_edge && m < r / G ? vq : vj, acc[r]);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < kGqaKb; ++j) {  // weights past bs are 0, V too
                const float vj = vs[j][d];
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    acc[r] = fmaf(sc[r][j], vj, acc[r]);
                }
            }
        }
        __syncthreads();  // sc, corr and vs are rewritten by the next block
    }

    // Partial layout: [((token * nh + head) * splits + split) * (hd + 2)] = m, l, acc[hd]
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        if (r < R) {
            const long long h = (long long) kvh * G + r % G;
            float * dst = work + (((t0 + r / G) * nh + h) * splits + split) * (kGqaHd + 2);
            dst[2 + d] = acc[r];
        }
    }
#pragma unroll
    for (int i = 0; i < kRowSets; ++i) {
        const int r = d / 16 + 16 * i;
        if (r < R && d % 16 == 0) {
            const long long h = (long long) kvh * G + r % G;
            float * dst = work + (((t0 + r / G) * nh + h) * splits + split) * (kGqaHd + 2);
            dst[0] = m_run[i];
            dst[1] = l_run[i];
        }
    }
}

// --- WMMA prefill attention (#97) ------------------------------------------
//
// A workgroup takes kFaRowTiles x 16 query tokens of one KV head: 6 computing
// waves per 16-token row tile, wave (rt, g) the query head kvh * 6 + g, plus
// kFaProd staging waves (#191). Per tile of 32 keys the staging waves
// dequantize K and V to f16 in LDS once for all of them (V transposed, so
// both WMMA operands are 16-byte loads), one tile ahead of the computing
// waves: V(t + 1) while they compute the scores of t, K(t + 1) while they run
// its softmax and P V (V double-buffered, K single-buffered; one barrier after
// each phase). Each computing wave forms S^T = K q^T (q in registers, f16,
// prescaled), its tokens' online softmax in registers, and O^T += V^T P^T with
// P kept in registers as the B operand. The output goes to `work` as one
// partial (m, l, acc) per (token, head), which the merge kernel (splits = 1)
// normalizes, un-rotates and gates. Two row tiles and eight staging waves
// measured best (#191: 3 + 2 left the staging behind; the computing waves need
// 243 VGPRs, 5 waves per SIMD).
typedef _Float16 wmma_half8 __attribute__((ext_vector_type(8)));
typedef float wmma_float8 __attribute__((ext_vector_type(8)));

constexpr int kFaTokens = 16;            // query tokens per wave (one WMMA row tile)
// Row tiles per workgroup: 2 share one K/V staging over 32 query rows (#173,
// #191) and win once the grid is full; 1 doubles the grid and is 12-17 % faster
// while it is not (the agent turn's <= 64 rows, where 8 of 16 CUs idle). The
// launcher picks per call, so every call's geometry is a function of its token
// count (deterministic).
constexpr int kFaRowTiles = 2;
constexpr int kFaWgTokens = kFaTokens * kFaRowTiles;
constexpr int kFaKeys = 32;              // keys per tile (16: slower, 64: over the LDS)
constexpr int kFaSt = kFaKeys / 16;      // 16-key WMMA tiles per key tile
constexpr int kFaProd = 8;                          // the staging waves (#191)
constexpr int kFaProdThreads = 32 * kFaProd;
// The staged tiles (#191). K: key rows padded by 16 bytes (a WMMA operand's 16
// lanes on 16 different banks with immediate offsets; an XOR swizzle needed a
// VGPR per address and spilled). V^T: dim rows of 4 16-byte chunks, unpadded,
// chunk ^ dim / 2 (32 banks of 4 bytes): two of them fit. Offsets in halves of
// a chunk's first element.
constexpr int kFaKLd = kGqaHd + 8;
__device__ inline int ks_at(const int key, const int chunk) {
    return key * kFaKLd + chunk * 8;
}
__device__ inline int vt_at(const int dim, const int chunk) {
    return dim * kFaKeys + ((chunk ^ (dim >> 1)) & 3) * 8;
}

// The staging waves' work (#191): K and V of keys s0 .. s0 + 31 into LDS as f16
// (positions past n_keys: 0), one 16-dim chunk of one key per job.
template <bool Q8, int ABL>
__device__ inline void fa_stage_k(const KvArgs & kv, _Float16 * ks, const long long s0, const long long n_keys,
                                  const int kvh, const int nkv, const long long seq, const int ptid) {
    for (int job = ptid; job < kFaKeys * (kGqaHd / 16); job += kFaProdThreads) {
        const int key = job / (kGqaHd / 16);
        const int c = job % (kGqaHd / 16);
        float kc[16];
        if constexpr ((ABL & 64) != 0) {  // the loads and the dequant, not the stores
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                kc[i] = 0.0f;
            }
        } else if (s0 + key < n_keys) {
            gqa_load_k16<Q8, ABL>(kv, s0 + key, kvh, nkv, c, seq - kv.window, kc);
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                kc[i] = 0.0f;
            }
        }
        wmma_half8 k0;
        wmma_half8 k1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            k0[i] = (_Float16) kc[i];
            k1[i] = (_Float16) kc[8 + i];
        }
        *reinterpret_cast<wmma_half8 *>(&ks[ks_at(key, 2 * c)]) = k0;
        *reinterpret_cast<wmma_half8 *>(&ks[ks_at(key, 2 * c + 1)]) = k1;
    }
}

// Consecutive lanes take consecutive keys of one dim chunk: their transposed
// two-byte stores land side by side (key-major jobs put the 32 lanes' stores in
// one LDS bank: 32-way conflicts).
template <bool Q8>
__device__ inline void fa_stage_v(const KvArgs & kv, _Float16 * vb, const long long s0, const long long n_keys,
                                  const int kvh, const int nkv, const long long seq, const int ptid) {
    for (int job = ptid; job < kFaKeys * (kGqaHd / 16); job += kFaProdThreads) {
        const int key = job % kFaKeys;
        const int c = job / kFaKeys;
        float vc[16];
        if (s0 + key < n_keys) {
            gqa_load_v16<Q8>(kv, s0 + key, kvh, nkv, c, seq - kv.window, vc);
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                vc[i] = 0.0f;
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            vb[vt_at(c * 16 + i, key >> 3) + (key & 7)] = (_Float16) vc[i];
        }
    }
}

// grid: (ceil(tokens / 32), nkv); 32 * (G * RT + kFaProd) threads. Scores are in log2 units (q is
// prescaled by scale * log2(e)): with one split the merge only divides by l.
// QSA (#573, #578): the key tiles are those a query of the workgroup selected.
template <bool Q8, int ABL, int RT = kFaRowTiles, int G = kGqaGroup, bool QSA = false>
__global__ __launch_bounds__(32 * (G * RT + kFaProd)) void attention_wmma_kernel(
    const float * __restrict__ q, const KvArgs kv, float * __restrict__ work,
    const long long tokens, const long long seq, const int nh, const int nkv,
    const float scale) {
    __shared__ __attribute__((aligned(16))) _Float16 ks[kFaKeys * kFaKLd];
    __shared__ __attribute__((aligned(16))) _Float16 vt[2][kGqaHd * kFaKeys];
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wv = tid >> 5;
    const int g = wv % G;   // query head within the KV group
    const int rt = wv / G;  // row tile
    const int kvh = (int) blockIdx.y;
    const int h = kvh * G + g;
    const long long wg0 = (long long) blockIdx.x * (kFaTokens * RT);
    const long long t0 = wg0 + rt * kFaTokens;
    // this wave's rows (none for a row tile past the end: it only stages)
    const int nt = (int) (tokens - t0 < 0 ? 0 : tokens - t0 < kFaTokens ? tokens - t0 : kFaTokens);
    const long long qpos0 = seq - tokens + t0;  // cache position of the tile's first query
    // Two staging waves dequantize the next tile while the others compute (#191):
    // per tile, V(t + 1) during the scores of t, K(t + 1) during its softmax and
    // P V (K single-buffered, V double-buffered), one barrier after each phase.
    const bool prod = wv >= (G * RT);
    const int ptid = tid - (G * RT) * 32;

    // keys up to the workgroup's last query: tiles past a row tile's own last
    // query are masked out entirely (corr 1, P 0: its rows are unchanged)
    const long long n_keys = seq - tokens + (tokens - wg0 < (kFaTokens * RT) ? tokens : wg0 + (kFaTokens * RT));
    const long long n_tiles = (n_keys + kFaKeys - 1) / kFaKeys;
    const unsigned long long * un = nullptr;
    long long first = 0;
    if constexpr (QSA) {
        un = kv.qsa_union + (long long) blockIdx.x * kv.qsa_stride;
        first = fa_next_tile(un, 0, n_tiles);
    }
    if (prod) {  // the staging waves' own loop: the same barriers as the computing waves'
        if constexpr ((ABL & 1) == 0) {
            fa_stage_k<Q8, ABL>(kv, ks, first * kFaKeys, n_keys, kvh, nkv, seq, ptid);
        }
        if constexpr ((ABL & 2) == 0) {
            fa_stage_v<Q8>(kv, vt[0], first * kFaKeys, n_keys, kvh, nkv, seq, ptid);
        }
        __syncthreads();
        // kn: the tile after this one
        const auto ptile = [&](const long long kn, _Float16 * vnext) {
            const long long s1 = kn * kFaKeys;
            if constexpr ((ABL & 2) == 0) {
                if (kn < n_tiles) {
                    fa_stage_v<Q8>(kv, vnext, s1, n_keys, kvh, nkv, seq, ptid);
                }
            }
            __syncthreads();  // K(kt) consumed
            if constexpr ((ABL & 1) == 0) {
                if (kn < n_tiles) {
                    fa_stage_k<Q8, ABL>(kv, ks, s1, n_keys, kvh, nkv, seq, ptid);
                }
            }
            __syncthreads();  // K(kt + 1), V(kt + 1) staged; V(kt) consumed
        };
        if constexpr (QSA) {
            for (long long kt = first; kt < n_tiles;) {
                kt = fa_next_tile(un, kt + 1, n_tiles);
                ptile(kt, vt[1]);
                if (kt >= n_tiles) {
                    break;
                }
                kt = fa_next_tile(un, kt + 1, n_tiles);
                ptile(kt, vt[0]);
            }
            return;
        }
        long long kt = 0;
        for (; kt + 1 < n_tiles; kt += 2) {
            ptile(kt + 1, vt[1]);
            ptile(kt + 2, vt[0]);
        }
        if (kt < n_tiles) {
            ptile(kt + 1, vt[1]);
        }
        return;
    }
    // q as 16 A operands (k16 steps over the 256 dims): lane -> token lane % 16,
    // dims (lane / 16) * 8 .. + 7 of each step; prescaled, rows past the end 0
    wmma_half8 qa[kGqaHd / 16];
    {
        const int r = lane & 15;
        const bool in = r < nt;
        const float * qr = q + ((in ? t0 + r : 0) * nh + h) * kGqaHd + (lane >> 4) * 8;
#pragma unroll
        for (int s = 0; s < kGqaHd / 16; ++s) {
            const float4 a = *reinterpret_cast<const float4 *>(qr + s * 16);
            const float4 b = *reinterpret_cast<const float4 *>(qr + s * 16 + 4);
            const float f = in ? scale * 1.44269504088896341f : 0.0f;
            qa[s] = wmma_half8{(_Float16) (a.x * f), (_Float16) (a.y * f), (_Float16) (a.z * f),
                               (_Float16) (a.w * f), (_Float16) (b.x * f), (_Float16) (b.y * f),
                               (_Float16) (b.z * f), (_Float16) (b.w * f)};
        }
    }
    // Transposed (#191): S^T = K q^T and O^T += V^T P^T, so the score tiles
    // leave the WMMA in the B layout P^T needs (lane: one token, 8 keys) and P
    // never goes through LDS; a token's softmax is in-lane plus one exchange
    // between the wave's halves. O^T: 16 dim tiles; lane -> token lane % 16,
    // dims j * 16 + (lane / 16) * 8 + v
    wmma_float8 o[kGqaHd / 16];
#pragma unroll
    for (int j = 0; j < kGqaHd / 16; ++j) {
        o[j] = wmma_float8{};
    }
    const int tr = lane & 15;  // this lane's token in the row tile
    const int hk = (lane >> 4) * 8;  // its keys' offset in a 16-key tile
    // running max / sum of the lane's token, equal in lanes l and l + 16
    float m_run = -INFINITY;
    float l_run = 0.0f;
    __syncthreads();
    // one tile; the V buffer as a compile-time LDS address (a buffer picked at
    // run time put the 32 V operand addresses in registers and spilled)
    const auto tile = [&](const long long kt, const _Float16 * vcur) {
        const long long s0 = kt * kFaKeys;
        // phase 1: the scores of tile kt; V(kt + 1) into the other V buffer
        wmma_half8 pb[kFaSt];  // P^T as B operands: token tr, keys jt * 16 + hk .. + 7
        float corr_x = 1.0f;
        {
        wmma_float8 st[kFaSt];
        // S^T (32 keys x 16 tokens) = K q^T, two key tiles; lane -> token tr,
        // keys jt * 16 + hk + v
#pragma unroll
        for (int jt = 0; jt < kFaSt; ++jt) {
            st[jt] = wmma_float8{};
        }
#pragma unroll
        for (int s = 0; s < kGqaHd / 16; ++s) {
#pragma unroll
            for (int jt = 0; jt < kFaSt; ++jt) {
                const wmma_half8 ka = *reinterpret_cast<const wmma_half8 *>(
                    &ks[ks_at(jt * 16 + (lane & 15), 2 * s + (lane >> 4))]);
                if constexpr ((ABL & 4) == 0) {
                    st[jt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ka, qa[s], st[jt]);
                } else {
                    st[jt][0] += ka[0];
                }
            }
        }
        // causal mask (none on a tile every query of the row tile sees in full)
        // and the online softmax of the lane's token
        const bool open = !QSA && nt == kFaTokens && s0 + kFaKeys - 1 <= qpos0;
        const int rel = (int) (qpos0 - s0) + tr - hk;  // key jt * 16 + hk + v visible iff jt * 16 + v <= rel
        const bool row_in = tr < nt;
        // this lane's query: its selection of the tile's 8 blocks of 4 keys (#573)
        unsigned sel = 0;
        if constexpr (QSA) {
            sel = row_in ? reinterpret_cast<const uint8_t *>(kv.qsa + (t0 + tr) * kv.qsa_stride)[kt] >> (hk >> 2) : 0u;
        }
        float mx = -INFINITY;
        if constexpr ((ABL & 8) == 0) {
#pragma unroll
        for (int jt = 0; jt < kFaSt; ++jt) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const bool vis = open || (row_in && jt * 16 + v <= rel);
                const float x = vis && (!QSA || ((sel >> (jt * 4 + (v >> 2))) & 1u)) ? st[jt][v] : -INFINITY;
                st[jt][v] = x;
                mx = fmaxf(mx, x);
            }
        }
        }
        mx = fmaxf(mx, half_xor(mx));
        const float m_new = fmaxf(m_run, mx);
        // branch-free: a token with no key yet (or a padding row) keeps m = -inf,
        // corr = 1 and weights 0
        const bool none = m_new == -INFINITY;
        const float m_use = none ? 0.0f : m_new;
        const float corr = none ? 1.0f : __builtin_amdgcn_exp2f(m_run - m_use);
        float sum = 0.0f;
        if constexpr ((ABL & 8) == 0) {
#pragma unroll
        for (int jt = 0; jt < kFaSt; ++jt) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float w = __builtin_amdgcn_exp2f(st[jt][v] - m_use);  // exp2(-inf) = 0
                sum += w;
                pb[jt][v] = (_Float16) w;
            }
        }
        } else {
#pragma unroll
        for (int jt = 0; jt < kFaSt; ++jt) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                pb[jt][v] = (_Float16) st[jt][v];
            }
        }
        }
        sum += half_xor(sum);
        l_run = l_run * corr + sum;
        m_run = m_new;
        corr_x = corr;
        }
        __syncthreads();  // K(kt) consumed
        // phase 2: P V of tile kt (the staging waves: K(kt + 1))
        {
        const float corr = corr_x;
#pragma unroll
        for (int j = 0; j < kGqaHd / 16; ++j) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                if constexpr ((ABL & 32) == 0) {
                    o[j][v] *= corr;
                } else {
                    o[j][v] += corr;
                }
            }
        }
        // O^T (dims x tokens) += V^T (dims x keys) P^T
#pragma unroll
        for (int s = 0; s < kFaSt; ++s) {
#pragma unroll
            for (int j = 0; j < kGqaHd / 16; ++j) {
                const wmma_half8 va = *reinterpret_cast<const wmma_half8 *>(
                    &vcur[vt_at(j * 16 + (lane & 15), 2 * s + (lane >> 4))]);
                if constexpr ((ABL & 16) == 0) {
                    o[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, pb[s], o[j]);
                } else {
                    o[j][0] += __half2float(va[0]);
                }
            }
        }
        }
        __syncthreads();  // K(kt + 1), V(kt + 1) staged; V(kt) consumed
    };
    if constexpr (QSA) {
        for (long long kt = first; kt < n_tiles;) {
            tile(kt, vt[0]);
            kt = fa_next_tile(un, kt + 1, n_tiles);
            if (kt >= n_tiles) {
                break;
            }
            tile(kt, vt[1]);
            kt = fa_next_tile(un, kt + 1, n_tiles);
        }
    } else {
        long long kt = 0;
        for (; kt + 1 < n_tiles; kt += 2) {
            tile(kt, vt[0]);
            tile(kt + 1, vt[1]);
        }
        if (kt < n_tiles) {
            tile(kt, vt[0]);
        }
    }
    // the partial of each (token, head), splits = 1: m, l, acc[hd]; the lane's
    // token, dims j * 16 + hk .. + 7 (8-byte aligned: the rows are 258 floats)
    if (tr < nt) {
        float * dst = work + ((t0 + tr) * nh + h) * (kGqaHd + 2);
#pragma unroll
        for (int j = 0; j < kGqaHd / 16; ++j) {
            float2 * d2 = reinterpret_cast<float2 *>(dst + 2 + j * 16 + hk);
#pragma unroll
            for (int v = 0; v < 8; v += 2) {
                d2[v / 2] = make_float2(o[j][v], o[j][v + 1]);
            }
        }
        if (hk == 0) {
            dst[0] = m_run;
            dst[1] = l_run;
        }
    }
}

// --- decode / verification attention on WMMA tiles (#169) -------------------
//
// A workgroup takes the up to kDcMaxTokens query tokens of a step for one KV
// head and one fixed key chunk (split). Rows are (token, query head) pairs,
// t * 6 + g, in NRT 16-row tiles. Four waves split the 256 dimensions, 64
// each: per tile of 16 keys, K and V are dequantized to f16 in LDS once, each
// wave takes the scores over its dimensions with v_wmma and publishes them,
// then every wave adds the four partials in the same fixed order, runs the
// same online softmax (identical in the four waves), writes its own copy of P
// and accumulates O (rows x its 64 dimensions) += P V. Three barriers per
// tile. q (16 VGPRs per row tile) and O (32 per row tile) stay small enough
// for many waves in flight: the decode is a stream over the KV.
//
// Each query reads its own last `window` keys from the FP16 ring (#161). The
// tile holding the window's edge (keys w_lo .. w_hi - 1: FP16 for a step's
// earlier tokens, Q8 for its later ones) is run once per token, loaded with
// that token's window and accumulated into its rows only. A row's arithmetic is
// thus that of its own single-token step whatever the step's size, and the
// key chunks are fixed per run (#136): speculative greedy stays bit-identical
// to plain greedy.
constexpr int kDcKeys = 16;
constexpr int kDcWaves = 4;
constexpr int kDcThreads = 32 * kDcWaves;
constexpr int kDcDims = kGqaHd / kDcWaves;  // 64 per wave
// vt row stride: no padding. The transposed stores hit consecutive halves
// either way; 8 KiB of vt instead of 12 lets 9 single-row-tile workgroups
// share a WGP instead of 7, and their loads overlap each other's compute:
// -10 % at 100k, -25 % at 25k (#172)
constexpr int kDcVLd = kDcKeys;
constexpr int kDcPLd = kDcKeys + 8;         // ps row stride
constexpr int kDcMaxTokens = (int) kAttentionDecTokens;  // 48 rows: three 16-row tiles

// Dimensions [d, d + 8) of the K row of position p as f16 (#169): the B
// operand of a score WMMA, loaded by the lane that uses it. Same values as
// gqa_load_k16 then a cast to f16.
template <bool Q8>
__device__ inline wmma_half8 dec_load_k8(const KvArgs & kv, const long long p, const long long kvh,
                                         const long long nkv, const int d, const long long wstart) {
    const long long row = (p - kv.kbase) * nkv + kvh;
    wmma_half8 r;
    if constexpr (Q8) {
        if (kv.k16 != nullptr && p >= wstart) {
            const uint4 u = *reinterpret_cast<const uint4 *>(kv.k16 + ((p % kv.ring) * nkv + kvh) * kGqaHd + d);
            const __half * hv = reinterpret_cast<const __half *>(&u);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                r[i] = (_Float16) __half2float(hv[i]);
            }
            return r;
        }
        const float sc = __half2float(kv.k_scales[row * (kGqaHd / kKvBlock) + d / (int) kKvBlock]);
        if (kv.k_q4) {
            // V's Q4 format: byte j of a block holds element j (low) and j + 16 (high)
            const int e = d % (int) kKvBlock;
            const uint2 u = *reinterpret_cast<const uint2 *>(kv.k_q8 + row * (kGqaHd / 2) +
                                                             (d / (int) kKvBlock) * (kKvBlock / 2) + (e & 15));
            const uint8_t * b = reinterpret_cast<const uint8_t *>(&u);
            const int sh = e >= 16 ? 4 : 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                r[i] = (_Float16) ((float) ((int) ((b[i] >> sh) & 0xF) - 8) * sc);
            }
            return r;
        }
        const uint2 u = *reinterpret_cast<const uint2 *>(kv.k_q8 + row * kGqaHd + d);
        const int8_t * b = reinterpret_cast<const int8_t *>(&u);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            r[i] = (_Float16) ((float) b[i] * sc);
        }
    } else {
        const float4 a = *reinterpret_cast<const float4 *>(kv.k_f32 + row * kGqaHd + d);
        const float4 b = *reinterpret_cast<const float4 *>(kv.k_f32 + row * kGqaHd + d + 4);
        r = wmma_half8{(_Float16) a.x, (_Float16) a.y, (_Float16) a.z, (_Float16) a.w,
                       (_Float16) b.x, (_Float16) b.y, (_Float16) b.z, (_Float16) b.w};
    }
    return r;
}

// grid: (1, nkv, splits); 128 threads. Scores in log2 units, as everywhere.
template <bool Q8, int NRT, int G = kGqaGroup>
__global__ __launch_bounds__(kDcThreads) void attention_dec_kernel(
    const float * __restrict__ q, const KvArgs kv, float * __restrict__ work,
    const long long tokens, const long long seq, const int nh, const int nkv, const float scale,
    const int splits, const long long tiles_per_split, const int split0) {
    __shared__ __align__(16) _Float16 vt[kGqaHd * kDcVLd];
    __shared__ float part[kDcWaves][NRT][16][kDcKeys];          // score partials
    // P: each wave writes its rows' (the next pass's writes come after a barrier)
    __shared__ __align__(16) _Float16 ps[NRT][16 * kDcPLd];
    __shared__ float crs[NRT][16];  // each row's O correction of the current pass

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int kvh = (int) blockIdx.y;
    const int split = split0 + (int) blockIdx.z;  // global index of this split (#409)
    const int nt = (int) tokens;
    const int rows = nt * G;
    const long long qpos0 = seq - tokens;  // cache position of the first query
    const int db = w * kDcDims;            // this wave's dimensions

    // q as A operands: row lane % 16 of tile rt, dims db + 16 s + (lane / 16) * 8 .. + 7
    wmma_half8 qa[NRT][kDcDims / 16];
#pragma unroll
    for (int rt = 0; rt < NRT; ++rt) {
        const int r = rt * 16 + (lane & 15);
        const bool in = r < rows;
        const int t = in ? r / G : 0;
        const int h = kvh * G + (in ? r % G : 0);
        const float * qr = q + ((long long) t * nh + h) * kGqaHd + db + (lane >> 4) * 8;
        const float f = in ? scale * 1.44269504088896341f : 0.0f;
#pragma unroll
        for (int s = 0; s < kDcDims / 16; ++s) {
            const float4 a = *reinterpret_cast<const float4 *>(qr + s * 16);
            const float4 b = *reinterpret_cast<const float4 *>(qr + s * 16 + 4);
            qa[rt][s] = wmma_half8{(_Float16) (a.x * f), (_Float16) (a.y * f), (_Float16) (a.z * f),
                                   (_Float16) (a.w * f), (_Float16) (b.x * f), (_Float16) (b.y * f),
                                   (_Float16) (b.z * f), (_Float16) (b.w * f)};
        }
    }
    // O over this wave's dimensions: lane -> dim lane % 16 of a tile, rows (lane / 16) * 8 + v
    wmma_float8 o[NRT][kDcDims / 16];
#pragma unroll
    for (int rt = 0; rt < NRT; ++rt) {
#pragma unroll
        for (int j = 0; j < kDcDims / 16; ++j) {
            o[rt][j] = wmma_float8{};
        }
    }
    // the softmax state of this wave's rows: v = 2 w, 2 w + 1 of each row half
    float m_run[NRT][2];
    float l_run[NRT][2];
#pragma unroll
    for (int rt = 0; rt < NRT; ++rt) {
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            m_run[rt][v] = -INFINITY;
            l_run[rt][v] = 0.0f;
        }
    }

    const long long n_tiles = (seq + kDcKeys - 1) / kDcKeys;
    const long long kt0 = split * tiles_per_split;
    const long long kt1 = kt0 + tiles_per_split < n_tiles ? kt0 + tiles_per_split : n_tiles;
    const long long w_lo = qpos0 - kv.window + 1;  // token t reads from w_lo + t on
    const long long w_hi = qpos0 + nt - kv.window;
    _Float16 * pw = ps[0];
    unsigned long long any = 0;  // QSA: the blocks of 16 tiles that any query selected (#578)
    for (long long kt = kt0; kt < kt1; ++kt) {
        if (kv.qsa != nullptr) {
            // a tile (4 blocks) nobody selected adds zero weights only: skipped,
            // the result's bits unchanged
            if (kt == kt0 || (kt & 15) == 0) {
                any = 0;
                for (int t = 0; t < nt; ++t) {
                    any |= kv.qsa[t * kv.qsa_stride + (kt >> 4)];
                }
            }
            if (((any >> ((kt & 15) * 4)) & 15ull) == 0) {
                continue;
            }
        }
        const long long s0 = kt * kDcKeys;
        const bool edge = Q8 && kv.k16 != nullptr && w_hi > w_lo && s0 < w_hi && s0 + kDcKeys > w_lo;
        const int passes = edge ? nt : 1;
        for (int pt = 0; pt < passes; ++pt) {
            const int only = edge ? pt : -1;  // the token of an edge pass
            const long long wstart = w_lo + (edge ? pt : 0);
            __syncthreads();  // the previous pass is consumed (vt, part, ps)
            // V transposed: the 16 lanes of a half take the 16 keys of one chunk,
            // so each transposed store hits consecutive halves (no bank conflicts)
            for (int job = tid; job < kDcKeys * (kGqaHd / 16); job += kDcThreads) {
                const int key = job % kDcKeys;
                const int c = job / kDcKeys;
                float x[16];
                if (s0 + key < seq) {
                    gqa_load_v16<Q8>(kv, s0 + key, kvh, nkv, c, wstart, x);
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        x[i] = 0.0f;
                    }
                }
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    vt[(c * 16 + i) * kDcVLd + key] = (_Float16) x[i];
                }
            }
            // score partials over this wave's dimensions, K straight from memory
            // (B operand: key lane % 16, dims db + 16 s + (lane / 16) * 8 .. + 7);
            // lane -> key lane % 16, rows (lane / 16) * 8 + v
            wmma_half8 kb[kDcDims / 16];
            {
                const long long key = s0 + (lane & 15);
#pragma unroll
                for (int s = 0; s < kDcDims / 16; ++s) {
                    kb[s] = key < seq ? dec_load_k8<Q8>(kv, key, kvh, nkv, db + s * 16 + (lane >> 4) * 8, wstart)
                                      : wmma_half8{};
                }
            }
#pragma unroll
            for (int rt = 0; rt < NRT; ++rt) {
                wmma_float8 sc = wmma_float8{};
#pragma unroll
                for (int s = 0; s < kDcDims / 16; ++s) {
                    sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa[rt][s], kb[s], sc);
                }
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    part[w][rt][(lane >> 4) * 8 + v][lane & 15] = sc[v];
                }
            }
            __syncthreads();
            // each wave the softmax of a quarter of the rows (v = 2 w, 2 w + 1 of
            // each row half; #172): the full scores (partials added in wave
            // order), the online softmax, P and the O correction into LDS. Rows
            // outside an edge pass's token: corr 1, P 0 (exact).
#pragma unroll
            for (int rt = 0; rt < NRT; ++rt) {
#pragma unroll
                for (int vv = 0; vv < 2; ++vv) {
                    const int row = (lane >> 4) * 8 + 2 * w + vv;
                    const int r = rt * 16 + row;
                    const int t = r / G;
                    float pv = 0.0f;
                    float cr = 1.0f;
                    if (r < rows && (only < 0 || t == only)) {  // uniform in the 16 lanes of a half
                        const int key = lane & 15;
                        float sv = part[0][rt][row][key];
                        sv += part[1][rt][row][key];
                        sv += part[2][rt][row][key];
                        sv += part[3][rt][row][key];
                        const float x = s0 + key <= qpos0 + t && qsa_sel(kv, t, s0 + key) ? sv
                                                                                                   : -INFINITY;
                        const float mx = row_max16(x);
                        const float m_new = fmaxf(m_run[rt][vv], mx);
                        const bool none = m_new == -INFINITY;
                        const float m_use = none ? 0.0f : m_new;
                        cr = none ? 1.0f : exp2f(m_run[rt][vv] - m_use);
                        pv = exp2f(x - m_use);  // exp2(-inf) = 0
                        l_run[rt][vv] = l_run[rt][vv] * cr + row_sum16(pv);
                        m_run[rt][vv] = m_new;
                    }
                    pw[(rt * 16 + row) * kDcPLd + (lane & 15)] = (_Float16) pv;
                    if ((lane & 15) == 0) {
                        crs[rt][row] = cr;
                    }
                }
            }
            __syncthreads();
            // O = O * corr + P V over this wave's dimensions
#pragma unroll
            for (int rt = 0; rt < NRT; ++rt) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const float cr = crs[rt][(lane >> 4) * 8 + v];
#pragma unroll
                    for (int j = 0; j < kDcDims / 16; ++j) {
                        o[rt][j][v] *= cr;
                    }
                }
            }
#pragma unroll
            for (int rt = 0; rt < NRT; ++rt) {
                const wmma_half8 pa = *reinterpret_cast<const wmma_half8 *>(
                    &pw[(rt * 16 + (lane & 15)) * kDcPLd + (lane >> 4) * 8]);
#pragma unroll
                for (int j = 0; j < kDcDims / 16; ++j) {
                    const wmma_half8 vb = *reinterpret_cast<const wmma_half8 *>(
                        &vt[(db + j * 16 + (lane & 15)) * kDcVLd + (lane >> 4) * 8]);
                    o[rt][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa, vb, o[rt][j]);
                }
            }
        }
    }
    // the partial of each (token, head, split): m, l (wave 0), acc (each wave its dims)
#pragma unroll
    for (int rt = 0; rt < NRT; ++rt) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int r = rt * 16 + (lane >> 4) * 8 + v;
            if (r < rows) {
                const int t = r / G;
                const int h = kvh * G + r % G;
                float * dst = work + (((long long) t * nh + h) * splits + split) * (kGqaHd + 2);
#pragma unroll
                for (int j = 0; j < kDcDims / 16; ++j) {
                    dst[2 + db + j * 16 + (lane & 15)] = o[rt][j][v];
                }
                if (v / 2 == w && (lane & 15) == 0) {
                    dst[0] = m_run[rt][v & 1];
                    dst[1] = l_run[rt][v & 1];
                }
            }
        }
    }
}

// grid: (tokens, nh); 256 threads. Merges the splits in order, then un-rotates V
// (Q8/Q4 cache: stored rotated, H symmetric, before the elementwise gate) and
// applies the gate.
__global__ __launch_bounds__(kGqaHd) void attention_gqa_merge_kernel(
    const float * __restrict__ work, const float * __restrict__ gate, float * __restrict__ out,
    __half * __restrict__ out16, const int nh, const int splits, const bool v_rotated) {
    __shared__ float row[kGqaHd];
    __shared__ float ms[kGqaMaxSplits];
    __shared__ float ls[kGqaMaxSplits];
    const long long t = blockIdx.x;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const float * part = work + ((t * nh + h) * splits) * (kGqaHd + 2);
    // One thread per split loads its (m, l): all in flight at once.
    if (d < splits) {
        ms[d] = part[d * (kGqaHd + 2)];
        ls[d] = part[d * (kGqaHd + 2) + 1];
    }
    __syncthreads();
    float m = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        m = fmaxf(m, ms[s]);
    }
    float l = 0.0f;
    float o = 0.0f;
    for (int s = 0; s < splits; ++s) {
        // A split that held no key for this query has m = -inf, l = acc = 0.
        // m in log2 units (both attention kernels prescale q by log2(e))
        const float f = ms[s] == -INFINITY ? 0.0f : exp2f(ms[s] - m);
        l = fmaf(ls[s], f, l);
        o = fmaf(part[s * (kGqaHd + 2) + 2 + d], f, o);
    }
    float val = o / l;
    if (v_rotated) {
        row[d] = val;
        __syncthreads();
        for (int len = 1; len < kGqaHd; len <<= 1) {
            if (d < kGqaHd / 2) {
                const int a = (d / len) * 2 * len + (d % len);
                const int b = a + len;
                const float u = row[a];
                const float v = row[b];
                row[a] = u + v;
                row[b] = u - v;
            }
            __syncthreads();
        }
        val = row[d] * rsqrtf((float) kGqaHd);
    }
    if (gate != nullptr) {
        val *= 1.0f / (1.0f + expf(-gate[(t * nh + h) * kGqaHd + d]));
    }
    if (out16 != nullptr) {  // straight into the output projection's f16 input (#79)
        out16[(t * nh + h) * kGqaHd + d] = __float2half(val);
    } else {
        out[(t * nh + h) * kGqaHd + d] = val;
    }
}

// Query tokens per workgroup: a decode step keeps the six-row form, a
// verification of 2-4 tokens (or a longer run) shares each K/V read among
// its tokens (#136). A row's arithmetic does not depend on the tile size.
int gqa_tq(const int64_t tokens) {
    return tokens == 1 ? 1 : (tokens == 2 ? 2 : 4);
}

// Splits for a call: enough workgroups to fill the GPU, never more than the key
// blocks of the longest tile. With one-token tiles (decode steps and
// speculative verifications) the partition depends on the sequence only: a
// token verified in a batch then sums its keys in the same order as when it is
// decoded alone, so speculative greedy equals plain greedy bit for bit (#97;
// it had depended on the batch size, which a near-tie exposed).
int gqa_splits(const int64_t tokens, const int64_t seq, const int64_t nkv,
               long long & blocks_per_split) {
    const long long tq = gqa_tq(tokens);
    const long long tiles = tq == 1 ? 1 : (tokens + tq - 1) / tq;
    const long long kb_max = (seq + kGqaKb - 1) / kGqaKb;
    long long splits = (kGqaTargetWgs + tiles * nkv - 1) / (tiles * nkv);
    splits = splits < 1 ? 1 : (splits > kGqaMaxSplits ? kGqaMaxSplits : splits);
    splits = splits > kb_max ? kb_max : splits;
    blocks_per_split = (kb_max + splits - 1) / splits;
    return (int) ((kb_max + blocks_per_split - 1) / blocks_per_split);
}

} // namespace

namespace {

// grid: (count, layers, 2 = k / v); a block copies one row, from the source
// slot (src_first + i) % src_ring to the destination slot
// (dst_first + i) % dst_ring. The two rings differ for the speculation backup:
// the source is the real ring, the destination a compact spec_max-row buffer
// (#342).
__global__ void kv_ring_copy_kernel(const uint4 * __restrict__ src_k, const uint4 * __restrict__ src_v,
                                    uint4 * __restrict__ dst_k, uint4 * __restrict__ dst_v,
                                    const long long src_ring, const long long src_first,
                                    const long long dst_ring, const long long dst_first,
                                    const long long row_vec) {
    const long long s = (src_first + blockIdx.x) % src_ring;
    const long long d = (dst_first + blockIdx.x) % dst_ring;
    const uint4 * src = (blockIdx.z == 0 ? src_k : src_v) +
                        ((long long) blockIdx.y * src_ring + s) * row_vec;
    uint4 * dst = (blockIdx.z == 0 ? dst_k : dst_v) +
                  ((long long) blockIdx.y * dst_ring + d) * row_vec;
    for (long long i = threadIdx.x; i < row_vec; i += blockDim.x) {
        dst[i] = src[i];
    }
}

} // namespace

bool kv_ring_copy(const void * src_k, const void * src_v, void * dst_k, void * dst_v,
                  const int64_t layers, const int64_t src_ring, const int64_t src_first,
                  const int64_t dst_ring, const int64_t dst_first, const int64_t row_bytes,
                  const int64_t count, hipStream_t stream) {
    if (src_k == nullptr || src_v == nullptr || dst_k == nullptr || dst_v == nullptr ||
        layers <= 0 || src_ring <= 0 || dst_ring <= 0 || row_bytes <= 0 || row_bytes % 16 != 0 ||
        src_first < 0 || dst_first < 0 || count < 0 || count > src_ring || count > dst_ring) {
        return false;
    }
    if (count == 0) {
        return true;
    }
    const dim3 grid((unsigned) count, (unsigned) layers, 2);
    kv_ring_copy_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const uint4 *>(src_k), static_cast<const uint4 *>(src_v),
        static_cast<uint4 *>(dst_k), static_cast<uint4 *>(dst_v), (long long) src_ring,
        (long long) src_first, (long long) dst_ring, (long long) dst_first,
        (long long) (row_bytes / 16));
    return hipGetLastError() == hipSuccess;
}

int64_t attention_key_chunk(const int64_t max_seq) {
    const int64_t per = (max_seq + kDecTargetSplits - 1) / kDecTargetSplits;
    const int64_t chunk = (per + kFaKeys - 1) / kFaKeys * kFaKeys;  // whole WMMA key tiles (#169)
    return chunk < kDecMinChunk ? kDecMinChunk : chunk;
}

size_t attention_gqa_work_bytes(const int64_t max_tokens, const int64_t nh, const int64_t nkv,
                                const int64_t hd, const int64_t max_seq, const int64_t key_chunk) {
    // Worst case over the token counts a call can have: up to the sequence
    // capacity in key chunks (one split from kFaTokens tokens on, WMMA), or
    // at any sequence length without chunks (the split count only grows with
    // the sequence up to kGqaMaxSplits).
    size_t worst = 0;
    for (int64_t t = 1; t <= max_tokens; ++t) {
        long long bps = 0;
        // fixed key chunks for a step's few tokens (decode, verification:
        // #136, #169), the adaptive split count for longer chunks
        const int64_t splits = key_chunk > 0 && t <= kDcMaxTokens ? (max_seq + key_chunk - 1) / key_chunk
                               : key_chunk > 0 && t >= kFaTokens  ? 1
                                                                  : gqa_splits(t, (int64_t) 1 << 40, nkv, bps);
        const size_t rows = (size_t) t * nh * splits;
        worst = rows > worst ? rows : worst;
    }
    return worst * (size_t) (hd + 2) * sizeof(float);
}

// #409 step 2: the fixed-split geometry of a decode / verification call with a
// key chunk (the scalar and the WMMA decode kernels agree on it: blocks of 16
// keys, `key_chunk` per split).
AttentionSplits attention_dec_splits(const int64_t seq, const int64_t key_chunk) {
    if (seq <= 0 || key_chunk <= 0 || key_chunk % kDcKeys != 0) {
        return {};
    }
    const long long n_tiles = (seq + kDcKeys - 1) / kDcKeys;
    const long long tiles_per_split = key_chunk / kDcKeys;
    return {(n_tiles + tiles_per_split - 1) / tiles_per_split, key_chunk};
}

namespace {

// The one-row-tile shape (RT = 1) below this token count: the grid doubles and
// fills the 16 CUs where the two-row-tile one leaves half of them idle. Measured
// in omph-attn-bench (omph-attn-bench --seq 25000,60000 --tokens 16..512): -14 %
// / -17 % / -15 % at 16 / 32 / 64 rows against +51..62 % from 128 rows up, where
// the shared K/V staging of RT = 2 wins. OMPH_FA_RT1=0 turns the choice off.
long long g_fa_rt1_tokens = 64;

// OMPH_TEST_FA_ABL: the prefill kernel's phases ablated, compile-time so the
// default instantiation (ABL 0) is the kernel as it was (#191, #422).
template <bool Q8, int RT, int G = kGqaGroup>
hipError_t fa_launch_rt(const dim3 & fgrid, hipStream_t stream, const float * q, const KvArgs & args,
                        float * w, const long long tokens, const long long seq, const int nh,
                        const int nkv, const float scale) {
    constexpr unsigned threads = 32 * (G * RT + kFaProd);
    if (args.qsa != nullptr) {
        // qwen4exp (#573): 8 query heads per KV head only
        if constexpr (G == kGqaGroupMoe) {
            const long long words = ((seq + 3) / 4 + 63) / 64;
            if (args.qsa_union == nullptr ||
                !qsa_union(reinterpret_cast<const uint64_t *>(args.qsa),
                           reinterpret_cast<uint64_t *>(const_cast<unsigned long long *>(args.qsa_union)), tokens,
                           args.qsa_stride, words, kFaTokens * RT, stream)) {
                return hipErrorInvalidValue;
            }
            attention_wmma_kernel<Q8, 0, RT, G, true><<<fgrid, threads, 0, stream>>>(q, args, w, tokens, seq, nh, nkv,
                                                                                    scale);
            return hipGetLastError();
        }
        return hipErrorInvalidValue;
    }
    switch (g_fa_abl) {
        case 1: attention_wmma_kernel<Q8, 1, RT, G><<<fgrid, threads, 0, stream>>>(q, args, w, tokens, seq, nh, nkv, scale); break;
        case 2: attention_wmma_kernel<Q8, 2, RT, G><<<fgrid, threads, 0, stream>>>(q, args, w, tokens, seq, nh, nkv, scale); break;
        case 4: attention_wmma_kernel<Q8, 4, RT, G><<<fgrid, threads, 0, stream>>>(q, args, w, tokens, seq, nh, nkv, scale); break;
        case 8: attention_wmma_kernel<Q8, 8, RT, G><<<fgrid, threads, 0, stream>>>(q, args, w, tokens, seq, nh, nkv, scale); break;
        case 16: attention_wmma_kernel<Q8, 16, RT, G><<<fgrid, threads, 0, stream>>>(q, args, w, tokens, seq, nh, nkv, scale); break;
        case 32: attention_wmma_kernel<Q8, 32, RT, G><<<fgrid, threads, 0, stream>>>(q, args, w, tokens, seq, nh, nkv, scale); break;
        case 64: attention_wmma_kernel<Q8, 64, RT, G><<<fgrid, threads, 0, stream>>>(q, args, w, tokens, seq, nh, nkv, scale); break;
        case 128: attention_wmma_kernel<Q8, 128, RT, G><<<fgrid, threads, 0, stream>>>(q, args, w, tokens, seq, nh, nkv, scale); break;
        case 65: attention_wmma_kernel<Q8, 65, RT, G><<<fgrid, threads, 0, stream>>>(q, args, w, tokens, seq, nh, nkv, scale); break;
        case 63: attention_wmma_kernel<Q8, 63, RT, G><<<fgrid, threads, 0, stream>>>(q, args, w, tokens, seq, nh, nkv, scale); break;
        default: attention_wmma_kernel<Q8, 0, RT, G><<<fgrid, threads, 0, stream>>>(q, args, w, tokens, seq, nh, nkv, scale); break;
    }
    return hipGetLastError();
}

template <bool Q8, int G = kGqaGroup>
hipError_t fa_launch(hipStream_t stream, const float * q, const KvArgs & args, float * w,
                     const long long tokens, const long long seq, const int nh, const int nkv,
                     const float scale) {
    if (g_fa_rt1_tokens > 0 && tokens <= g_fa_rt1_tokens) {
        const dim3 fgrid((unsigned) ((tokens + kFaTokens - 1) / kFaTokens), (unsigned) nkv);
        return fa_launch_rt<Q8, 1, G>(fgrid, stream, q, args, w, tokens, seq, nh, nkv, scale);
    }
    const dim3 fgrid((unsigned) ((tokens + kFaWgTokens - 1) / kFaWgTokens), (unsigned) nkv);
    return fa_launch_rt<Q8, kFaRowTiles, G>(fgrid, stream, q, args, w, tokens, seq, nh, nkv, scale);
}

} // namespace

void attention_set_fa_rt1(const int64_t tokens) {
    g_fa_rt1_tokens = tokens;
}

void attention_set_ablation(const int abl) {
    g_fa_abl = abl;
}

bool attention_gqa_merge(const float * work, const float * gate, float * out, void * out_f16,
                         const int64_t tokens, const int64_t nh, const int64_t splits,
                         const bool v_rotated, hipStream_t stream) {
    if (work == nullptr || (out == nullptr && out_f16 == nullptr) || tokens <= 0 || nh <= 0 ||
        splits <= 0 || splits > kGqaMaxSplits) {
        return false;
    }
    attention_gqa_merge_kernel<<<dim3((unsigned) tokens, (unsigned) nh), kGqaHd, 0, stream>>>(
        work, gate, out, static_cast<__half *>(out_f16), (int) nh, (int) splits, v_rotated);
    return hipGetLastError() == hipSuccess;
}

// The two GQA groups the kernels are instantiated for (#493): 6 (Qwen3.8-27B)
// and 8 (qwen35moe). The template keeps the per-group geometry - the flash
// kernels' waves, the decode kernel's row mapping - compile-time, so the first
// model's code is what it was.
template <int G>
bool attention_gqa_range_impl(const float * q, const KvCache & kv, const float * gate, float * out,
                              const int64_t tokens, const int64_t seq, const int64_t nh,
                              const int64_t nkv, const int64_t hd, const float scale,
                              const bool v_rotated, void * work, const size_t work_bytes,
                              hipStream_t stream, void * out_f16, const bool allow_wmma,
                              const int64_t key_chunk, const bool dec_wmma, const int64_t split0,
                              const int64_t nsplits, const bool merge) {
    const bool q8 = kv.k_q8 != nullptr;
    if (q == nullptr || (out == nullptr && out_f16 == nullptr) || work == nullptr || tokens <= 0 || seq < tokens ||
        nh <= 0 || nkv <= 0 || nh / nkv != G || nh % nkv != 0 || hd != kGqaHd || split0 < 0 ||
        nsplits < 0) {
        return false;
    }
    if (q8 ? (kv.k_scales == nullptr || kv.v_q4 == nullptr || kv.v_scales == nullptr ||
              (kv.k16 == nullptr) != (kv.v16 == nullptr) ||
              (kv.k16 != nullptr && (kv.window <= 0 || kv.ring < kv.window)))
           : (kv.k_f32 == nullptr || kv.v_f32 == nullptr)) {
        return false;
    }
    const bool fa = allow_wmma && tokens >= kFaTokens;
    long long bps = 0;
    int splits = 1;
    if (!fa && key_chunk > 0 && tokens <= kDcMaxTokens) {
        // fixed chunks of keys: a query's partition depends on its position only
        if (key_chunk % kGqaKb != 0) {
            return false;
        }
        bps = key_chunk / kGqaKb;
        const long long kb_max = (seq + kGqaKb - 1) / kGqaKb;
        splits = (int) ((kb_max + bps - 1) / bps);
    } else if (!fa) {
        splits = gqa_splits(tokens, seq, nkv, bps);
    }
    if (splits > kGqaMaxSplits) {
        return false;
    }
    // this call's share of the splits (#409 step 2)
    const int ns = (int) (nsplits > 0 ? nsplits : (int64_t) splits - split0);
    if (split0 + ns > splits || ns <= 0) {
        return false;
    }
    if ((size_t) tokens * nh * splits * (hd + 2) * sizeof(float) > work_bytes) {
        return false;
    }
    const KvArgs args{kv.k_f32,
                      kv.v_f32,
                      kv.k_q8,
                      static_cast<const __half *>(kv.k_scales),
                      kv.v_q4,
                      static_cast<const __half *>(kv.v_scales),
                      static_cast<const __half *>(kv.k16),
                      static_cast<const __half *>(kv.v16),
                      kv.window > 0 ? kv.window : 1,
                      kv.ring > 0 ? kv.ring : 1,
                      kv.k_q4,
                      kv.kbase,
                      reinterpret_cast<const unsigned long long *>(kv.qsa),
                      kv.qsa_stride,
                      reinterpret_cast<const unsigned long long *>(kv.qsa_union)};
    // every query its own window when the ring holds them all (#161)
    const bool per_query = tokens <= kKvRingExtra + 1 && kv.ring >= kv.window + kKvRingExtra;
    auto * w = static_cast<float *>(work);
    if (fa) {
        // the prefill kernel walks the whole key range in one launch: only the
        // whole range is available (no fixed splits, #409)
        if (split0 != 0 || ns != splits) {
            return false;
        }
        const hipError_t e =
            q8 ? fa_launch<true, G>(stream, q, args, w, tokens, seq, (int) nh, (int) nkv, scale)
               : fa_launch<false, G>(stream, q, args, w, tokens, seq, (int) nh, (int) nkv, scale);
        if (e != hipSuccess) {
            return false;
        }
        if (!merge) {
            return hipGetLastError() == hipSuccess;
        }
        attention_gqa_merge_kernel<<<dim3((unsigned) tokens, (unsigned) nh), kGqaHd, 0, stream>>>(
            w, gate, out, static_cast<__half *>(out_f16), (int) nh, 1, v_rotated);
        return hipGetLastError() == hipSuccess;
    }
    // decode and verification on WMMA tiles (#169): fixed key chunks of whole
    // 16-key tiles, every query its own FP16 window
    if (dec_wmma && key_chunk > 0 && key_chunk % kDcKeys == 0 && tokens <= kDcMaxTokens &&
        (kv.k16 == nullptr || per_query)) {
        const long long tps = key_chunk / kDcKeys;
        const long long n_tiles = (seq + kDcKeys - 1) / kDcKeys;
        const int dsplits = (int) ((n_tiles + tps - 1) / tps);
        if (dsplits > kGqaMaxSplits || (size_t) tokens * nh * dsplits * (hd + 2) * sizeof(float) > work_bytes) {
            return false;
        }
        const dim3 dgrid(1u, (unsigned) nkv, (unsigned) ns);
        const int nrt = (int) ((tokens * G + 15) / 16);
#define OMPH_DEC_LAUNCH(Q8, NRT)                                                                       \
    attention_dec_kernel<Q8, NRT, G><<<dgrid, kDcThreads, 0, stream>>>(q, args, w, tokens, seq, (int) nh, \
                                                                    (int) nkv, scale, dsplits, tps,   \
                                                                    (int) split0)
        // NRT is the row tiles the kernel holds: ceil(tokens * G / 16). G = 8
        // (qwen35moe) needs a fourth tile at 7-8 tokens, where G = 6 stays
        // within three (kDcMaxTokens * 8 / 16 = 4 is the largest possible).
        if (nrt > 4) {
            return false;  // the caller falls back to the scalar path
        }
        if (q8) {
            if (nrt == 1) OMPH_DEC_LAUNCH(true, 1);
            else if (nrt == 2) OMPH_DEC_LAUNCH(true, 2);
            else if (nrt == 3) OMPH_DEC_LAUNCH(true, 3);
            else OMPH_DEC_LAUNCH(true, 4);
        } else {
            if (nrt == 1) OMPH_DEC_LAUNCH(false, 1);
            else if (nrt == 2) OMPH_DEC_LAUNCH(false, 2);
            else if (nrt == 3) OMPH_DEC_LAUNCH(false, 3);
            else OMPH_DEC_LAUNCH(false, 4);
        }
#undef OMPH_DEC_LAUNCH
        if (!merge) {
            return hipGetLastError() == hipSuccess;
        }
        attention_gqa_merge_kernel<<<dim3((unsigned) tokens, (unsigned) nh), kGqaHd, 0, stream>>>(
            w, gate, out, static_cast<__half *>(out_f16), (int) nh, dsplits, v_rotated);
        return hipGetLastError() == hipSuccess;
    }
    const int tq = gqa_tq(tokens);
    const dim3 grid((unsigned) ((tokens + tq - 1) / tq), (unsigned) nkv, (unsigned) ns);
#define OMPH_GQA_LAUNCH(Q8, TQ)                                                                              \
    attention_gqa_kernel<Q8, TQ, G><<<grid, kGqaHd, 0, stream>>>(q, args, w, tokens, seq, (int) nh, (int) nkv, \
                                                              scale, splits, bps, per_query, (int) split0)
    if (q8) {
        if (tq == 4) {
            OMPH_GQA_LAUNCH(true, 4);
        } else if (tq == 2) {
            OMPH_GQA_LAUNCH(true, 2);
        } else {
            OMPH_GQA_LAUNCH(true, 1);
        }
    } else {
        if (tq == 4) {
            OMPH_GQA_LAUNCH(false, 4);
        } else if (tq == 2) {
            OMPH_GQA_LAUNCH(false, 2);
        } else {
            OMPH_GQA_LAUNCH(false, 1);
        }
    }
#undef OMPH_GQA_LAUNCH
    if (!merge) {
        return hipGetLastError() == hipSuccess;
    }
    attention_gqa_merge_kernel<<<dim3((unsigned) tokens, (unsigned) nh), kGqaHd, 0, stream>>>(
        w, gate, out, static_cast<__half *>(out_f16), (int) nh, splits, v_rotated);
    return hipGetLastError() == hipSuccess;
}

bool attention_gqa_range(const float * q, const KvCache & kv, const float * gate, float * out,
                         const int64_t tokens, const int64_t seq, const int64_t nh,
                         const int64_t nkv, const int64_t hd, const float scale,
                         const bool v_rotated, void * work, const size_t work_bytes,
                         hipStream_t stream, void * out_f16, const bool allow_wmma,
                         const int64_t key_chunk, const bool dec_wmma, const int64_t split0,
                         const int64_t nsplits, const bool merge) {
    if (nh <= 0 || nkv <= 0 || nh % nkv != 0) {
        return false;
    }
    const int64_t g = nh / nkv;
    if (g == kGqaGroup) {
        return attention_gqa_range_impl<kGqaGroup>(q, kv, gate, out, tokens, seq, nh, nkv, hd, scale,
                                                   v_rotated, work, work_bytes, stream, out_f16, allow_wmma,
                                                   key_chunk, dec_wmma, split0, nsplits, merge);
    }
    if (g == kGqaGroupMoe) {
        return attention_gqa_range_impl<kGqaGroupMoe>(q, kv, gate, out, tokens, seq, nh, nkv, hd, scale,
                                                      v_rotated, work, work_bytes, stream, out_f16, allow_wmma,
                                                      key_chunk, dec_wmma, split0, nsplits, merge);
    }
    return false;
}

bool attention_gqa(const float * q, const KvCache & kv, const float * gate, float * out,
                   const int64_t tokens, const int64_t seq, const int64_t nh, const int64_t nkv,
                   const int64_t hd, const float scale, const bool v_rotated, void * work,
                   const size_t work_bytes, hipStream_t stream, void * out_f16,
                   const bool allow_wmma, const int64_t key_chunk, const bool dec_wmma) {
    return attention_gqa_range(q, kv, gate, out, tokens, seq, nh, nkv, hd, scale, v_rotated, work,
                               work_bytes, stream, out_f16, allow_wmma, key_chunk, dec_wmma, 0, 0,
                               true);
}

} // namespace omph::kernels
