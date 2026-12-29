// Elementwise / reduction kernels for the naive path.
#include "kernels/elementwise.hh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>

namespace omph::kernels {
namespace {

constexpr int kBlock = 256;

__global__ void cast_f32_to_f16_kernel(const float * __restrict__ src, __half * __restrict__ dst,
                                       const long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2half(src[i]);
    }
}

// One block per row; blockDim.x must be a power of two.
__global__ void rms_norm_kernel(const float * __restrict__ x, const float * __restrict__ w,
                                float * __restrict__ y, const long long n, const float eps,
                                const float scale) {
    extern __shared__ float sdata[];
    const long long row = blockIdx.x;
    const float * xr = x + row * n;
    float * yr = y + row * n;

    float acc = 0.0f;
    for (long long i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        acc += v * v;
    }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if ((int) threadIdx.x < stride) {
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(sdata[0] / (float) n + eps);
    for (long long i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = xr[i] * inv * (w != nullptr ? w[i] : 1.0f) * scale;
    }
}

__global__ void add_inplace_kernel(float * __restrict__ x, const float * __restrict__ y,
                                   const long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += y[i];
    }
}

__global__ void add_out_kernel(const float * __restrict__ x, const float * __restrict__ y,
                               float * __restrict__ out, const long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] + y[i];
    }
}


// out = rms_norm(a + b) * w in f16, optionally also writing the f32 sum a + b
// (the residual stream). The activation only ever feeds a GEMV, so the f16
// output saves the f32 round trip; the fused add saves a launch per layer.
// The decode calls this with one row = one workgroup, so latency is the whole
// cost (#66): 1024 threads with float4 loads keep at most two vectors each in
// registers across the reduction, instead of 256 threads re-reading the row.
constexpr int kNormThreads = 1024;
constexpr int kNormVecs = 2;  // float4s per thread: rows up to 8192

__global__ __launch_bounds__(kNormThreads) void add_rms_norm_f16_kernel(
    const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ sum_out,
    const float * __restrict__ w, __half * __restrict__ y, __half * __restrict__ y_lo, const long long n,
    const float eps) {
    __shared__ float warp_sums[kNormThreads / 32];
    const long long row = blockIdx.x;
    const long long n4 = n / 4;
    const float4 * a4 = reinterpret_cast<const float4 *>(a + row * n);
    const float4 * b4 = b != nullptr ? reinterpret_cast<const float4 *>(b + row * n) : nullptr;
    float4 v[kNormVecs];
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormVecs; ++k) {
        const long long i = threadIdx.x + (long long) k * kNormThreads;
        if (i < n4) {
            float4 t = a4[i];
            if (b4 != nullptr) {
                const float4 u = b4[i];
                t.x += u.x;
                t.y += u.y;
                t.z += u.z;
                t.w += u.w;
            }
            v[k] = t;
            acc = fmaf(t.x, t.x, fmaf(t.y, t.y, fmaf(t.z, t.z, fmaf(t.w, t.w, acc))));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off);
    }
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    if (lane == 0) {
        warp_sums[warp] = acc;
    }
    __syncthreads();
    float tot = lane < kNormThreads / 32 ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tot += __shfl_xor(tot, off);
    }
    const float inv = 1.0f / sqrtf(tot / (float) n + eps);
    const float4 * w4 = reinterpret_cast<const float4 *>(w);
    float4 * s4 = sum_out != nullptr ? reinterpret_cast<float4 *>(sum_out + row * n) : nullptr;
    __half2 * y2 = reinterpret_cast<__half2 *>(y + row * n);
    __half2 * lo2 = y_lo != nullptr ? reinterpret_cast<__half2 *>(y_lo + row * n) : nullptr;
#pragma unroll
    for (int k = 0; k < kNormVecs; ++k) {
        const long long i = threadIdx.x + (long long) k * kNormThreads;
        if (i < n4) {
            if (s4 != nullptr) {
                s4[i] = v[k];
            }
            const float4 g = w4[i];
            const float4 o = {v[k].x * inv * g.x, v[k].y * inv * g.y, v[k].z * inv * g.z, v[k].w * inv * g.w};
            const __half2 h0 = __floats2half2_rn(o.x, o.y);
            const __half2 h1 = __floats2half2_rn(o.z, o.w);
            y2[2 * i] = h0;
            y2[2 * i + 1] = h1;
            if (lo2 != nullptr) {
                lo2[2 * i] = __floats2half2_rn(o.x - __low2float(h0), o.y - __high2float(h0));
                lo2[2 * i + 1] = __floats2half2_rn(o.z - __low2float(h1), o.w - __high2float(h1));
            }
        }
    }
}

__global__ void swiglu_f16_kernel(const float * __restrict__ x, const float * __restrict__ y,
                                  __half * __restrict__ out, const long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = x[i];
        out[i] = __float2half((g / (1.0f + expf(-g))) * y[i]);
    }
}

// One wave per block: each lane holds block / 32 values.
__global__ void q8_roundtrip_kernel(const __half * __restrict__ x, __half * __restrict__ out,
                                    const long long n_blocks, const int block) {
    const long long b = (long long) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= n_blocks) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const __half * xb = x + b * block;
    float amax = 0.0f;
    for (int i = lane; i < block; i += 32) {
        amax = fmaxf(amax, fabsf(__half2float(xb[i])));
    }
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, o));
    }
    const float d = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    for (int i = lane; i < block; i += 32) {
        const float q = fminf(fmaxf(rintf(__half2float(xb[i]) * id), -127.0f), 127.0f);
        out[b * block + i] = __float2half(q * d);
    }
}

// Each thread keeps the best key of a strided slice, the waves and then the
// workgroup reduce it, and one atomicMax per workgroup merges them.
constexpr int kArgmaxThreads = 1024;
constexpr int kArgmaxBlocks = 64;

__global__ __launch_bounds__(kArgmaxThreads) void argmax_kernel(const float * __restrict__ x,
                                                               const long long n,
                                                               unsigned long long * key) {
    __shared__ unsigned long long wbest[kArgmaxThreads / 32];
    unsigned long long best = 0;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const unsigned long long k = argmax_key_pack(x[i], (unsigned) i);
        best = k > best ? k : best;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_xor(best, off);
        best = o > best ? o : best;
    }
    if ((threadIdx.x & 31) == 0) {
        wbest[threadIdx.x >> 5] = best;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        best = wbest[threadIdx.x];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned long long o = __shfl_xor(best, off);
            best = o > best ? o : best;
        }
        if (threadIdx.x == 0) {
            atomicMax(key, best);
        }
    }
}

__global__ void wave_size_kernel(int * out) {
    if (threadIdx.x == 0) {
        *out = __builtin_amdgcn_wavefrontsize();
    }
}

} // namespace

bool argmax_f32(const float * x, const int64_t n, unsigned long long * key,
                hipStream_t stream) {
    if (x == nullptr || key == nullptr || n <= 0 || n >= (int64_t) 0xffffffffLL) {
        return false;
    }
    if (hipMemsetAsync(key, 0, sizeof(*key), stream) != hipSuccess) {
        return false;
    }
    argmax_kernel<<<kArgmaxBlocks, kArgmaxThreads, 0, stream>>>(x, (long long) n, key);
    return hipGetLastError() == hipSuccess;
}

int kernel_wave_size() {
    int * dev = nullptr;
    int host = 0;
    if (hipMalloc(&dev, sizeof(int)) != hipSuccess) {
        return 0;
    }
    wave_size_kernel<<<1, 64, 0, nullptr>>>(dev);
    const bool ok = hipGetLastError() == hipSuccess &&
                    hipMemcpy(&host, dev, sizeof(int), hipMemcpyDeviceToHost) == hipSuccess;
    (void) hipFree(dev);
    return ok ? host : 0;
}

bool cast_f32_to_f16(const float * src, void * dst, const int64_t n, hipStream_t stream) {
    if (src == nullptr || dst == nullptr || n <= 0) {
        return false;
    }
    const long long grid = (n + kBlock - 1) / kBlock;
    cast_f32_to_f16_kernel<<<(unsigned) grid, kBlock, 0, stream>>>(
        src, reinterpret_cast<__half *>(dst), (long long) n);
    return hipGetLastError() == hipSuccess;
}

bool rms_norm(const float * x, const float * w, float * y, const int64_t rows, const int64_t n,
              const float eps, const float scale, hipStream_t stream) {
    if (x == nullptr || y == nullptr || rows <= 0 || n <= 0) {
        return false;
    }
    rms_norm_kernel<<<(unsigned) rows, kBlock, kBlock * sizeof(float), stream>>>(
        x, w, y, (long long) n, eps, scale);
    return hipGetLastError() == hipSuccess;
}

bool add_inplace(float * x, const float * y, const int64_t n, hipStream_t stream) {
    if (x == nullptr || y == nullptr || n <= 0) {
        return false;
    }
    add_inplace_kernel<<<(unsigned) ((n + kBlock - 1) / kBlock), kBlock, 0, stream>>>(x, y,
                                                                                      (long long) n);
    return hipGetLastError() == hipSuccess;
}

bool add_out(const float * x, const float * y, float * out, const int64_t n, hipStream_t stream) {
    if (x == nullptr || y == nullptr || out == nullptr || n <= 0) {
        return false;
    }
    add_out_kernel<<<(unsigned) ((n + kBlock - 1) / kBlock), kBlock, 0, stream>>>(x, y, out,
                                                                                  (long long) n);
    return hipGetLastError() == hipSuccess;
}

bool add_rms_norm_f16(const float * a, const float * b, float * sum_out, const float * w,
                      void * y_f16, const int64_t rows, const int64_t n, const float eps,
                      hipStream_t stream, void * y_lo_f16) {
    if (a == nullptr || w == nullptr || y_f16 == nullptr || rows <= 0 || n <= 0 || n % 4 != 0 ||
        n > 4LL * kNormThreads * kNormVecs) {
        return false;
    }
    add_rms_norm_f16_kernel<<<(unsigned) rows, kNormThreads, 0, stream>>>(
        a, b, sum_out, w, reinterpret_cast<__half *>(y_f16), reinterpret_cast<__half *>(y_lo_f16), (long long) n,
        eps);
    return hipGetLastError() == hipSuccess;
}

bool swiglu_f16(const float * x, const float * y, void * out_f16, const int64_t n,
                hipStream_t stream) {
    if (x == nullptr || y == nullptr || out_f16 == nullptr || n <= 0) {
        return false;
    }
    swiglu_f16_kernel<<<(unsigned) ((n + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
        x, y, reinterpret_cast<__half *>(out_f16), (long long) n);
    return hipGetLastError() == hipSuccess;
}

bool q8_roundtrip_f16(const void * x, void * out, const int64_t rows, const int64_t k, const int block,
                      hipStream_t stream) {
    if (x == nullptr || out == nullptr || rows <= 0 || block < 32 || block % 32 != 0 || k % block != 0) {
        return false;
    }
    const long long n_blocks = rows * k / block;
    q8_roundtrip_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, stream>>>(
        reinterpret_cast<const __half *>(x), reinterpret_cast<__half *>(out), n_blocks, block);
    return hipGetLastError() == hipSuccess;
}

// --- qwen4exp (#573) ---

namespace {

// One block per (token, stream): the rms over `ne` values and the gamma.
__global__ void hc_norm_kernel(const float * __restrict__ x, const float * __restrict__ w,
                               float * __restrict__ out, const long long ne, const long long hc,
                               const float eps) {
    extern __shared__ float sdata[];
    const long long row = blockIdx.x;
    const long long stream = row % hc;
    const float * xr = x + row * ne;
    float * yr = out + row * ne;
    const float * wr = w + stream * ne;

    float acc = 0.0f;
    for (long long i = threadIdx.x; i < ne; i += blockDim.x) {
        acc += xr[i] * xr[i];
    }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if ((int) threadIdx.x < stride) {
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(sdata[0] / (float) ne + eps);
    for (long long i = threadIdx.x; i < ne; i += blockDim.x) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

__global__ void hc_gated_mean_kernel(const float * __restrict__ x, const float * __restrict__ gate,
                                     __half * __restrict__ y, __half * __restrict__ y_lo, const long long ne,
                                     const long long hc) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long t = blockIdx.y;
    for (long long d = i; d < ne; d += (long long) blockDim.x * gridDim.x) {
        float acc = 0.0f;
        for (long long s = 0; s < hc; ++s) {
            const long long k = (t * hc + s) * ne + d;
            acc += x[k] / (1.0f + expf(-gate[k]));
        }
        const float v = acc / (float) hc;
        const __half h = __float2half(v);
        y[t * ne + d] = h;
        y_lo[t * ne + d] = __float2half(v - __half2float(h));
    }
}

__global__ void hc_combine_kernel(float * __restrict__ res, const float * __restrict__ blk,
                                  const float * __restrict__ inject, const long long ne,
                                  const long long hc) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long t = blockIdx.y;
    for (long long d = i; d < ne; d += (long long) blockDim.x * gridDim.x) {
        const float b = blk[t * ne + d];
        for (long long s = 0; s < hc; ++s) {
            const float w = 2.0f / (1.0f + expf(-inject[t * hc + s]));
            float & r = res[(t * hc + s) * ne + d];
            r = fmaf(b, w, r);  // as hc_pre_kernel's
        }
    }
}

__global__ void ple_gate_kernel(const float * __restrict__ s, float * __restrict__ gate,
                                const long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = s[i];
        const float mag = sqrtf(fmaxf(fabsf(v), 1e-6f));
        const float sign = v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f);
        gate[i] = 1.0f / (1.0f + expf(-sign * mag));
    }
}

__global__ void ple_conv_add_kernel(const float * __restrict__ padded, const float * __restrict__ w,
                                    const float * __restrict__ hidden, const float * __restrict__ gated,
                                    float * __restrict__ out, const long long hist,
                                    const long long channels, const int kern, const int dil) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long t = blockIdx.y;
    for (long long c = i; c < channels; c += (long long) blockDim.x * gridDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < kern; ++k) {
            const long long row = hist + t - (long long) (kern - 1 - k) * dil;
            // the GGUF kernel is [kern, 1, channels]: tap k of channel c is
            // at c*kern + k (llama.cpp's im2col layout, #573)
            acc += w[c * (long long) kern + k] * padded[row * channels + c];
        }
        const float silu = acc / (1.0f + expf(-acc));
        const long long o = t * channels + c;
        out[o] = hidden[o] + gated[o] + silu;
    }
}

} // namespace

bool hc_norm(const float * x, const float * w, float * out, const int64_t tokens, const int64_t ne,
             const int64_t hc, const float eps, hipStream_t stream) {
    if (x == nullptr || w == nullptr || out == nullptr || tokens <= 0 || ne <= 0 || hc <= 0) {
        return false;
    }
    hc_norm_kernel<<<(unsigned) (tokens * hc), kBlock, kBlock * sizeof(float), stream>>>(
        x, w, out, (long long) ne, (long long) hc, eps);
    return hipGetLastError() == hipSuccess;
}

bool hc_gated_mean(const float * x, const float * gate, void * y_f16, void * y_lo_f16, const int64_t tokens,
                   const int64_t ne, const int64_t hc, hipStream_t stream) {
    if (x == nullptr || gate == nullptr || y_f16 == nullptr || y_lo_f16 == nullptr || tokens <= 0 || ne <= 0 || hc <= 0) {
        return false;
    }
    const unsigned gx = (unsigned) std::min<int64_t>((ne + kBlock - 1) / kBlock, 64);
    const dim3 grid(gx, (unsigned) tokens);
    hc_gated_mean_kernel<<<grid, kBlock, 0, stream>>>(x, gate, reinterpret_cast<__half *>(y_f16),
                                                      reinterpret_cast<__half *>(y_lo_f16), (long long) ne,
                                                      (long long) hc);
    return hipGetLastError() == hipSuccess;
}

bool hc_combine(float * res, const float * blk, const float * inject, const int64_t tokens,
                const int64_t ne, const int64_t hc, hipStream_t stream) {
    if (res == nullptr || blk == nullptr || inject == nullptr || tokens <= 0 || ne <= 0 || hc <= 0) {
        return false;
    }
    const unsigned gx = (unsigned) std::min<int64_t>((ne + kBlock - 1) / kBlock, 64);
    const dim3 grid(gx, (unsigned) tokens);
    hc_combine_kernel<<<grid, kBlock, 0, stream>>>(res, blk, inject, (long long) ne,
                                                   (long long) hc);
    return hipGetLastError() == hipSuccess;
}

bool ple_gate(const float * s, float * gate, const int64_t n, hipStream_t stream) {
    if (s == nullptr || gate == nullptr || n <= 0) {
        return false;
    }
    ple_gate_kernel<<<(unsigned) ((n + kBlock - 1) / kBlock), kBlock, 0, stream>>>(s, gate,
                                                                                  (long long) n);
    return hipGetLastError() == hipSuccess;
}

bool ple_conv_add(const float * padded, const float * w, const float * hidden,
                  const float * gated, float * out, const int64_t tokens, const int64_t hist,
                  const int64_t channels, const int64_t kern, const int64_t dil,
                  hipStream_t stream) {
    if (padded == nullptr || w == nullptr || hidden == nullptr || gated == nullptr || out == nullptr ||
        tokens <= 0 || hist <= 0 || channels <= 0 || kern <= 0 || dil <= 0) {
        return false;
    }
    const unsigned gx = (unsigned) std::min<int64_t>((channels + kBlock - 1) / kBlock, 64);
    const dim3 grid(gx, (unsigned) tokens);
    ple_conv_add_kernel<<<grid, kBlock, 0, stream>>>(padded, w, hidden, gated, out,
                                                     (long long) hist, (long long) channels,
                                                     (int) kern, (int) dil);
    return hipGetLastError() == hipSuccess;
}

// --- qwen4exp helpers ---

namespace {

__global__ void hc_broadcast_kernel(const float * __restrict__ x, float * __restrict__ out,
                                    const long long ne, const long long hc) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long t = blockIdx.y;
    for (long long d = i; d < ne; d += (long long) blockDim.x * gridDim.x) {
        const float v = x[t * ne + d];
        for (long long s = 0; s < hc; ++s) {
            out[(t * hc + s) * ne + d] = v;
        }
    }
}

__global__ void silu_f16_kernel(const float * __restrict__ x, __half * __restrict__ out,
                                const long long n, const float scale) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i] * scale;
        out[i] = __float2half(v / (1.0f + expf(-v)));
    }
}

// One block per (token, stream): a reduction over ne.
__global__ void hc_dot_kernel(const float * __restrict__ a, const float * __restrict__ b,
                              float * __restrict__ out, const long long ne, const long long hc,
                              const float scale) {
    extern __shared__ float sdata[];
    const long long row = blockIdx.x;  // t * hc + s
    const float * ar = a + row * ne;
    const float * br = b + row * ne;
    float acc = 0.0f;
    for (long long i = threadIdx.x; i < ne; i += blockDim.x) {
        acc += ar[i] * br[i];
    }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if ((int) threadIdx.x < stride) {
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[row] = sdata[0] * scale;
    }
}

__global__ void ple_broadcast_gate_kernel(const float * __restrict__ v,
                                          const float * __restrict__ gate,
                                          float * __restrict__ out, const long long ne,
                                          const long long hc) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long t = blockIdx.y;
    for (long long d = i; d < ne; d += (long long) blockDim.x * gridDim.x) {
        const float value = v[t * ne + d];
        for (long long s = 0; s < hc; ++s) {
            out[(t * hc + s) * ne + d] = value * gate[t * hc + s];
        }
    }
}

} // namespace

bool hc_broadcast(const float * x, float * out, const int64_t tokens, const int64_t ne,
                  const int64_t hc, hipStream_t stream) {
    if (x == nullptr || out == nullptr || tokens <= 0 || ne <= 0 || hc <= 0) {
        return false;
    }
    const unsigned gx = (unsigned) std::min<int64_t>((ne + kBlock - 1) / kBlock, 64);
    const dim3 grid(gx, (unsigned) tokens);
    hc_broadcast_kernel<<<grid, kBlock, 0, stream>>>(x, out, (long long) ne, (long long) hc);
    return hipGetLastError() == hipSuccess;
}

bool silu_f16(const float * x, void * out, const int64_t n, const float scale, hipStream_t stream) {
    if (x == nullptr || out == nullptr || n <= 0) {
        return false;
    }
    silu_f16_kernel<<<(unsigned) ((n + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
        x, reinterpret_cast<__half *>(out), (long long) n, scale);
    return hipGetLastError() == hipSuccess;
}

bool hc_dot(const float * a, const float * b, float * out, const int64_t tokens, const int64_t ne,
            const int64_t hc, const float scale, hipStream_t stream) {
    if (a == nullptr || b == nullptr || out == nullptr || tokens <= 0 || ne <= 0 || hc <= 0) {
        return false;
    }
    hc_dot_kernel<<<(unsigned) (tokens * hc), kBlock, kBlock * sizeof(float), stream>>>(
        a, b, out, (long long) ne, (long long) hc, scale);
    return hipGetLastError() == hipSuccess;
}

// One workgroup per token, 1024 threads with two float4 of the hc*ne = 8192
// values each: index i = tid + 1024 k is stream i / 512.
constexpr int kHcThreads = 1024;
constexpr int kHcStreams = 4;
constexpr int kHcEmbd = 2048;

__global__ __launch_bounds__(kHcThreads) void hc_pre_kernel(
    float * __restrict__ x, const float * __restrict__ blk, const float * __restrict__ gamma,
    const float * __restrict__ inject, float * __restrict__ inj, float * __restrict__ xn,
    __half * __restrict__ xn16, const float eps) {
    constexpr int kWaves = kHcThreads / 32;
    constexpr int kV = kHcEmbd / 4;  // float4 per stream
    __shared__ float part[kWaves][kHcStreams];
    const long long t = blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    float4 * x4 = reinterpret_cast<float4 *>(x + t * kHcStreams * kHcEmbd);
    const float4 * g4 = reinterpret_cast<const float4 *>(gamma);
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k * kHcThreads;
        v[k] = x4[i];
        if (blk != nullptr) {
            const float4 b = reinterpret_cast<const float4 *>(blk + t * kHcEmbd)[i % kV];
            const float w = 2.0f / (1.0f + expf(-inj[t * kHcStreams + i / kV]));
            v[k] = {fmaf(b.x, w, v[k].x), fmaf(b.y, w, v[k].y), fmaf(b.z, w, v[k].z), fmaf(b.w, w, v[k].w)};
            x4[i] = v[k];
        }
        float s = v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_xor(s, off);
        }
        if (lane == 0) {
            part[wave][k] = s;
        }
    }
    __syncthreads();
    // threads 0..511 hold streams 0 and 2, the others 1 and 3: 16 waves each
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        float s = lane < kWaves / 2 ? part[(wave & (kWaves / 2)) + lane][k] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_xor(s, off);
        }
        const float inv = 1.0f / sqrtf(s / (float) kHcEmbd + eps);
        const int i = tid + k * kHcThreads;
        const float4 g = g4[i];
        v[k] = {v[k].x * inv * g.x, v[k].y * inv * g.y, v[k].z * inv * g.z, v[k].w * inv * g.w};
        reinterpret_cast<float4 *>(xn + t * kHcStreams * kHcEmbd)[i] = v[k];
        __half2 * h = reinterpret_cast<__half2 *>(xn16 + t * kHcStreams * kHcEmbd) + 2 * i;
        h[0] = __floats2half2_rn(v[k].x, v[k].y);
        h[1] = __floats2half2_rn(v[k].z, v[k].w);
    }
    if (inject == nullptr) {
        return;
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < kHcStreams; ++s) {
        const float4 * w4 = reinterpret_cast<const float4 *>(inject + (long long) s * kHcStreams * kHcEmbd);
        float d = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float4 w = w4[tid + k * kHcThreads];
            d += w.x * v[k].x + w.y * v[k].y + w.z * v[k].z + w.w * v[k].w;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            d += __shfl_xor(d, off);
        }
        if (lane == 0) {
            part[wave][s] = d;
        }
    }
    __syncthreads();
    if (wave == 0) {
#pragma unroll
        for (int s = 0; s < kHcStreams; ++s) {
            float d = part[lane][s];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d += __shfl_xor(d, off);
            }
            if (lane == 0) {
                inj[t * kHcStreams + s] = d / (float) kHcStreams;
            }
        }
    }
}

bool hc_pre(float * x, const float * blk, const float * gamma, const float * inject, float * inj, float * xn,
            void * xn_f16, const int64_t tokens, const int64_t ne, const int64_t hc, const float eps,
            hipStream_t stream) {
    if (x == nullptr || gamma == nullptr || xn == nullptr || xn_f16 == nullptr || tokens <= 0 ||
        ((blk != nullptr || inject != nullptr) && inj == nullptr) || ne != kHcEmbd || hc != kHcStreams) {
        return false;
    }
    hc_pre_kernel<<<(unsigned) tokens, kHcThreads, 0, stream>>>(x, blk, gamma, inject, inj, xn,
                                                                reinterpret_cast<__half *>(xn_f16), eps);
    return hipGetLastError() == hipSuccess;
}

__global__ void qwen4_eh_input_kernel(const float * __restrict__ embed, const float * __restrict__ h,
                                      const float * __restrict__ enorm, const float * __restrict__ hnorm,
                                      __half * __restrict__ cat, const long long ne, const long long hc,
                                      const float eps) {
    __shared__ float red[2][8];
    const long long t = blockIdx.x;
    const int tid = (int) threadIdx.x;
    float se = 0.0f;
    float sh = 0.0f;
    const long long hn = ne * hc;
    for (long long i = tid; i < ne; i += blockDim.x) {
        const float e = embed[t * ne + i];
        se += e * e;
        const float hv = h[t * hn + i];
        sh += hv * hv;
    }
    for (long long i = ne + tid; i < hn; i += blockDim.x) {
        const float hv = h[t * hn + i];
        sh += hv * hv;
    }
    // block reduction of both sums
    const int wave = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        se += __shfl_xor(se, off);
        sh += __shfl_xor(sh, off);
    }
    if (lane == 0) {
        red[0][wave] = se;
        red[1][wave] = sh;
    }
    __syncthreads();
    float te = 0.0f;
    float th = 0.0f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) {
        te += red[0][i];
        th += red[1][i];
    }
    const float inv_e = rsqrtf(te / (float) ne + eps);
    const float inv_h = rsqrtf(th / (float) hn + eps);
    __half * row = cat + t * hc * 2 * ne;
    for (long long i = tid; i < ne; i += blockDim.x) {
        const float e = embed[t * ne + i] * inv_e * enorm[i];
        for (long long s = 0; s < hc; ++s) {
            row[(s * 2) * ne + i] = __float2half(e);
        }
    }
    for (long long i = tid; i < hn; i += blockDim.x) {
        const long long s = i / ne;
        const long long d = i - s * ne;
        const float hv = h[t * hn + i] * inv_h * hnorm[i];
        row[(s * 2 + 1) * ne + d] = __float2half(hv);
    }
}

bool qwen4_eh_input(const float * embed, const float * h, const float * enorm,
                    const float * hnorm, void * cat_f16, const int64_t tokens, const int64_t ne,
                    const int64_t hc, const float eps, hipStream_t stream) {
    if (embed == nullptr || h == nullptr || enorm == nullptr || hnorm == nullptr ||
        cat_f16 == nullptr || tokens <= 0 || ne <= 0 || hc <= 0) {
        return false;
    }
    qwen4_eh_input_kernel<<<(unsigned) tokens, 256, 0, stream>>>(
        embed, h, enorm, hnorm, reinterpret_cast<__half *>(cat_f16), (long long) ne, (long long) hc,
        eps);
    return hipGetLastError() == hipSuccess;
}

bool ple_broadcast_gate(const float * v, const float * gate, float * out, const int64_t tokens,
                        const int64_t ne, const int64_t hc, hipStream_t stream) {
    if (v == nullptr || gate == nullptr || out == nullptr || tokens <= 0 || ne <= 0 || hc <= 0) {
        return false;
    }
    const unsigned gx = (unsigned) std::min<int64_t>((ne + kBlock - 1) / kBlock, 64);
    const dim3 grid(gx, (unsigned) tokens);
    ple_broadcast_gate_kernel<<<grid, kBlock, 0, stream>>>(v, gate, out, (long long) ne,
                                                           (long long) hc);
    return hipGetLastError() == hipSuccess;
}

} // namespace omph::kernels
