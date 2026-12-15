// SquatchServe CUDA kernels.
//
// Each kernel implements one Backend op with the rounding points written in
// squatchserve-core/src/backend.rs: activations are bf16, every listed
// intermediate is rounded to bf16 (round to nearest even, __float2bfloat16_rn),
// sums are float32. Simple, readable kernels first; speed comes later.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

// Blackwell's own FP8 conversion: built into code for compute capability
// 12.0 and up (in this build, GB10's sm_121a); the RTX 3090 image and the
// portable compute_80 PTX keep the bit-twiddling version. Every E4M3 value is an FP16 value, so this
// is exact too and gives the same bits.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define SS_NATIVE_FP8 1
// two E4M3 bytes (low byte first) -> two floats (low byte in .x)
__device__ __forceinline__ float2 e4m3x2_f2(uint32_t two) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((unsigned short)(two & 0xFFFFu)));
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
#endif

// FP8 E4M3 (fn) -> float, exact.
__device__ __forceinline__ float fp8_e4m3(uint8_t b) {
#ifdef SS_NATIVE_FP8
    return e4m3x2_f2(b).x;
#else
    uint32_t sign = b >> 7, exp = (b >> 3) & 0xF, man = b & 0x7;
    float mag;
    if (exp == 0xF && man == 0x7) mag = __int_as_float(0x7fc00000);
    else if (exp == 0) mag = (float)man * (1.0f / 512.0f);
    else mag = __int_as_float(((exp + 120) << 23) | (man << 20));
    return sign ? -mag : mag;
#endif
}

// Blackwell's own FP4 conversion. Built only into arch-specific sm_120a/sm_121a
// code (in this build, GB10's sm_121a); the RTX 3090 image (sm_86) and the portable
// compute_80 PTX keep the bit-twiddling e2m1f in fused.cu. Every E2M1 value is
// an FP16 value, so the conversion is exact and the kernels give the same
// bits either way (checked by the native_kernels_match_portable test).
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define SS_NATIVE_FP4 1
// two E2M1 values (one byte, low nibble first) -> two floats (low nibble in .x)
__device__ __forceinline__ float2 e2m1x2_f2(uint32_t byte) {
    uint32_t h;
    asm("{\n\t.reg .b8 t;\n\tcvt.u8.u32 t, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, t;\n\t}" : "=r"(h) : "r"(byte));
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
#endif

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// Sum over the block (blockDim.x a multiple of 32, <= 1024). All threads get the result.
__device__ float block_sum(float v) {
    __shared__ float part[32];
    __shared__ float total;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < (int)(blockDim.x >> 5)) ? part[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) total = s;
    }
    __syncthreads();
    float r = total;
    __syncthreads();
    return r;
}

// One block per value head; thread j owns column j of the state (DK values in registers).
// qkv row: q[hk*DK] | k[hk*DK] | v[hv*dv]
template <int DK>
__device__ void delta_rule_impl(bf16* out, const bf16* qkv, const float* g, const bf16* beta, float* state, int n, int hk, int hv, int dv) {
    int h = blockIdx.x, j = threadIdx.x;
    int ratio = hv / hk, kh = h / ratio;
    int cols = 2 * hk * DK + hv * dv;
    __shared__ float qs[DK], ks[DK];
    float s[DK];
    float* st = state + (size_t)h * DK * dv;
#pragma unroll
    for (int i = 0; i < DK; i++) s[i] = (j < dv) ? st[(size_t)i * dv + j] : 0.0f;
    float scale = rsqrtf((float)DK);
    for (int t = 0; t < n; t++) {
        const bf16* row = qkv + (size_t)t * cols;
        // l2 norms of q and k (blockDim >= DK)
        float qv = 0.0f, kv = 0.0f;
        if (j < DK) { qv = b2f(row[kh * DK + j]); kv = b2f(row[hk * DK + kh * DK + j]); }
        float qn = block_sum(qv * qv), kn = block_sum(kv * kv);
        if (j < DK) {
            qs[j] = qv * rsqrtf(qn + 1e-6f) * scale;
            ks[j] = kv * rsqrtf(kn + 1e-6f);
        }
        __syncthreads();
        if (j < dv) {
            float decay = expf(g[(size_t)t * hv + h]);
            float b = b2f(beta[(size_t)t * hv + h]);
            float v = b2f(row[2 * hk * DK + h * dv + j]);
            float m = 0.0f;
#pragma unroll
            for (int i = 0; i < DK; i++) { s[i] *= decay; m += s[i] * ks[i]; }
            float delta = (v - m) * b;
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < DK; i++) { s[i] += ks[i] * delta; o += s[i] * qs[i]; }
            out[(size_t)t * hv * dv + (size_t)h * dv + j] = f2b(o);
        }
        __syncthreads();
    }
    if (j < dv) {
#pragma unroll
        for (int i = 0; i < DK; i++) st[(size_t)i * dv + j] = s[i];
    }
}


extern "C" {

// ---------------------------------------------------------------- copies

__global__ void embedding(bf16* out, const bf16* table, const uint32_t* ids, int n, int d) {
    int r = blockIdx.x;
    const bf16* src = table + (size_t)ids[r] * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) out[(size_t)r * d + i] = src[i];
}

__global__ void strided_cols(bf16* out, const bf16* x, int n, int cols, int groups, int stride, int offset, int len) {
    size_t total = (size_t)n * groups * len;
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < total; k += (size_t)gridDim.x * blockDim.x) {
        size_t r = k / (groups * len);
        int rem = k % (groups * len);
        int g = rem / len, i = rem % len;
        out[k] = x[r * cols + (size_t)g * stride + offset + i];
    }
}

__global__ void tile_cols(bf16* out, const bf16* x, int n, int d, int times) {
    size_t total = (size_t)n * d * times;
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < total; k += (size_t)gridDim.x * blockDim.x) {
        size_t r = k / ((size_t)d * times);
        int i = (k % ((size_t)d * times)) % d;
        out[k] = x[r * d + i];
    }
}

__global__ void f32_to_bf16(bf16* out, const float* x, size_t n) {
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < n; k += (size_t)gridDim.x * blockDim.x) out[k] = f2b(x[k]);
}

__global__ void bf16_to_f32(float* out, const bf16* x, size_t n) {
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < n; k += (size_t)gridDim.x * blockDim.x) out[k] = b2f(x[k]);
}

// rows[i] of x -> out row i (gather), or out row idx[i] <- x row i (scatter).
__global__ void gather_rows(bf16* out, const bf16* x, const uint32_t* idx, int n, int cols) {
    int r = blockIdx.x;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) out[(size_t)r * cols + i] = x[(size_t)idx[r] * cols + i];
}
__global__ void scatter_rows(bf16* out, const bf16* x, const uint32_t* idx, int n, int cols) {
    int r = blockIdx.x;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) out[(size_t)idx[r] * cols + i] = x[(size_t)r * cols + i];
}

// ---------------------------------------------------------------- norms

// One block per (row, group). y = rb(x * rsqrt(mean(x^2)+eps) * (w (+1)))
__global__ void rms_norm(bf16* out, const bf16* x, const bf16* w, int cols, int group, int wlen, float eps, int unit_offset) {
    int groups = cols / group;
    size_t row = blockIdx.x / groups;
    int g = blockIdx.x % groups;
    const bf16* xs = x + row * cols + (size_t)g * group;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) { float v = b2f(xs[i]); ss += v * v; }
    ss = block_sum(ss);
    float inv = rsqrtf(ss / (float)group + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        int col = g * group + i;
        float wi = b2f(w[col % wlen]);
        if (unit_offset) wi += 1.0f;
        out[row * cols + col] = f2b(b2f(xs[i]) * inv * wi);
    }
}

// n = rb(x*rsqrt(mean+eps)); y = rb(rb(w*n) * sigmoid(z))
__global__ void gated_rms_norm(bf16* out, const bf16* x, const bf16* z, const bf16* w, int cols, int group, int wlen, float eps) {
    int groups = cols / group;
    size_t row = blockIdx.x / groups;
    int g = blockIdx.x % groups;
    size_t base = row * cols + (size_t)g * group;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) { float v = b2f(x[base + i]); ss += v * v; }
    ss = block_sum(ss);
    float inv = rsqrtf(ss / (float)group + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        int col = g * group + i;
        float nrm = rb(b2f(x[base + i]) * inv);
        float a = rb(b2f(w[col % wlen]) * nrm);
        out[base + i] = f2b(a * sigmoid_f(b2f(z[base + i])));
    }
}

// ---------------------------------------------------------------- elementwise

// op: 0 silu, 1 sigmoid, 2 scale by c
__global__ void unary(bf16* out, const bf16* x, size_t n, int op, float c) {
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < n; k += (size_t)gridDim.x * blockDim.x) {
        float v = b2f(x[k]);
        float r = op == 0 ? silu_f(v) : (op == 1 ? sigmoid_f(v) : v * c);
        out[k] = f2b(r);
    }
}

// op: 0 add, 1 mul. bcast: 0 same shape, 1 b is one value per row
__global__ void binary(bf16* out, const bf16* a, const bf16* b, size_t n, int cols, int op, int bcast) {
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < n; k += (size_t)gridDim.x * blockDim.x) {
        float x = b2f(a[k]);
        float y = bcast ? b2f(b[k / cols]) : b2f(b[k]);
        out[k] = f2b(op == 0 ? x + y : x * y);
    }
}

__global__ void swiglu(bf16* out, const bf16* g, const bf16* u, size_t n) {
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < n; k += (size_t)gridDim.x * blockDim.x)
        out[k] = f2b(rb(silu_f(b2f(g[k]))) * b2f(u[k]));
}

// y[r, i] = rb( sum_s rb(w*x) / S )
__global__ void hc_mix(bf16* out, const bf16* x, const bf16* w, int n, int streams, int d) {
    size_t total = (size_t)n * d;
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < total; k += (size_t)gridDim.x * blockDim.x) {
        size_t r = k / d;
        int i = k % d;
        float acc = 0.0f;
        for (int s = 0; s < streams; s++) {
            size_t idx = r * (size_t)streams * d + (size_t)s * d + i;
            acc += rb(b2f(w[idx]) * b2f(x[idx]));
        }
        out[k] = f2b(acc / (float)streams);
    }
}

// y_s = rb(hyper_s + rb(h * iw[s]))
__global__ void hc_inject(bf16* out, const bf16* hyper, const bf16* h, const bf16* iw, int n, int streams, int d) {
    size_t total = (size_t)n * streams * d;
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < total; k += (size_t)gridDim.x * blockDim.x) {
        size_t r = k / ((size_t)streams * d);
        int rem = k % ((size_t)streams * d);
        int s = rem / d, i = rem % d;
        out[k] = f2b(b2f(hyper[k]) + rb(b2f(h[r * d + i]) * b2f(iw[r * streams + s])));
    }
}

// ---------------------------------------------------------------- convolution

// u = state rows ++ x rows; y[t,c] = rb(sum_j w[c,j] * u[t + j*dil, c]); optional rb(silu(y))
__global__ void conv1d_causal(bf16* out, const bf16* x, const bf16* w, const bf16* state, int n, int c, int k, int dil, int do_silu) {
    int hist = (k - 1) * dil;
    size_t total = (size_t)n * c;
    for (size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        int t = idx / c, ch = idx % c;
        float acc = 0.0f;
        for (int j = 0; j < k; j++) {
            int ui = t + j * dil;
            float u = ui < hist ? b2f(state[(size_t)ui * c + ch]) : b2f(x[(size_t)(ui - hist) * c + ch]);
            acc += b2f(w[(size_t)ch * k + j]) * u;
        }
        float v = rb(acc);
        out[idx] = f2b(do_silu ? silu_f(v) : v);
    }
}

// new_state[r] = u[n + r] for r < hist (u = old state ++ x); written to a separate buffer
__global__ void conv_state_next(bf16* next, const bf16* x, const bf16* state, int n, int c, int hist) {
    size_t total = (size_t)hist * c;
    for (size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        int r = idx / c, ch = idx % c;
        int ui = n + r;
        next[idx] = ui < hist ? state[(size_t)ui * c + ch] : x[(size_t)(ui - hist) * c + ch];
    }
}

// ---------------------------------------------------------------- DeltaNet

__global__ void deltanet_gates(float* g, bf16* beta, const bf16* a, const bf16* b, const bf16* a_log, const bf16* dt_bias, int n, int h) {
    int total = n * h;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < total; k += gridDim.x * blockDim.x) {
        int i = k % h;
        float x = b2f(a[k]) + b2f(dt_bias[i]);
        float sp = x > 20.0f ? x : log1pf(expf(x));
        g[k] = -expf(b2f(a_log[i])) * sp;
        beta[k] = f2b(sigmoid_f(b2f(b[k])));
    }
}

__global__ void __launch_bounds__(128) delta_rule_128(bf16* out, const bf16* qkv, const float* g, const bf16* beta, float* state, int n, int hk, int hv, int dv) {
    delta_rule_impl<128>(out, qkv, g, beta, state, n, hk, hv, dv);
}

// ---------------------------------------------------------------- rotary

// angle = f32(pos) * inv_freq[j] (float); c = rb(cos(angle)), s = rb(sin(angle)) (computed in double, then float)
__global__ void rope(bf16* out, const bf16* x, const uint32_t* pos, const float* inv_freq, int n, int heads, int hd, int rot) {
    int half = rot / 2;
    size_t total = (size_t)n * heads * hd;
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < total; k += (size_t)gridDim.x * blockDim.x) {
        size_t r = k / ((size_t)heads * hd);
        int d = k % hd;
        size_t base = k - d;
        if (d >= rot) { out[k] = x[k]; continue; }
        int jj = d < half ? d : d - half;
        float ang = (float)pos[r] * inv_freq[jj];
        float c = rb((float)cos((double)ang)), s = rb((float)sin((double)ang));
        float x1 = b2f(x[base + jj]), x2 = b2f(x[base + jj + half]);
        float y = d < half ? rb(rb(x1 * c) + rb(-x2 * s)) : rb(rb(x2 * c) + rb(x1 * s));
        out[k] = f2b(y);
    }
}

__global__ void mean_rows(bf16* out, const bf16* x, int nout, int c, int group) {
    size_t total = (size_t)nout * c;
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < total; k += (size_t)gridDim.x * blockDim.x) {
        size_t r = k / c;
        int i = k % c;
        float acc = 0.0f;
        for (int g = 0; g < group; g++) acc += b2f(x[(r * group + g) * c + i]);
        out[k] = f2b(acc / (float)group);
    }
}

// ---------------------------------------------------------------- DFlash2 drafter

// out[:, col0 .. col0+c] = x (x is [n, c], out is [n, ld]): an exact copy.
__global__ void concat_part(bf16* out, const bf16* x, int n, int c, int ld, int col0) {
    size_t total = (size_t)n * c;
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < total; k += (size_t)gridDim.x * blockDim.x) {
        size_t r = k / c;
        int i = k % c;
        out[r * ld + col0 + i] = x[k];
    }
}

// Two-tap grouped convolution over the rows of one block (see
// Backend::block_conv2): y[t,c] = rb(sum_o (base[o,c] + dk[t, col + o*G + c/group]) * x[t-o,c]),
// float32, x[-1] = 0.
__global__ void block_conv2(bf16* out, const bf16* x, const bf16* base, const bf16* dk, int n, int c, int ldk, int col, int group) {
    int g = c / group;
    size_t total = (size_t)n * c;
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < total; k += (size_t)gridDim.x * blockDim.x) {
        int t = k / c;
        int ch = k % c;
        const bf16* d = dk + (size_t)t * ldk + col;
        float k0 = b2f(base[ch]) + b2f(d[ch / group]);
        // separate roundings, no fused multiply-add (as the host fallback)
        float s = __fmul_rn(k0, b2f(x[k]));
        if (t > 0) {
            float k1 = b2f(base[c + ch]) + b2f(d[g + ch / group]);
            s = __fadd_rn(s, __fmul_rn(k1, b2f(x[k - c])));
        }
        out[k] = f2b(s);
    }
}

// ---------------------------------------------------------------- attention

// One block per (query, head), 8 warps. Keys for query i: keys[off[i] .. off[i+1]).
// Each warp takes every 8th key; lane l owns dims l*PER .. l*PER+PER. Online softmax per warp, merged at the end.
#define ATT_WARPS 8
#define MAX_PER 16
__global__ void attention(bf16* out, const bf16* q, const bf16* kc, const bf16* vc, const uint32_t* keys, const uint32_t* off,
                          int heads, int kv_heads, int hd, float scale) {
    int i = blockIdx.x / heads, h = blockIdx.x % heads;
    int kh = h / (heads / kv_heads);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int per = hd / 32;
    size_t qcols = (size_t)heads * hd, kcols = (size_t)kv_heads * hd;
    float qv[MAX_PER], acc[MAX_PER];
    for (int e = 0; e < per; e++) { qv[e] = b2f(q[i * qcols + (size_t)h * hd + lane * per + e]); acc[e] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    uint32_t a = off[i], b = off[i + 1];
    for (uint32_t kk = a + warp; kk < b; kk += ATT_WARPS) {
        size_t p = keys[kk];
        const bf16* kr = kc + p * kcols + (size_t)kh * hd + lane * per;
        float d = 0.0f;
        for (int e = 0; e < per; e++) d += qv[e] * b2f(kr[e]);
        d = warp_sum(d) * scale;
        float mn = fmaxf(m, d);
        float corr = expf(m - mn), w = expf(d - mn);
        const bf16* vr = vc + p * kcols + (size_t)kh * hd + lane * per;
        for (int e = 0; e < per; e++) acc[e] = acc[e] * corr + w * b2f(vr[e]);
        l = l * corr + w;
        m = mn;
    }
    __shared__ float sm[ATT_WARPS], sl[ATT_WARPS];
    __shared__ float sacc[ATT_WARPS][512];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    for (int e = 0; e < per; e++) sacc[warp][lane * per + e] = acc[e];
    __syncthreads();
    if (warp == 0) {
        float M = -INFINITY;
        for (int w = 0; w < ATT_WARPS; w++) M = fmaxf(M, sm[w]);
        float L = 0.0f;
        float o[MAX_PER];
        for (int e = 0; e < per; e++) o[e] = 0.0f;
        for (int w = 0; w < ATT_WARPS; w++) {
            if (sl[w] == 0.0f) continue;
            float f = expf(sm[w] - M);
            L += sl[w] * f;
            for (int e = 0; e < per; e++) o[e] += sacc[w][lane * per + e] * f;
        }
        for (int e = 0; e < per; e++) out[i * qcols + (size_t)h * hd + lane * per + e] = f2b(o[e] / L);
    }
}

// s[i, g] = sum_h relu(q_ih . k_g) / sqrt(d). One warp per (i, g).
__global__ void index_scores(float* out, const bf16* q, const bf16* keys, int n, int groups, int heads, int d) {
    size_t warp_id = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= (size_t)n * groups) return;
    int i = warp_id / groups, g = warp_id % groups;
    float total = 0.0f;
    for (int h = 0; h < heads; h++) {
        float dot = 0.0f;
        for (int e = lane; e < d; e += 32) dot += b2f(q[(size_t)i * heads * d + (size_t)h * d + e]) * b2f(keys[(size_t)g * d + e]);
        dot = warp_sum(dot);
        total += fmaxf(dot, 0.0f);
    }
    if (lane == 0) out[(size_t)i * groups + g] = total * rsqrtf((float)d);
}

// ---------------------------------------------------------------- MoE

// One FP8 block-scaled matrix-vector product per route, many routes at once.
// w_ptrs[e] / s_ptrs[e]: expert e's weight [m, k] (fp8) and scales [m/b0, k/b1].
// out[r, row] = rb(sum_c x[tok[r], c] * rb(fp8 * scale)). One warp per output row.
__global__ void fp8_route_gemv(bf16* out, const bf16* x, const uint32_t* route_rows, const uint32_t* route_expert,
                               const uint64_t* w_ptrs, const uint64_t* s_ptrs, int m, int k, int b0, int b1, int x_cols) {
    int r = blockIdx.y;
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= m) return;
    const uint8_t* w = (const uint8_t*)w_ptrs[route_expert[r]] + (size_t)row * k;
    const float* s = (const float*)s_ptrs[route_expert[r]] + (size_t)(row / b0) * ((k + b1 - 1) / b1);
    const bf16* xr = x + (size_t)route_rows[r] * x_cols;
    float acc = 0.0f;
    for (int c = lane * 4; c < k; c += 128) {
        uint32_t pack = *(const uint32_t*)(w + c);
        float sc = s[c / b1];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            float wv = rb(fp8_e4m3((pack >> (8 * e)) & 0xFF) * sc);
            acc += b2f(xr[c + e]) * wv;
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) out[(size_t)r * m + row] = f2b(acc);
}

// Expert weight -> bf16 (the reference's dequantized values).
__global__ void fp8_dequant(bf16* out, const uint8_t* w, const float* s, int m, int k, int b0, int b1) {
    size_t total = (size_t)m * k;
    int sc = (k + b1 - 1) / b1;
    for (size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        int row = idx / k, c = idx % k;
        out[idx] = f2b(fp8_e4m3(w[idx]) * s[(size_t)(row / b0) * sc + c / b1]);
    }
}

// out[t] = rb( sum over the token's routes (in slot order) of rb(y[r] * w[r]) ).
// tok_off[t]..tok_off[t+1] index into tok_routes (route rows of y).
__global__ void moe_combine(bf16* out, const bf16* y, const uint32_t* tok_off, const uint32_t* tok_routes, const float* weights, int n, int d) {
    size_t total = (size_t)n * d;
    for (size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        int t = idx / d, i = idx % d;
        float acc = 0.0f;
        for (uint32_t q = tok_off[t]; q < tok_off[t + 1]; q++) {
            uint32_t r = tok_routes[q];
            acc += rb(b2f(y[(size_t)r * d + i]) * weights[r]);
        }
        out[idx] = f2b(acc);
    }
}

// ---------------------------------------------------------------- PLE gate

// One block per (row, stream): dd = rb(rb(sum rb(k*q)) / sqrt(D)); a = rb(sqrt(rb(max(|dd|,1e-6)))) * sign;
// y = rb(rb(sigmoid(a)) * value)
__global__ void ple_gate(bf16* out, const bf16* k, const bf16* q, const bf16* value, int streams, int d) {
    int row = blockIdx.x / streams, s = blockIdx.x % streams;
    size_t base = (size_t)row * streams * d + (size_t)s * d;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) acc += rb(b2f(k[base + i]) * b2f(q[base + i]));
    acc = block_sum(acc);
    float dd = rb(rb(acc) / sqrtf((float)d));
    float mag = fabsf(dd) > 1e-6f ? fabsf(dd) : rb(1e-6f);
    float sign = dd > 0.0f ? 1.0f : (dd < 0.0f ? -1.0f : 0.0f);
    float a = rb(sqrtf(mag)) * sign;
    float sg = rb(sigmoid_f(a));
    for (int i = threadIdx.x; i < d; i += blockDim.x) out[base + i] = f2b(sg * b2f(value[(size_t)row * d + i]));
}

}  // extern "C"

#include "fused.cu"
