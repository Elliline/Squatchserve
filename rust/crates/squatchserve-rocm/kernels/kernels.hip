// SquatchServe HIP kernels (ROCm; ported from crates/squatchserve-cuda/kernels/kernels.cu).
//
// Each kernel implements one Backend op with the rounding points written in
// squatchserve-core/src/backend.rs: activations are bf16, every listed
// intermediate is rounded to bf16 (round to nearest even, __float2bfloat16),
// sums are float32. Simple, readable kernels first; speed comes later.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

typedef __hip_bfloat16 bf16;

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

// An elementwise chain after a linear (Backend::linear_unary), fused into the
// matrix-vector kernels' store (their last 7 arguments): nops (0 = none)
// and up to 3 (op, constant) pairs (op: 0 silu, 1 sigmoid, 2 scale). The linear's result is rounded to
// bf16 first and every op but the last too, exactly as a separate `unary`
// launch on its output does.
struct Epi {
    int nops, op0;
    float c0;
    int op1;
    float c1;
    int op2;
    float c2;
};
__device__ __forceinline__ float epi_chain(float sum, const Epi& e) {
    if (e.nops == 0) return sum;
    int ops[3] = {e.op0, e.op1, e.op2};
    float cs[3] = {e.c0, e.c1, e.c2};
    float v = rb(sum);
    for (int i = 0; i < e.nops; i++) {
        float r = ops[i] == 0 ? silu_f(v) : (ops[i] == 1 ? sigmoid_f(v) : v * cs[i]);
        v = i + 1 < e.nops ? rb(r) : r;
    }
    return v;
}

// FP8 E4M3 (fn) -> float, exact.
__device__ __forceinline__ float fp8_e4m3(uint8_t b) {
    uint32_t sign = b >> 7, exp = (b >> 3) & 0xF, man = b & 0x7;
    float mag;
    if (exp == 0xF && man == 0x7) mag = __int_as_float(0x7fc00000);
    else if (exp == 0) mag = (float)man * (1.0f / 512.0f);
    else mag = __int_as_float(((exp + 120) << 23) | (man << 20));
    return sign ? -mag : mag;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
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

// A chain of 1-3 ops (0 silu, 1 sigmoid, 2 scale by c), each result rounded
// to bf16 like separate calls.
__global__ void unary(bf16* out, const bf16* x, size_t n, int nops, int op0, float c0, int op1, float c1, int op2, float c2) {
    int ops[3] = {op0, op1, op2};
    float cs[3] = {c0, c1, c2};
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < n; k += (size_t)gridDim.x * blockDim.x) {
        float v = b2f(x[k]);
        for (int i = 0; i < nops; i++) {
            float r = ops[i] == 0 ? silu_f(v) : (ops[i] == 1 ? sigmoid_f(v) : v * cs[i]);
            v = i + 1 < nops ? rb(r) : r;
        }
        out[k] = f2b(v);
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

// ---------------------------------------------------------------- faster decoding (ported from the Vulkan shaders)

__device__ __forceinline__ void unpack8(uint4 p, float* f) {
    f[0] = __uint_as_float(p.x << 16); f[1] = __uint_as_float(p.x & 0xFFFF0000u);
    f[2] = __uint_as_float(p.y << 16); f[3] = __uint_as_float(p.y & 0xFFFF0000u);
    f[4] = __uint_as_float(p.z << 16); f[5] = __uint_as_float(p.z & 0xFFFF0000u);
    f[6] = __uint_as_float(p.w << 16); f[7] = __uint_as_float(p.w & 0xFFFF0000u);
}
// Exact FP8 E4M3 (fn) -> float without branches.
__device__ __forceinline__ float fp8f(uint32_t b) {
    uint32_t bb = b & 0x7Fu;
    float v = __uint_as_float((bb << 20) + 0x3C000000u);
    v = bb < 8u ? (float)bb * (1.0f / 512.0f) : v;
    v = bb == 0x7Fu ? __uint_as_float(0x7fc00000u) : v;
    return (b & 0x80u) ? -v : v;
}
// round to bf16 (nearest even) for finite values; NaN stays NaN
__device__ __forceinline__ float rbw(float x) {
    uint32_t u = __float_as_uint(x);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

// y[r, row] = rb(sum_c x[r, c] * w[row, c]) for r < n <= NR. R output rows per
// block of 256 (1, 2, 4 or 8; the 8 / R warps of a row split its k range): one
// row (all 8 warps) measured fastest on Halo for long rows; short rows (k <=
// 1024, see gemv_rows_per_block in lib.rs) pack more rows, with each thread
// reading the same values as with R = 1, so results are bit for bit the same.
// 16-byte loads. Blocks numbered blockIdx.y * gridDim.x + blockIdx.x. k % 8 == 0.
template <int NR>
__device__ void gemv_impl(bf16* __restrict__ y, const bf16* __restrict__ x, const bf16* __restrict__ w, int n, int m, int k, Epi e, int R) {
    int S = 8 / R;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int rl = warp / S, part = warp % S;
    int row = (blockIdx.y * gridDim.x + blockIdx.x) * R + rl;
    int k8 = k >> 3;
    float acc[NR];
#pragma unroll
    for (int r = 0; r < NR; r++) acc[r] = 0.0f;
    if (row < m) {
        const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)row * k);
        for (int c = part * 32 + lane; c < k8; c += 32 * S) {
            float wf[8];
            unpack8(wr[c], wf);
#pragma unroll
            for (int r = 0; r < NR; r++) {
                if (r < n) {
                    float xf[8];
                    unpack8(reinterpret_cast<const uint4*>(x + (size_t)r * k)[c], xf);
#pragma unroll
                    for (int j = 0; j < 8; j++) acc[r] = fmaf(wf[j], xf[j], acc[r]);
                }
            }
        }
    }
    __shared__ float part_s[NR][8];
#pragma unroll
    for (int r = 0; r < NR; r++) {
        float v = warp_sum(acc[r]);
        if (lane == 0) part_s[r][warp] = v;
    }
    __syncthreads();
    int t = threadIdx.x;
    if (t < R * n) {
        int rl2 = t / n, r = t % n;
        int orow = (blockIdx.y * gridDim.x + blockIdx.x) * R + rl2;
        if (orow < m) {
            float s = 0.0f;
            for (int i = 0; i < S; i++) s += part_s[r][rl2 * S + i];
            y[(size_t)r * m + orow] = f2b(epi_chain(s, e));
        }
    }
}

// FP8 block-scaled products, one per route (blockIdx.y):
// out[r, row] = rb(sum_c x[rows[r], c] * rb(fp8 * scale)), weights of expert experts[r].
// R output rows per block (8/R warps split each row's k). 16 weights per load.
// Requires k % 16 == 0, b1 % 16 == 0, x_cols % 8 == 0.
__device__ void fp8_gemv_impl(bf16* out, const bf16* x, const uint32_t* rows, const uint32_t* experts, const uint64_t* w_ptrs, const uint64_t* s_ptrs,
                              int m, int k, int b0, int b1, int x_cols, int R) {
    int S = 8 / R;
    int r = blockIdx.y;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int rl = warp / S, part = warp % S;
    int row = blockIdx.x * R + rl;
    float acc = 0.0f;
    if (row < m) {
        uint32_t e = experts[r];
        const uint4* wv = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_ptrs[e]) + (size_t)row * k);
        const float* sc = reinterpret_cast<const float*>(s_ptrs[e]) + (size_t)(row / b0) * ((k + b1 - 1) / b1);
        const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)rows[r] * x_cols);
        int k16 = k / 16;
        for (int c = part * 32 + lane; c < k16; c += 32 * S) {
            uint4 q = wv[c];
            float s = sc[(c * 16) / b1];
            float xa[8], xb[8];
            unpack8(xr[2 * c], xa);
            unpack8(xr[2 * c + 1], xb);
            uint32_t wd[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int qq = 0; qq < 4; qq++) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float wj = rbw(fp8f((wd[qq] >> (8 * j)) & 0xFFu) * s);
                    int ei = qq * 4 + j;
                    acc = fmaf(ei < 8 ? xa[ei & 7] : xb[ei & 7], wj, acc);
                }
            }
        }
    }
    __shared__ float fpart[8];
    acc = warp_sum(acc);
    if (lane == 0) fpart[warp] = acc;
    __syncthreads();
    int t = threadIdx.x;
    if (t < R) {
        int orow = blockIdx.x * R + t;
        if (orow < m) {
            float sum = 0.0f;
            for (int p = 0; p < S; p++) sum += fpart[t * S + p];
            out[(size_t)r * m + orow] = f2b(sum);
        }
    }
}

// MoE routing on the GPU, exactly like model::route: one block (256) per token.
// p_e = exp(l_e - max) / sum (float32, sum in expert order), the top k
// (ties: lower expert), w_j = rb(p_j / sum_j p_j) (slot order) or rb(p_j).
// out: experts u32 [n*k] | weights f32 [n*k] | rows u32 [n*k]. E <= 1024, k <= 64.
__device__ void moe_route_impl(const bf16* logits, uint32_t* out, int n, int E, int k, int norm) {
    __shared__ float pe[1024];
    __shared__ float rv[8];
    __shared__ uint32_t ri[8];
    __shared__ uint32_t taken[32];
    __shared__ float cp[64];
    __shared__ uint32_t ce[64];
    __shared__ float total;
    int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const bf16* l = logits + (size_t)t * E;
    float mx = -INFINITY;
    for (int e = tid; e < E; e += blockDim.x) mx = fmaxf(mx, b2f(l[e]));
    mx = warp_max(mx);
    if (lane == 0) rv[warp] = mx;
    if (tid < 32) taken[tid] = 0u;
    __syncthreads();
    mx = rv[0];
    for (int i = 1; i < nw; i++) mx = fmaxf(mx, rv[i]);
    for (int e = tid; e < E; e += blockDim.x) pe[e] = expf(b2f(l[e]) - mx);
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int e = 0; e < E; e++) s += pe[e];
        total = s;
    }
    __syncthreads();
    float sum = total;
    for (int e = tid; e < E; e += blockDim.x) pe[e] = pe[e] / sum;
    __syncthreads();
    for (int j = 0; j < k; j++) {
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (int e = tid; e < E; e += blockDim.x) {
            if (taken[e >> 5] & (1u << (e & 31))) continue;
            float v = pe[e];
            if (v > bv || (v == bv && (uint32_t)e < bi)) { bv = v; bi = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor(bv, o, 32);
            uint32_t oi = __shfl_xor(bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { rv[warp] = bv; ri[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float b = rv[0];
            uint32_t bix = ri[0];
            for (int i = 1; i < nw; i++)
                if (rv[i] > b || (rv[i] == b && ri[i] < bix)) { b = rv[i]; bix = ri[i]; }
            cp[j] = b;
            ce[j] = bix;
            if (bix < (uint32_t)E) taken[bix >> 5] |= 1u << (bix & 31);
        }
        __syncthreads();
    }
    if (tid == 0) {
        float tot = 0.0f;
        for (int j = 0; j < k; j++) tot += cp[j];
        int r0 = t * k, R = n * k;
        for (int j = 0; j < k; j++) {
            float w = norm ? cp[j] / tot : cp[j];
            out[r0 + j] = min(ce[j], (uint32_t)E - 1u);
            reinterpret_cast<float*>(out)[R + r0 + j] = rb(w);
            out[2 * R + r0 + j] = (uint32_t)t;
        }
    }
}

extern "C" {
__global__ void __launch_bounds__(256) gemv_n1(bf16* y, const bf16* x, const bf16* w, int n, int m, int k, int nops, int op0, float c0, int op1, float c1, int op2, float c2, int R) {
    gemv_impl<1>(y, x, w, n, m, k, Epi{nops, op0, c0, op1, c1, op2, c2}, R);
}
__global__ void __launch_bounds__(256) gemv_n2(bf16* y, const bf16* x, const bf16* w, int n, int m, int k, int nops, int op0, float c0, int op1, float c1, int op2, float c2, int R) {
    gemv_impl<2>(y, x, w, n, m, k, Epi{nops, op0, c0, op1, c1, op2, c2}, R);
}
__global__ void __launch_bounds__(256) gemv_n4(bf16* y, const bf16* x, const bf16* w, int n, int m, int k, int nops, int op0, float c0, int op1, float c1, int op2, float c2, int R) {
    gemv_impl<4>(y, x, w, n, m, k, Epi{nops, op0, c0, op1, c1, op2, c2}, R);
}
__global__ void __launch_bounds__(256) gemv_n8(bf16* y, const bf16* x, const bf16* w, int n, int m, int k, int nops, int op0, float c0, int op1, float c1, int op2, float c2, int R) {
    gemv_impl<8>(y, x, w, n, m, k, Epi{nops, op0, c0, op1, c1, op2, c2}, R);
}
__global__ void __launch_bounds__(256) fp8_gemv(bf16* out, const bf16* x, const uint32_t* rows, const uint32_t* experts, const uint64_t* w_ptrs,
                                                const uint64_t* s_ptrs, int m, int k, int b0, int b1, int x_cols, int R) {
    fp8_gemv_impl(out, x, rows, experts, w_ptrs, s_ptrs, m, k, b0, b1, x_cols, R);
}
__global__ void __launch_bounds__(256) moe_route(const bf16* logits, uint32_t* out, int n, int E, int k, int norm) { moe_route_impl(logits, out, n, E, k, norm); }
// k routes per token in slot order: out[t] = rb(sum_j rb(y[t*k+j] * w[t*k+j]))
__global__ void moe_combine_fixed(bf16* out, const bf16* y, const float* w, int n, int d, int k) {
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < (size_t)n * d; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / d, i = idx % d;
        float acc = 0.0f;
        for (int j = 0; j < k; j++) acc += rb(b2f(y[(t * k + j) * d + i]) * w[t * k + j]);
        out[idx] = f2b(acc);
    }
}
}  // extern "C"

// ---------------------------------------------------------------- integer weights (LinearWeight::Quant)

// y[r, row] = rb(sum_c x[r, c] * q[row, c] * scale[row, c / group]) for r < n <= NR.
// R output rows per block of 256 (1, 2, 4 or 8; short rows need several to
// keep all threads busy), the 8/R waves of a row splitting its k range;
// 16-byte loads (16 int8 or 32 int4 weights), each chunk's dot product times
// its group scale. k % PER == 0, group % PER == 0. Blocks numbered
// blockIdx.y * gridDim.x + blockIdx.x. Then the epilogue chain (epi_chain).
template <int NR, int QB>
__device__ void qgemv_impl(bf16* __restrict__ y, const bf16* __restrict__ x, const uint8_t* __restrict__ w, const float* __restrict__ scale,
                           int n, int m, int k, int group, int R, Epi e) {
    constexpr int PER = QB == 8 ? 16 : 32;
    int S = 8 / R;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int rl = warp / S, part = warp % S;
    int row0 = (blockIdx.y * gridDim.x + blockIdx.x) * R;
    int row = row0 + rl;
    bool live = row < m;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)(live ? row : 0) * k * QB / 8);
    const float* sr = scale + (size_t)(live ? row : 0) * (k / group);
    int nch = live ? k / PER : 0;
    float acc[NR];
#pragma unroll
    for (int r = 0; r < NR; r++) acc[r] = 0.0f;
    for (int c = part * 32 + lane; c < nch; c += 32 * S) {
        uint4 q = wr[c];
        float s = sr[(c * PER) / group];
        uint32_t qw[4] = {q.x, q.y, q.z, q.w};
        float wq[PER];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            if (QB == 8) {
#pragma unroll
                for (int j = 0; j < 4; j++) wq[i * 4 + j] = (float)((int32_t)(qw[i] << (24 - 8 * j)) >> 24);
            } else {
#pragma unroll
                for (int j = 0; j < 8; j++) wq[i * 8 + j] = (float)((int32_t)(qw[i] << (28 - 4 * j)) >> 28);
            }
        }
#pragma unroll
        for (int r = 0; r < NR; r++) {
            if (r < n) {
                const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)r * k);
                float part = 0.0f;
#pragma unroll
                for (int j = 0; j < PER / 8; j++) {
                    float xf[8];
                    unpack8(xr[c * (PER / 8) + j], xf);
#pragma unroll
                    for (int e = 0; e < 8; e++) part = fmaf(xf[e], wq[j * 8 + e], part);
                }
                acc[r] = fmaf(part, s, acc[r]);
            }
        }
    }
    __shared__ float part_s[NR][8];
#pragma unroll
    for (int r = 0; r < NR; r++) {
        float v = warp_sum(acc[r]);
        if (lane == 0) part_s[r][warp] = v;
    }
    __syncthreads();
    int orl = threadIdx.x / NR, r = threadIdx.x % NR, orow = row0 + orl;
    if (orl < R && r < n && orow < m) {
        float sum = 0.0f;
        for (int p = 0; p < S; p++) sum += part_s[r][orl * S + p];
        y[(size_t)r * m + orow] = f2b(epi_chain(sum, e));
    }
}

extern "C" {
#define QGEMV(NAME, NR, QB) \
    __global__ void __launch_bounds__(256) NAME(bf16* y, const bf16* x, const uint8_t* w, const float* scale, int n, int m, int k, int group, int R, \
                                            int nops, int op0, float c0, int op1, float c1, int op2, float c2) { \
        qgemv_impl<NR, QB>(y, x, w, scale, n, m, k, group, R, Epi{nops, op0, c0, op1, c1, op2, c2}); \
    }
QGEMV(qgemv8_n1, 1, 8)
QGEMV(qgemv8_n2, 2, 8)
QGEMV(qgemv8_n4, 4, 8)
QGEMV(qgemv8_n8, 8, 8)
QGEMV(qgemv4_n1, 1, 4)
QGEMV(qgemv4_n2, 2, 4)
QGEMV(qgemv4_n4, 4, 4)
QGEMV(qgemv4_n8, 8, 4)
}  // extern "C"

// ---------------------------------------------------------------- GGUF blocks (LinearWeight::Gguf)

// The block formats of squatchserve-core/src/gguf.rs (T: 0 Q8_0, 1 Q4_K,
// 2 Q5_K, 3 Q6_K, 4 IQ4_XS); the same formulas as gguf::dequantize and the
// Vulkan kernels. Each lane decodes one 32-value piece of a row (gdeq) and
// dots it with x. The matrix must start 16-byte aligned (see gdeq).
__device__ __forceinline__ float gh2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint32_t gbyte(const uint16_t* p, uint32_t o) { return (p[o >> 1] >> (8 * (o & 1))) & 255u; }
template <int N>
__device__ __forceinline__ void gld(const uint16_t* p, uint32_t o, uint32_t* q) {
#pragma unroll
    for (int i = 0; i < N; i++) q[i] = (uint32_t)p[(o >> 1) + 2 * i] | ((uint32_t)p[(o >> 1) + 2 * i + 1] << 16);
}
#define GQB(q, b) ((q[(b) >> 2] >> (8 * ((b) & 3))) & 255u)
// IQ4 levels (-127 .. 113) as signed bytes in four words, picked by bits
// (no indexed table)
__device__ __forceinline__ float giq4l(uint32_t i) {
    uint32_t w = (i & 8) ? ((i & 4) ? 0x71594535u : 0x26190D01u) : ((i & 4) ? 0xF6EADDCFu : 0xBFAD9881u);
    return (float)((int32_t)(w << (24 - 8 * (i & 3))) >> 24);
}

// Piece c (values 32c..32c+31) of the row at p as integer levels q[] and
// its scales: weight l = a0 * q[l] (l < 16) or a1 * q[l] (l >= 16), minus
// b (the K-quant minimum; 0 for the others). The matrix starts 16-byte aligned;
// Q4_K / Q5_K blocks (144 / 176 bytes) are read in 16-byte pieces, IQ4_XS
// (136) in 8-byte ones, Q8_0 (34) as aligned words, Q6_K (210) as 16-bit.
template <int T>
__device__ __forceinline__ void gdeq(const uint16_t* p, uint32_t c, float* q, float& a0, float& a1, float& b) {
    b = 0.0f;
    if (T == 0) {
        uint32_t o = c * 34;
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(p) + (o >> 2);
        uint32_t wd[9];
#pragma unroll
        for (int i = 0; i < 9; i++) wd[i] = w32[i];
        uint32_t qw[8];
        if ((o & 2) == 0) {
            a0 = gh2f((uint16_t)(wd[0] & 0xFFFF));
#pragma unroll
            for (int i = 0; i < 8; i++) qw[i] = (wd[i] >> 16) | (wd[i + 1] << 16);
        } else {
            a0 = gh2f((uint16_t)(wd[0] >> 16));
#pragma unroll
            for (int i = 0; i < 8; i++) qw[i] = wd[i + 1];
        }
        a1 = a0;
#pragma unroll
        for (int i = 0; i < 32; i++) q[i] = (float)((int32_t)(GQB(qw, i) << 24) >> 24);
    } else if (T == 4) {
        uint32_t sb = c >> 3, ib = c & 7, o = sb * 136;
        const uint2* w2 = reinterpret_cast<const uint2*>(p) + (o >> 3);
        uint2 hdr = w2[0];
        float d = gh2f((uint16_t)(hdr.x & 0xFFFF));
        uint32_t sh = hdr.x >> 16;
        uint32_t lo = (hdr.y >> (4 * ib)) & 15, hi = (sh >> (2 * ib)) & 3;
        a0 = __fmul_rn(d, (float)((int)(lo | (hi << 4)) - 32));
        a1 = a0;
        uint2 q0 = w2[1 + 2 * ib], q1 = w2[2 + 2 * ib];
        uint32_t qw[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
        for (int j = 0; j < 16; j++) {
            uint32_t bt = GQB(qw, j);
            q[j] = giq4l(bt & 15);
            q[j + 16] = giq4l(bt >> 4);
        }
    } else if (T == 1 || T == 2) {
        constexpr uint32_t BS = T == 1 ? 144 : 176, QS = T == 1 ? 16 : 48;
        uint32_t sb = c >> 3, j = c & 7, g = j >> 1, hb = j & 1, o = sb * BS;
        const uint4* w4 = reinterpret_cast<const uint4*>(p);
        uint4 hdr = w4[o >> 4];
        float d = gh2f((uint16_t)(hdr.x & 0xFFFF)), dmin = gh2f((uint16_t)(hdr.x >> 16));
        uint32_t sc[3] = {hdr.y, hdr.z, hdr.w};
        uint32_t s, m;
        // sc[j], sc[j + 4], sc[j - 4]
        if (j < 4) {
            s = GQB(sc, j) & 63;
            m = GQB(sc, j + 4) & 63;
        } else {
            uint32_t a = GQB(sc, j + 4);
            s = (a & 15) | ((GQB(sc, j - 4) >> 6) << 4);
            m = (a >> 4) | ((GQB(sc, j) >> 6) << 4);
        }
        a0 = __fmul_rn(d, (float)s);
        a1 = a0;
        b = __fmul_rn(dmin, (float)m);
        uint4 qa = w4[(o + QS + 32 * g) >> 4], qb = w4[((o + QS + 32 * g) >> 4) + 1];
        uint32_t qw[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
        uint32_t qh[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (T == 2) {
            uint4 ha = w4[(o + 16) >> 4], hb2 = w4[((o + 16) >> 4) + 1];
            qh[0] = ha.x; qh[1] = ha.y; qh[2] = ha.z; qh[3] = ha.w;
            qh[4] = hb2.x; qh[5] = hb2.y; qh[6] = hb2.z; qh[7] = hb2.w;
        }
#pragma unroll
        for (int l = 0; l < 32; l++) {
            uint32_t v = (GQB(qw, l) >> (4 * hb)) & 15;
            if (T == 2) v |= ((GQB(qh, l) >> j) & 1) << 4;
            q[l] = (float)v;
        }
    } else {
        uint32_t sb = c >> 3, j = c & 7, h = j >> 2, q4 = j & 3, o = sb * 210;
        float d = gh2f(p[(o + 208) >> 1]);
        uint32_t ql[8], qh[8];
        gld<8>(p, o + 64 * h + 32 * (q4 & 1), ql);
        gld<8>(p, o + 128 + 32 * h, qh);
        uint32_t s4 = 4 * (q4 >> 1), hs = 2 * q4;
        a0 = __fmul_rn(d, (float)((int32_t)(gbyte(p, o + 192 + 8 * h + 2 * q4) << 24) >> 24));
        a1 = __fmul_rn(d, (float)((int32_t)(gbyte(p, o + 192 + 8 * h + 2 * q4 + 1) << 24) >> 24));
#pragma unroll
        for (int l = 0; l < 32; l++) q[l] = (float)((int)(((GQB(ql, l) >> s4) & 15) | (((GQB(qh, l) >> hs) & 3) << 4)) - 32);
    }
}

// x[c*32 .. c*32+32) of the bf16 row xr against piece c (see gdeq)
template <int T>
__device__ __forceinline__ float gdot(const bf16* xr, uint32_t c, const float* q, float a0, float a1, float b) {
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    float s0 = 0.0f, s1 = 0.0f, sx = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float xf[8];
        unpack8(xv[c * 4 + i], xf);
#pragma unroll
        for (int e = 0; e < 8; e++) {
            if (i < 2) s0 = fmaf(xf[e], q[i * 8 + e], s0);
            else s1 = fmaf(xf[e], q[i * 8 + e], s1);
            if (T == 1 || T == 2) sx += xf[e];
        }
    }
    return fmaf(a0, s0, fmaf(a1, s1, -b * sx));
}

// y[r, row] = rb(sum_c x[r, c] * w[row, c]) for r < n <= NR, w GGUF blocks
// of type T (rbytes per row). TPR threads per output row (a power of two,
// 1..256; 256 / TPR rows per block), thread j of a row taking pieces j,
// j + TPR, ...: short rows share a wave. A row's sum: a butterfly within its
// lanes (TPR <= 32) or wave sums added in shared memory; the order depends
// on k only (batch-invariant). k % 32 == 0. Blocks numbered
// blockIdx.y * gridDim.x + blockIdx.x. Then the epilogue chain.
template <int T, int NR>
__device__ void ggemv_impl(bf16* __restrict__ y, const bf16* __restrict__ x, const uint8_t* __restrict__ w, int n, int m, int k, int rbytes, int TPR, Epi e) {
    int RW = 256 / TPR;
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int rl = t / TPR, j = t % TPR;
    int row0 = (blockIdx.y * gridDim.x + blockIdx.x) * RW;
    int row = row0 + rl;
    float acc[NR];
#pragma unroll
    for (int r = 0; r < NR; r++) acc[r] = 0.0f;
    if (row < m) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w + (size_t)row * rbytes);
        for (int c = j; c < k / 32; c += TPR) {
            float q[32], a0, a1, b;
            gdeq<T>(wr, c, q, a0, a1, b);
#pragma unroll
            for (int r = 0; r < NR; r++)
                if (r < n) acc[r] += gdot<T>(x + (size_t)r * k, c, q, a0, a1, b);
        }
    }
    if (TPR <= 32) {
#pragma unroll
        for (int r = 0; r < NR; r++)
            for (int o = TPR / 2; o > 0; o >>= 1) acc[r] += __shfl_xor(acc[r], o, 32);
        if (j == 0 && row < m) {
#pragma unroll
            for (int r = 0; r < NR; r++)
                if (r < n) y[(size_t)r * m + row] = f2b(epi_chain(acc[r], e));
        }
        return;
    }
    __shared__ float part_s[NR][8];
#pragma unroll
    for (int r = 0; r < NR; r++) {
        float v = warp_sum(acc[r]);
        if (lane == 0) part_s[r][warp] = v;
    }
    __syncthreads();
    int S = TPR / 32;
    int orl = t / NR, r = t % NR, orow = row0 + orl;
    if (orl < RW && r < n && orow < m) {
        float sum = 0.0f;
        for (int p = 0; p < S; p++) sum += part_s[r][orl * S + p];
        y[(size_t)r * m + orow] = f2b(epi_chain(sum, e));
    }
}

// One product per route (blockIdx.y): out[r, row] = rb(sum_c x[rows[r], c] * w)
// with expert experts[r] (w_ptrs: per-expert [m, rbytes] GGUF blocks), TPR
// threads per output row as above.
template <int T>
__device__ void ggemv_route_impl(bf16* __restrict__ out, const bf16* __restrict__ x, const uint32_t* __restrict__ rows, const uint32_t* __restrict__ experts,
                                 const uint64_t* __restrict__ w_ptrs, int m, int k, int rbytes, int x_cols, int TPR) {
    int RW = 256 / TPR;
    int r = blockIdx.y;
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int rl = t / TPR, j = t % TPR;
    int row = blockIdx.x * RW + rl;
    float acc = 0.0f;
    if (row < m) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w_ptrs[experts[r]] + (uint64_t)row * rbytes);
        const bf16* xr = x + (size_t)rows[r] * x_cols;
        for (int c = j; c < k / 32; c += TPR) {
            float q[32], a0, a1, b;
            gdeq<T>(wr, c, q, a0, a1, b);
            acc += gdot<T>(xr, c, q, a0, a1, b);
        }
    }
    if (TPR <= 32) {
        for (int o = TPR / 2; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 32);
        if (j == 0 && row < m) out[(size_t)r * m + row] = f2b(acc);
        return;
    }
    __shared__ float part_s[8];
    acc = warp_sum(acc);
    if (lane == 0) part_s[warp] = acc;
    __syncthreads();
    int S = TPR / 32;
    if (t < RW) {
        int orow = blockIdx.x * RW + t;
        if (orow < m) {
            float sum = 0.0f;
            for (int p = 0; p < S; p++) sum += part_s[t * S + p];
            out[(size_t)r * m + orow] = f2b(sum);
        }
    }
}

extern "C" {
#define GGEMV(NAME, T, NR) \
    __global__ void __launch_bounds__(256) NAME(bf16* y, const bf16* x, const uint8_t* w, int n, int m, int k, int rbytes, int R, \
                                            int nops, int op0, float c0, int op1, float c1, int op2, float c2) { \
        ggemv_impl<T, NR>(y, x, w, n, m, k, rbytes, R, Epi{nops, op0, c0, op1, c1, op2, c2}); \
    }
#define GGROUTE(NAME, T) \
    __global__ void __launch_bounds__(256) NAME(bf16* out, const bf16* x, const uint32_t* rows, const uint32_t* experts, const uint64_t* w_ptrs, \
                                            int m, int k, int rbytes, int x_cols, int R) { \
        ggemv_route_impl<T>(out, x, rows, experts, w_ptrs, m, k, rbytes, x_cols, R); \
    }
GGEMV(ggq80_n1, 0, 1)
GGEMV(ggq80_n2, 0, 2)
GGEMV(ggq80_n4, 0, 4)
GGEMV(ggq80_n8, 0, 8)
GGROUTE(ggq80_route, 0)
GGEMV(ggq4k_n1, 1, 1)
GGEMV(ggq4k_n2, 1, 2)
GGEMV(ggq4k_n4, 1, 4)
GGEMV(ggq4k_n8, 1, 8)
GGROUTE(ggq4k_route, 1)
GGEMV(ggq5k_n1, 2, 1)
GGEMV(ggq5k_n2, 2, 2)
GGEMV(ggq5k_n4, 2, 4)
GGEMV(ggq5k_n8, 2, 8)
GGROUTE(ggq5k_route, 2)
GGEMV(ggq6k_n1, 3, 1)
GGEMV(ggq6k_n2, 3, 2)
GGEMV(ggq6k_n4, 3, 4)
GGEMV(ggq6k_n8, 3, 8)
GGROUTE(ggq6k_route, 3)
GGEMV(ggiq4xs_n1, 4, 1)
GGEMV(ggiq4xs_n2, 4, 2)
GGEMV(ggiq4xs_n4, 4, 4)
GGEMV(ggiq4xs_n8, 4, 8)
GGROUTE(ggiq4xs_route, 4)
}  // extern "C"

// ---------------------------------------------------------------- tiled GEMM (prompts)

// y[yrow(i), o] = rb(sum_c x[xrow(i), c] * W[o, c]) — a port of the Vulkan
// gemm_t128 / gemm_t64 kernels, same contract. A 128 (m) x BN (rows) tile per
// block of 256, k steps of 16, each thread 8 m x RPT rows, loads prefetched
// into registers while the previous step computes. Weights: bf16, FP8 blocks
// (fp8 != 0; the exact bf16 rb(fp8 * scale)) or integers (qbits 8/4, q * scale
// unrounded). Grouped (tiles != 0): tile t = (expert, first row, count) of the
// sorted rows, w and s are then tables of per-expert pointers; xrows / yrows
// map tile rows to rows of x / y (0 = identity). k % 16 == 0.
template <int BN, int RPT>
__device__ void gemm_tile_impl(bf16* __restrict__ y, const bf16* __restrict__ x, uint64_t w, uint64_t s, int n, int m, int k, int b0, int b1,
                               const uint32_t* __restrict__ tiles, const uint32_t* __restrict__ xrows, const uint32_t* __restrict__ yrows,
                               int fp8, int qbits, int qgroup) {
    constexpr int BM = 128, BK = 16;
    __shared__ float xs[BK][BN];
    __shared__ float ws[BK][BM];
    __shared__ uint32_t xrow_s[BN], yrow_s[BN];
    int tid = threadIdx.x;
    int m0 = blockIdx.x * BM;
    int start, count;
    uint64_t W = w, S = s;
    if (tiles == nullptr) {
        start = blockIdx.y * BN;
        count = min(BN, n - start);
    } else {
        int t = blockIdx.y;
        uint32_t e = tiles[3 * t];
        start = tiles[3 * t + 1];
        count = tiles[3 * t + 2];
        W = reinterpret_cast<const uint64_t*>(w)[e];
        if (fp8 || qbits != 0) S = reinterpret_cast<const uint64_t*>(s)[e];
    }
    if (tid < BN) {
        int sr = start + min(tid, count - 1);
        xrow_s[tid] = xrows == nullptr ? sr : xrows[sr];
        yrow_s[tid] = yrows == nullptr ? sr : yrows[sr];
    }
    int sk = b1 > 0 ? (k + b1 - 1) / b1 : 1;
    int tx = tid % 16, ty = tid / 16;
    int lr = tid >> 1, lk = (tid & 1) * 8;
    bool xload = lr < BN, xok = lr < count;
    int mrow = m0 + lr;
    bool wok = mrow < m;
    const float* Sf = reinterpret_cast<const float*>(S);
    float acc[RPT][8];
#pragma unroll
    for (int a = 0; a < RPT; a++)
#pragma unroll
        for (int b = 0; b < 8; b++) acc[a][b] = 0.0f;
    __syncthreads();
    uint32_t xr = xload ? xrow_s[lr] : 0;
    uint4 xq = make_uint4(0, 0, 0, 0), wq = make_uint4(0, 0, 0, 0);
    float wsc = 0.0f;
    auto load = [&](int kb) {
        if (xload && xok) xq = *reinterpret_cast<const uint4*>(x + (size_t)xr * k + kb + lk);
        if (wok) {
            size_t e0 = (size_t)mrow * k + kb + lk;
            if (qbits == 8) {
                uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(W) + e0);
                wq.x = v.x; wq.y = v.y;
                wsc = Sf[(size_t)mrow * (k / qgroup) + (kb + lk) / qgroup];
            } else if (qbits == 4) {
                wq.x = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(W) + e0 / 2);
                wsc = Sf[(size_t)mrow * (k / qgroup) + (kb + lk) / qgroup];
            } else if (fp8) {
                uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(W) + e0);
                wq.x = v.x; wq.y = v.y;
                wsc = Sf[(size_t)(mrow / b0) * sk + (kb + lk) / b1];
            } else {
                wq = *reinterpret_cast<const uint4*>(reinterpret_cast<const bf16*>(W) + e0);
            }
        }
    };
    load(0);
    for (int k0 = 0; k0 < k; k0 += BK) {
        float f[8];
        if (xload) {
            unpack8(xq, f);
#pragma unroll
            for (int j = 0; j < 8; j++) xs[lk + j][lr] = f[j];
        }
        if (qbits == 8) {
            uint32_t q[2] = {wq.x, wq.y};
#pragma unroll
            for (int j = 0; j < 8; j++) f[j] = (float)((int32_t)(q[j >> 2] << (24 - 8 * (j & 3))) >> 24) * wsc;
        } else if (qbits == 4) {
#pragma unroll
            for (int j = 0; j < 8; j++) f[j] = (float)((int32_t)(wq.x << (28 - 4 * j)) >> 28) * wsc;
        } else if (fp8) {
            uint32_t q[2] = {wq.x, wq.y};
#pragma unroll
            for (int j = 0; j < 8; j++) f[j] = rb(fp8f((q[j >> 2] >> ((j & 3) * 8)) & 0xFFu) * wsc);
        } else {
            unpack8(wq, f);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) ws[lk + j][lr] = wok ? f[j] : 0.0f;
        __syncthreads();
        if (k0 + BK < k) load(k0 + BK);
#pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            float a[RPT], b[8];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                a[i] = xs[kk][ty * 4 + i];
                if (RPT == 8) a[4 + i] = xs[kk][64 + ty * 4 + i];
                b[i] = ws[kk][tx * 4 + i];
                b[4 + i] = ws[kk][64 + tx * 4 + i];
            }
#pragma unroll
            for (int i = 0; i < RPT; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RPT; i++) {
        int r = (i < 4 ? 0 : 64) + ty * 4 + (i & 3);
        if (r >= count) continue;
        size_t yo = (size_t)yrow_s[r] * m;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int mcol = m0 + (j < 4 ? 0 : 64) + tx * 4 + (j & 3);
            if (mcol < m) y[yo + mcol] = f2b(acc[i][j]);
        }
    }
}

extern "C" {
__global__ void __launch_bounds__(256) gemm_t128(bf16* y, const bf16* x, uint64_t w, uint64_t s, int n, int m, int k, int b0, int b1,
                                                 const uint32_t* tiles, const uint32_t* xrows, const uint32_t* yrows, int fp8, int qbits, int qgroup) {
    gemm_tile_impl<128, 8>(y, x, w, s, n, m, k, b0, b1, tiles, xrows, yrows, fp8, qbits, qgroup);
}
__global__ void __launch_bounds__(256) gemm_t64(bf16* y, const bf16* x, uint64_t w, uint64_t s, int n, int m, int k, int b0, int b1,
                                                const uint32_t* tiles, const uint32_t* xrows, const uint32_t* yrows, int fp8, int qbits, int qgroup) {
    gemm_tile_impl<64, 4>(y, x, w, s, n, m, k, b0, b1, tiles, xrows, yrows, fp8, qbits, qgroup);
}
}  // extern "C"

// int4 experts, one matrix-vector product per route (blockIdx.y):
// out[r, row] = rb(sum_c x[rows[r], c] * q * scale) with expert experts[r]
// (w_tab / s_tab: per-expert int4 [m, k/2] and scales [m, k/group]). R output
// rows per block of 256, 8/R waves split k; 32 weights per 16-byte load.
// k % 32 == 0, group % 32 == 0, x_cols % 8 == 0.
extern "C" __global__ void __launch_bounds__(256) qgemv4_route(bf16* out, const bf16* x, const uint32_t* rows, const uint32_t* experts,
                                                               const uint64_t* w_tab, const uint64_t* s_tab, int m, int k, int group, int x_cols, int R) {
    int S = 8 / R;
    int r = blockIdx.y;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int rl = warp / S, part = warp % S;
    int row = blockIdx.x * R + rl;
    float acc = 0.0f;
    if (row < m) {
        uint32_t e = experts[r];
        const uint4* w = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_tab[e]) + (size_t)row * (k / 2));
        const float* s = reinterpret_cast<const float*>(s_tab[e]) + (size_t)row * (k / group);
        const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)rows[r] * x_cols);
        int nch = k / 32;
        for (int c = part * 32 + lane; c < nch; c += 32 * S) {
            uint4 q = w[c];
            float sc = s[(c * 32) / group];
            uint32_t qw[4] = {q.x, q.y, q.z, q.w};
            float p = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float xf[8];
                unpack8(xr[c * 4 + i], xf);
#pragma unroll
                for (int j = 0; j < 8; j++) p = fmaf(xf[j], (float)((int32_t)(qw[i] << (28 - 4 * j)) >> 28), p);
            }
            acc = fmaf(p, sc, acc);
        }
    }
    __shared__ float part_s[8];
    acc = warp_sum(acc);
    if (lane == 0) part_s[warp] = acc;
    __syncthreads();
    int t = threadIdx.x;
    if (t < R) {
        int orow = blockIdx.x * R + t;
        if (orow < m) {
            float sum = 0.0f;
            for (int p = 0; p < S; p++) sum += part_s[t * S + p];
            out[(size_t)r * m + orow] = f2b(sum);
        }
    }
}

// ---------------------------------------------------------------- matrix cores (RDNA3 WMMA)
//
// y = x · Wᵀ on the GPU's matrix units (v_wmma_f32_16x16x16_bf16): bf16
// inputs, exact products, float32 sums. Blocks of 256 threads cover 64 rows
// of x and 128 rows of W (one matrix, or 64 rows each of two for `dual`),
// k in steps of 32, double-buffered in LDS. The weight formats become their
// exact bf16 values while being written to LDS: bf16 as is, FP8 blocks as
// rb(fp8 · scale), integers (qbits 8 / 4) as the small integer itself, with
// the scale applied once per group to the group's float32 partial sum (as
// the trait allows). Grouped (tiles != 0): tile t = (expert, first row,
// count <= 64) of the sorted rows and w/s/w2/s2 are per-expert pointer
// tables; xrows / yrows map tile rows to rows of x / y (0 = identity).
// dual: W = gate, W2 = up, output rb(rb(silu(g)) · u) (the swiglu op) for
// 64 columns per block; otherwise 128 columns of x · Wᵀ.
// Needs k % 32 == 0; qgroup % 32 == 0; FP8 b1 % 16 == 0.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define SQ_HAVE_WMMA 1
#endif

typedef short sq_s16x16 __attribute__((ext_vector_type(16)));
typedef float sq_f32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

template <int QB, bool DUAL>
__device__ void wmma_gemm_impl(bf16* __restrict__ y, const bf16* __restrict__ x, uint64_t w, uint64_t s, uint64_t w2, uint64_t s2,
                               int n, int m, int k, int b0, int b1, int qgroup,
                               const uint32_t* __restrict__ tiles, const uint32_t* __restrict__ xrows, const uint32_t* __restrict__ yrows,
                               const uint32_t* __restrict__ ntiles) {
#ifdef SQ_HAVE_WMMA
    // a tile list built on the GPU (moe_plan): blocks past its end have nothing to do
    if (tiles != nullptr && ntiles != nullptr && blockIdx.y >= *ntiles) return;
    constexpr int BT = 64, BW = 128, BK = 32, LD = BK + 8;
    __shared__ __attribute__((aligned(16))) uint16_t xs[2][BT][LD];
    __shared__ __attribute__((aligned(16))) uint16_t ws[2][BW][LD];
    __shared__ float sc[2][BW];
    __shared__ uint32_t xrow_s[BT], yrow_s[BT];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int o0 = blockIdx.x * (DUAL ? 64 : 128);
    int start, count;
    uint64_t W = w, S = s, W2 = w2, S2 = s2;
    if (tiles == nullptr) {
        start = blockIdx.y * BT;
        count = min(BT, n - start);
    } else {
        int t = blockIdx.y;
        uint32_t e = tiles[3 * t];
        start = tiles[3 * t + 1];
        count = tiles[3 * t + 2];
        W = reinterpret_cast<const uint64_t*>(w)[e];
        if (QB != 0) S = reinterpret_cast<const uint64_t*>(s)[e];
        if (DUAL) {
            W2 = reinterpret_cast<const uint64_t*>(w2)[e];
            if (QB != 0) S2 = reinterpret_cast<const uint64_t*>(s2)[e];
        }
    }
    if (tid < BT) {
        int sr = start + min(tid, count - 1);
        xrow_s[tid] = xrows == nullptr ? sr : xrows[sr];
        yrow_s[tid] = yrows == nullptr ? sr : yrows[sr];
    }
    // this thread's loads: x row tid/4 (8 values), W row tid/2 (16 values)
    const int xr = tid >> 2, xc = (tid & 3) * 8;
    const int wr = tid >> 1, wc = (tid & 1) * 16;
    int wrow;
    uint64_t WB, SB;
    if (DUAL) {
        bool second = wr >= 64;
        wrow = o0 + (second ? wr - 64 : wr);
        WB = second ? W2 : W;
        SB = second ? S2 : S;
    } else {
        wrow = o0 + wr;
        WB = W;
        SB = S;
    }
    const bool wok = wrow < m;
    const int sk = b1 > 0 ? (k + b1 - 1) / b1 : 1;
    __syncthreads();
    const uint32_t xrow = xrow_s[xr];
    uint4 xq, wq0, wq1;
    float wsc = 0.0f;
    auto load = [&](int kb) {
        xq = *reinterpret_cast<const uint4*>(x + (size_t)xrow * k + kb + xc);
        wq0 = make_uint4(0, 0, 0, 0);
        wq1 = make_uint4(0, 0, 0, 0);
        if (wok) {
            size_t e0 = (size_t)wrow * k + kb + wc;
            if (QB == 0) {
                const uint4* p = reinterpret_cast<const uint4*>(reinterpret_cast<const bf16*>(WB) + e0);
                wq0 = p[0];
                wq1 = p[1];
            } else if (QB == 1) {
                wq0 = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(WB) + e0);
                wsc = reinterpret_cast<const float*>(SB)[(size_t)(wrow / b0) * sk + (kb + wc) / b1];
            } else if (QB == 8) {
                wq0 = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(WB) + e0);
            } else {
                uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(WB) + e0 / 2);
                wq0.x = v.x;
                wq0.y = v.y;
            }
            if ((QB == 4 || QB == 8) && wc == 0) wsc = reinterpret_cast<const float*>(SB)[(size_t)wrow * (k / qgroup) + kb / qgroup];
        }
    };
    auto store = [&](int buf) {
        *reinterpret_cast<uint4*>(&xs[buf][xr][xc]) = xq;
        uint32_t o[8];
        if (QB == 0) {
            o[0] = wq0.x; o[1] = wq0.y; o[2] = wq0.z; o[3] = wq0.w;
            o[4] = wq1.x; o[5] = wq1.y; o[6] = wq1.z; o[7] = wq1.w;
        } else if (QB == 1) {
            uint32_t q[4] = {wq0.x, wq0.y, wq0.z, wq0.w};
#pragma unroll
            for (int j = 0; j < 8; j++) {
                uint32_t lo = bf16_bits(fp8f((q[j >> 1] >> ((2 * j & 3) * 8)) & 0xFFu) * wsc);
                uint32_t hi = bf16_bits(fp8f((q[j >> 1] >> (((2 * j + 1) & 3) * 8)) & 0xFFu) * wsc);
                o[j] = lo | (hi << 16);
            }
        } else if (QB == 8) {
            uint32_t q[4] = {wq0.x, wq0.y, wq0.z, wq0.w};
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int lo = (int32_t)(q[j >> 1] << (24 - ((2 * j) & 3) * 8)) >> 24;
                int hi = (int32_t)(q[j >> 1] << (24 - ((2 * j + 1) & 3) * 8)) >> 24;
                o[j] = bf16_bits((float)lo) | (bf16_bits((float)hi) << 16);
            }
        } else {
            uint32_t q[2] = {wq0.x, wq0.y};
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int lo = (int32_t)(q[j >> 2] << (28 - ((2 * j) & 7) * 4)) >> 28;
                int hi = (int32_t)(q[j >> 2] << (28 - ((2 * j + 1) & 7) * 4)) >> 28;
                o[j] = bf16_bits((float)lo) | (bf16_bits((float)hi) << 16);
            }
        }
        uint4* dst = reinterpret_cast<uint4*>(&ws[buf][wr][wc]);
        dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
        dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
        if ((QB == 4 || QB == 8) && wc == 0) sc[buf][wr] = wsc;
    };
    // this wave's 16x16 output tiles: token tile tt, four W-row tiles
    const int tt = wave & 3;
    int wt[4];
#pragma unroll
    for (int j = 0; j < 4; j++) wt[j] = DUAL ? ((j < 2 ? 0 : 64) + (wave >> 2) * 32 + (j & 1) * 16) : ((wave >> 2) * 64 + j * 16);
    sq_f32x8 acc[4], part[4];
    const sq_f32x8 zero8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int i = 0; i < 8; i++) { acc[j][i] = 0.0f; part[j][i] = 0.0f; }
    load(0);
    store(0);
    __syncthreads();
    const int lr = lane & 15;
    int buf = 0;
    for (int k0 = 0; k0 < k; k0 += BK) {
        const bool more = k0 + BK < k;
        if (more) load(k0 + BK);
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            sq_s16x16 a;
            {
                const uint4* p = reinterpret_cast<const uint4*>(&xs[buf][tt * 16 + lr][ks]);
                uint4 v0 = p[0], v1 = p[1];
                uint32_t u[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int i = 0; i < 8; i++) { a[2 * i] = (short)(u[i] & 0xFFFF); a[2 * i + 1] = (short)(u[i] >> 16); }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                sq_s16x16 b;
                const uint4* p = reinterpret_cast<const uint4*>(&ws[buf][wt[j] + lr][ks]);
                uint4 v0 = p[0], v1 = p[1];
                uint32_t u[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int i = 0; i < 8; i++) { b[2 * i] = (short)(u[i] & 0xFFFF); b[2 * i + 1] = (short)(u[i] >> 16); }
                // each 16-wide product sum on its own (zero input), added
                // with ordinary float32 adds: chaining the matrix unit's
                // accumulator rounds more coarsely (measured on gfx1151)
                sq_f32x8 d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, zero8);
                if (QB == 4 || QB == 8) part[j] += d;
                else acc[j] += d;
            }
        }
        if ((QB == 4 || QB == 8) && (k0 + BK) % qgroup == 0) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float g = sc[buf][wt[j] + lr];
#pragma unroll
                for (int i = 0; i < 8; i++) { acc[j][i] = fmaf(part[j][i], g, acc[j][i]); part[j][i] = 0.0f; }
            }
        }
        if (more) store(buf ^ 1);
        __syncthreads();
        buf ^= 1;
    }
    // write: lane holds column lr, rows 2i + lane/16 of each tile
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int r = tt * 16 + 2 * i + (lane >> 4);
        if (r >= count) continue;
        size_t yo = (size_t)yrow_s[r] * m;
        if (DUAL) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int col = o0 + wt[j] + lr;
                if (col < m) y[yo + col] = f2b(rb(silu_f(rb(acc[j][i]))) * rb(acc[j + 2][i]));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int col = o0 + wt[j] + lr;
                if (col < m) y[yo + col] = f2b(acc[j][i]);
            }
        }
    }
#else
    __builtin_trap();
#endif
}

#define SQ_WMMA_KERNEL(NAME, QB, DUAL)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(256) NAME(bf16* y, const bf16* x, uint64_t w, uint64_t s, uint64_t w2, uint64_t s2,       \
                                                          int n, int m, int k, int b0, int b1, int qgroup, const uint32_t* tiles,           \
                                                          const uint32_t* xrows, const uint32_t* yrows, const uint32_t* ntiles) {           \
        wmma_gemm_impl<QB, DUAL>(y, x, w, s, w2, s2, n, m, k, b0, b1, qgroup, tiles, xrows, yrows, ntiles);                                \
    }
SQ_WMMA_KERNEL(wmma_bf16, 0, false)
SQ_WMMA_KERNEL(wmma_fp8, 1, false)
SQ_WMMA_KERNEL(wmma_q8, 8, false)
SQ_WMMA_KERNEL(wmma_q4, 4, false)
SQ_WMMA_KERNEL(wmma_fp8_dual, 1, true)
SQ_WMMA_KERNEL(wmma_q4_dual, 4, true)

// ---------------------------------------------------------------- grouping routes by expert on the GPU
//
// routes: experts u32 [R] | weights f32 [R] | rows u32 [R] (moe_route's
// output). Three steps, no read-back: moe_count ranks each route within its
// expert (counts zeroed before), moe_plan lays the experts out one after the
// other (in expert order) and cuts them into tiles of at most T rows,
// moe_scatter writes each route to its place. The order of routes within an
// expert depends on the atomics, but every row is computed on its own, so the
// results don't. plan: counts [E] | offsets [E] | ntiles [1] | tiles [3 * max].
extern "C" __global__ void moe_count(const uint32_t* routes, uint32_t* counts, uint32_t* rank, int R) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R) rank[i] = atomicAdd(&counts[routes[i]], 1u);
}
extern "C" __global__ void __launch_bounds__(1024) moe_plan(uint32_t* plan, int E, int T, int max_tiles) {
    __shared__ uint32_t pref[1024], tpref[1024];
    int e = threadIdx.x;
    uint32_t c = e < E ? plan[e] : 0u;
    uint32_t nt = (c + T - 1) / T;
    pref[e] = c;
    tpref[e] = nt;
    __syncthreads();
    // inclusive scans (Hillis-Steele)
    for (int o = 1; o < 1024; o <<= 1) {
        uint32_t a = e >= o ? pref[e - o] : 0u, b = e >= o ? tpref[e - o] : 0u;
        __syncthreads();
        pref[e] += a;
        tpref[e] += b;
        __syncthreads();
    }
    uint32_t start = pref[e] - c, t0 = tpref[e] - nt;
    if (e < E) {
        plan[E + e] = start;
        uint32_t* tiles = plan + 2 * E + 1;
        for (uint32_t j = 0; j < nt && t0 + j < (uint32_t)max_tiles; j++) {
            tiles[3 * (t0 + j)] = e;
            tiles[3 * (t0 + j) + 1] = start + j * T;
            tiles[3 * (t0 + j) + 2] = min((uint32_t)T, c - j * T);
        }
    }
    if (e == 1023) plan[2 * E] = min(tpref[1023], (uint32_t)max_tiles);
}
extern "C" __global__ void moe_scatter(const uint32_t* routes, const uint32_t* rank, const uint32_t* plan, uint32_t* order, uint32_t* toks, int R, int E) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R) {
        uint32_t e = routes[i];
        uint32_t d = plan[E + e] + rank[i];
        order[d] = i;
        toks[d] = routes[2 * R + i];
    }
}

// ---------------------------------------------------------------- prompt attention on matrix cores
//
// One block (4 waves) per (16 query rows, head); head size 256. The keys of a
// tile are the union of its queries' keys (built on the host, padded to a
// multiple of 64), with a 16-bit mask per key saying which of the 16 queries
// see it. Per block of 64 keys: S = Q·Kᵀ on the matrix cores (bf16 inputs,
// exact products, float32 sums), times `scale` in float32, masked; online
// softmax in float32 (running max and sum per row, as the decoding kernel);
// then O += P·V where each float32 probability is split into three bf16
// parts p1 + p2 + p3 that add up to it exactly, so the products and float32
// sums are those of the float32 probabilities. Output rb(O / l).
#define FA_HD 256
#define FA_KB 64
extern "C" __global__ void __launch_bounds__(128) flash_attn(bf16* out, const bf16* q, const bf16* kc, const bf16* vc, const uint32_t* toff,
                                                            const uint32_t* keys, const uint16_t* masks, int n, int heads, int kv_heads, float scale) {
#ifdef SQ_HAVE_WMMA
    constexpr int HD = FA_HD, KB = FA_KB, QLD = HD + 8, KLD = HD + 8, VLD = KB + 8;
    __shared__ __attribute__((aligned(16))) uint16_t qs[16][QLD];
    __shared__ __attribute__((aligned(16))) uint16_t kv[(KB * KLD > HD * VLD) ? KB * KLD : HD * VLD];
    __shared__ float ss[16][KB + 4];
    __shared__ __attribute__((aligned(16))) uint16_t ps[3][16][VLD];
    __shared__ float corr_s[16], l_s[16];
    __shared__ uint16_t mk[KB];
    const int t = blockIdx.x, h = blockIdx.y, kh = h / (heads / kv_heads);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, lr = lane & 15;
    const int q0 = t * 16;
    const size_t qcols = (size_t)heads * HD, kcols = (size_t)kv_heads * HD;
    // Q tile: 16 rows x 256, 4 x 16-byte loads per thread
    for (int c = tid; c < 16 * HD / 8; c += 128) {
        int r = c / (HD / 8), d = (c % (HD / 8)) * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (q0 + r < n) v = *reinterpret_cast<const uint4*>(q + (size_t)(q0 + r) * qcols + (size_t)h * HD + d);
        *reinterpret_cast<uint4*>(&qs[r][d]) = v;
    }
    // softmax state: thread tid owns row tid/8, entries (tid%8)*8 .. +8
    const int srow = tid >> 3, sc0 = (tid & 7) * 8;
    float m_run = -INFINITY, l_run = 0.0f;
    const sq_f32x8 zero8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    sq_f32x8 o[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int i = 0; i < 8; i++) o[j][i] = 0.0f;
    const uint32_t kbeg = toff[t], kend = toff[t + 1];
    for (uint32_t kb0 = kbeg; kb0 < kend; kb0 += KB) {
        __syncthreads();
        // K rows [key][dim]
        {
            int key = tid >> 1, half = (tid & 1) * (HD / 2);
            size_t p = keys[kb0 + key];
            const uint4* src = reinterpret_cast<const uint4*>(kc + p * kcols + (size_t)kh * HD + half);
            uint4* dst = reinterpret_cast<uint4*>(&kv[key * KLD + half]);
#pragma unroll
            for (int i = 0; i < HD / 16; i++) dst[i] = src[i];
            if (tid < KB) mk[tid] = masks[kb0 + tid];
        }
        __syncthreads();
        // S = Q Kᵀ: this wave's 16 keys
        {
            sq_f32x8 s;
#pragma unroll
            for (int i = 0; i < 8; i++) s[i] = 0.0f;
#pragma unroll 4
            for (int d = 0; d < HD; d += 16) {
                sq_s16x16 a, b;
                const uint4* pa = reinterpret_cast<const uint4*>(&qs[lr][d]);
                const uint4* pb = reinterpret_cast<const uint4*>(&kv[(wave * 16 + lr) * KLD + d]);
                uint4 a0 = pa[0], a1 = pa[1], b0 = pb[0], b1 = pb[1];
                uint32_t ua[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                uint32_t ub[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    a[2 * i] = (short)(ua[i] & 0xFFFF); a[2 * i + 1] = (short)(ua[i] >> 16);
                    b[2 * i] = (short)(ub[i] & 0xFFFF); b[2 * i + 1] = (short)(ub[i] >> 16);
                }
                s += __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, zero8);
            }
            int key = wave * 16 + lr;
            uint32_t mbits = mk[key];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int row = 2 * i + (lane >> 4);
                ss[row][key] = ((mbits >> row) & 1u) ? s[i] * scale : -INFINITY;
            }
        }
        __syncthreads();
        // V transposed [dim][key] into the same buffer; softmax meanwhile
        {
            int key = tid >> 1, half = (tid & 1) * (HD / 2);
            size_t p = keys[kb0 + key];
            const uint4* src = reinterpret_cast<const uint4*>(vc + p * kcols + (size_t)kh * HD + half);
#pragma unroll 4
            for (int i = 0; i < HD / 16; i++) {
                uint4 v = src[i];
                uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    int d = half + i * 8 + 2 * e;
                    kv[d * VLD + key] = (uint16_t)(u[e] & 0xFFFF);
                    kv[(d + 1) * VLD + key] = (uint16_t)(u[e] >> 16);
                }
            }
        }
        {
            float sv[8];
            float mb = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; j++) { sv[j] = ss[srow][sc0 + j]; mb = fmaxf(mb, sv[j]); }
            mb = fmaxf(mb, __shfl_xor(mb, 1, 32));
            mb = fmaxf(mb, __shfl_xor(mb, 2, 32));
            mb = fmaxf(mb, __shfl_xor(mb, 4, 32));
            float mn = fmaxf(m_run, mb);
            float corr = (mn == -INFINITY) ? 1.0f : expf(m_run - mn);
            float ls = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float p = (mn == -INFINITY || sv[j] == -INFINITY) ? 0.0f : expf(sv[j] - mn);
                ls += p;
                uint32_t p1 = bf16_bits(p);
                float r1 = p - __uint_as_float(p1 << 16);
                uint32_t p2 = bf16_bits(r1);
                float r2 = r1 - __uint_as_float(p2 << 16);
                uint32_t p3 = bf16_bits(r2);
                ps[0][srow][sc0 + j] = (uint16_t)p1;
                ps[1][srow][sc0 + j] = (uint16_t)p2;
                ps[2][srow][sc0 + j] = (uint16_t)p3;
            }
            ls += __shfl_xor(ls, 1, 32);
            ls += __shfl_xor(ls, 2, 32);
            ls += __shfl_xor(ls, 4, 32);
            l_run = l_run * corr + ls;
            m_run = mn;
            if ((tid & 7) == 0) corr_s[srow] = corr;
        }
        __syncthreads();
        // O = O * corr + P V for this wave's 64 dims
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float c = corr_s[2 * i + (lane >> 4)];
#pragma unroll
            for (int j = 0; j < 4; j++) o[j][i] *= c;
        }
#pragma unroll
        for (int ks = 0; ks < KB; ks += 16) {
            sq_s16x16 a[3];
#pragma unroll
            for (int part = 0; part < 3; part++) {
                const uint4* pa = reinterpret_cast<const uint4*>(&ps[part][lr][ks]);
                uint4 a0 = pa[0], a1 = pa[1];
                uint32_t ua[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                for (int i = 0; i < 8; i++) { a[part][2 * i] = (short)(ua[i] & 0xFFFF); a[part][2 * i + 1] = (short)(ua[i] >> 16); }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                sq_s16x16 b;
                const uint4* pb = reinterpret_cast<const uint4*>(&kv[(wave * 64 + j * 16 + lr) * VLD + ks]);
                uint4 b0 = pb[0], b1 = pb[1];
                uint32_t ub[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < 8; i++) { b[2 * i] = (short)(ub[i] & 0xFFFF); b[2 * i + 1] = (short)(ub[i] >> 16); }
                sq_f32x8 d1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[0], b, zero8);
                sq_f32x8 d2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[1], b, zero8);
                sq_f32x8 d3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[2], b, zero8);
                o[j] += d1 + (d2 + d3);
            }
        }
    }
    if ((tid & 7) == 0) l_s[srow] = l_run;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int row = 2 * i + (lane >> 4);
        if (q0 + row >= n) continue;
        float l = l_s[row];
        bf16* dst = out + (size_t)(q0 + row) * qcols + (size_t)h * HD + wave * 64 + lr;
#pragma unroll
        for (int j = 0; j < 4; j++) dst[j * 16] = f2b(l > 0.0f ? o[j][i] / l : 0.0f);
    }
#else
    __builtin_trap();
#endif
}

// ---------------------------------------------------------------- the delta rule, more parallel
//
// The gated delta rule (Backend::delta_rule), split two ways. dn_qk_norm normalizes q and
// k of every token at once (float32 [n, hk, 128]: q·rsqrt(Σq² + 1e-6)/sqrt(128),
// k·rsqrt(Σk² + 1e-6)). dn_scan then runs the token loop: the columns of a
// head's state never mix, so one wave takes 32 / DN_LANES columns, DN_LANES
// lanes per column (each holding 128 / DN_LANES rows in registers; 2 measured
// fastest on gfx1151), 256 waves instead of 32 blocks. The next token's q, k,
// gate and value are fetched while the current one is computed, and the
// dot products use 4 partial sums per lane, then a shuffle across the lanes.
#ifndef DN_LANES
#define DN_LANES 2
#endif
extern "C" __global__ void __launch_bounds__(256) dn_qk_norm(float* qn, float* kn, const bf16* qkv, int n, int hk, int cols) {
    int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (wid >= n * hk * 2) return;
    int which = wid & 1, th = wid >> 1, t = th / hk, kh = th % hk;
    const bf16* src = qkv + (size_t)t * cols + (size_t)which * hk * 128 + kh * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; e++) v[e] = b2f(src[e]);
    float ss = warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
    float r = rsqrtf(ss + 1e-6f), scale = rsqrtf(128.0f);
    float* dst = (which ? kn : qn) + ((size_t)t * hk + kh) * 128 + lane * 4;
#pragma unroll
    for (int e = 0; e < 4; e++) dst[e] = which ? v[e] * r : v[e] * r * scale;
}

template <int L>
__device__ void dn_scan_impl(bf16* out, const float* qn, const float* kn, const bf16* qkv, const float* g, const bf16* beta,
                             float* state, int n, int hk, int hv, int dv, int cols) {
    // L lanes share a column: lane L*j + p holds rows p*R .. p*R+R-1 of column j
    constexpr int R = 128 / L;
    const int h = blockIdx.x, lane = threadIdx.x, half = lane % L, c = blockIdx.y * (32 / L) + lane / L;
    const bool ok = c < dv;
    const int kh = h / (hv / hk), r0 = half * R;
    __shared__ __attribute__((aligned(16))) float kq[2][256];
    float s[R];
    float* st = state + (size_t)h * 128 * dv;
#pragma unroll
    for (int i = 0; i < R; i++) s[i] = ok ? st[(size_t)(r0 + i) * dv + c] : 0.0f;
    float4 kr, qr;
    float gn = 0.0f, bn = 0.0f, vn = 0.0f;
    auto fetch = [&](int t) {
        kr = reinterpret_cast<const float4*>(kn + ((size_t)t * hk + kh) * 128)[lane];
        qr = reinterpret_cast<const float4*>(qn + ((size_t)t * hk + kh) * 128)[lane];
        gn = g[(size_t)t * hv + h];
        bn = b2f(beta[(size_t)t * hv + h]);
        vn = ok ? b2f(qkv[(size_t)t * cols + 2 * hk * 128 + h * dv + c]) : 0.0f;
    };
    if (n > 0) {
        fetch(0);
        reinterpret_cast<float4*>(kq[0])[lane] = kr;
        reinterpret_cast<float4*>(kq[0] + 128)[lane] = qr;
    }
    __syncthreads();
    for (int t = 0; t < n; t++) {
        const int buf = t & 1;
        const float decay = expf(gn), b = bn, v = vn;
        if (t + 1 < n) fetch(t + 1);
        const float* ks = kq[buf] + r0;
        const float* qs = kq[buf] + 128 + r0;
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
#pragma unroll
        for (int i = 0; i < R; i += 4) {
            float4 k4 = *reinterpret_cast<const float4*>(ks + i);
            s[i] *= decay; s[i + 1] *= decay; s[i + 2] *= decay; s[i + 3] *= decay;
            m0 = fmaf(s[i], k4.x, m0); m1 = fmaf(s[i + 1], k4.y, m1); m2 = fmaf(s[i + 2], k4.z, m2); m3 = fmaf(s[i + 3], k4.w, m3);
        }
        float m = (m0 + m1) + (m2 + m3);
#pragma unroll
        for (int o = 1; o < L; o <<= 1) m = m + __shfl_xor(m, o, 32);
        const float delta = (v - m) * b;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int i = 0; i < R; i += 4) {
            float4 k4 = *reinterpret_cast<const float4*>(ks + i);
            float4 q4 = *reinterpret_cast<const float4*>(qs + i);
            s[i] = fmaf(k4.x, delta, s[i]); s[i + 1] = fmaf(k4.y, delta, s[i + 1]); s[i + 2] = fmaf(k4.z, delta, s[i + 2]); s[i + 3] = fmaf(k4.w, delta, s[i + 3]);
            o0 = fmaf(s[i], q4.x, o0); o1 = fmaf(s[i + 1], q4.y, o1); o2 = fmaf(s[i + 2], q4.z, o2); o3 = fmaf(s[i + 3], q4.w, o3);
        }
        float o = (o0 + o1) + (o2 + o3);
#pragma unroll
        for (int x = 1; x < L; x <<= 1) o = o + __shfl_xor(o, x, 32);
        if (ok && half == 0) out[(size_t)t * hv * dv + (size_t)h * dv + c] = f2b(o);
        if (t + 1 < n) {
            reinterpret_cast<float4*>(kq[buf ^ 1])[lane] = kr;
            reinterpret_cast<float4*>(kq[buf ^ 1] + 128)[lane] = qr;
        }
        __syncthreads();
    }
    if (ok) {
#pragma unroll
        for (int i = 0; i < R; i++) st[(size_t)(r0 + i) * dv + c] = s[i];
    }
}
extern "C" __global__ void __launch_bounds__(32) dn_scan(bf16* out, const float* qn, const float* kn, const bf16* qkv, const float* g, const bf16* beta,
                                                        float* state, int n, int hk, int hv, int dv, int cols) {
    dn_scan_impl<DN_LANES>(out, qn, kn, qkv, g, beta, state, n, hk, hv, dv, cols);
}
