// SquatchServe CUDA kernels, part 2: fused kernels for the fused block ops
// (squatchserve-core/src/fused.rs) and for decoding speed.
//
// Included from kernels.cu (it uses that file's helpers).
//
// BATCH INVARIANCE. The small-batch kernels here (decoding, MTP verify: n
// up to 8 rows) compute every output row of every token in exactly the same
// way whatever n is: the same lanes add the same products in the same
// order, partial sums are combined in a fixed order, and fmaf is written
// out so the compiler can't contract differently between instantiations.
// Running 1 token or 4 therefore gives the same bits, which is what lets
// MTP drafting give output identical to plain greedy decoding.

#include <mma.h>

#define SMALL_N 8

__device__ __forceinline__ void unpack8(const uint4 v, float f[8]) {
    const __nv_bfloat162* p = (const __nv_bfloat162*)&v;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float2 t = __bfloat1622float2(p[i]);
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

// E2M1 nibble -> float, built from bits (a table in constant memory
// serializes when lanes read different entries):
// magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6; bit 3 is the sign.
__device__ __forceinline__ float e2m1f(uint32_t n) {
    uint32_t m = n & 7u;
    uint32_t bits = m >= 2u ? (((m >> 1) + 126u) << 23) | ((m & 1u) << 22) : (m ? 0x3F000000u : 0u);
    return __uint_as_float(bits | ((n & 8u) << 28));
}

// 8 NVFP4 weights (4 bytes, low nibble first) -> 8 floats rb(e2m1 * sc): the bf16 value of
// ModelOpt's dequantization, as the NVFP4 expert kernels below compute it.
__device__ __forceinline__ void nv4x8(uint32_t v, float sc, float w[8]) {
#ifdef SS_NATIVE_FP4
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float2 t = e2m1x2_f2((v >> (8 * j)) & 0xFFu);
        w[2 * j] = rb(t.x * sc);
        w[2 * j + 1] = rb(t.y * sc);
    }
#else
#pragma unroll
    for (int e = 0; e < 8; e++) w[e] = rb(e2m1f(v >> (4 * e)) * sc);
#endif
}

// 8 FP8 E4M3 weights (8 bytes) -> 8 floats rb(fp8 * sc): the bf16 value of the block-scaled
// dequantization (LinearWeight::Fp8Block), with the hardware conversion where there is one.
__device__ __forceinline__ void f8x8(uint2 v, float sc, float w[8]) {
    const uint32_t ws[2] = {v.x, v.y};
#pragma unroll
    for (int q = 0; q < 2; q++) {
#ifdef SS_NATIVE_FP8
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float2 t = e4m3x2_f2(ws[q] >> (16 * j));
            w[4 * q + 2 * j] = rb(t.x * sc);
            w[4 * q + 2 * j + 1] = rb(t.y * sc);
        }
#else
#pragma unroll
        for (int e = 0; e < 4; e++) w[4 * q + e] = rb(fp8_e4m3((ws[q] >> (8 * e)) & 0xFF) * sc);
#endif
    }
}

// 8 signed 8-bit integers (two's complement, one per byte, low byte first) times their group's
// float32 scale: the weight is q * scale in float32, not rounded to bf16 (LinearWeight::Quant).
__device__ __forceinline__ void i8x8(uint2 v, float sc, float w[8]) {
    const uint32_t ws[2] = {v.x, v.y};
#pragma unroll
    for (int q = 0; q < 2; q++) {
#pragma unroll
        for (int e = 0; e < 4; e++) w[4 * q + e] = (float)(int8_t)((ws[q] >> (8 * e)) & 0xFF) * sc;
    }
}

// ---------------------------------------------------------------- small-n GEMV (bf16, NVFP4, FP8 or int8 weights)

#define GV_SEGS 6
struct GvSeg {
    const bf16* w;  // [rows, K] bf16, or NVFP4 packed [rows, K/2] when s is set
    bf16* y;        // y[t * ldy + row]
    int rows;
    int ldy;
    int epi;        // 0: rb(acc)  1: hc down  2: hc inject  3: sigmoid
    float c;        // epilogue constant (1/S for hc)
    const uint8_t* s;  // NVFP4: E4M3 scales [rows, K/16]; FP8: float32 block scales; null for bf16
    float g;        // NVFP4: the matrix's global scale (weight_scale_2)
    int f8;         // 0, or FP8 E4M3 weights [rows, K]: 1 | sh0 << 8 | sh1 << 16, the block's
                    // log2 rows / columns (a block covers the whole matrix when its shift >= 24);
                    // with bit 1 set (F8_INT8) the bytes are int8 and the weight q * scale
};
struct GvArgs {
    GvSeg seg[GV_SEGS];
    int row_start[GV_SEGS + 1];
    int nseg;
    const bf16* x;  // [n, ldx]
    int ldx;
    int K;
    int n;
    int ksplit;     // warps per row (1, 2, 4 or 8); K/ksplit is a multiple of 256
};
static_assert(sizeof(GvSeg) == 48, "GvSeg layout (src/lib.rs)");
static_assert(sizeof(GvArgs) == 344, "GvArgs layout (src/lib.rs)");

__device__ __forceinline__ float gv_epilogue(float acc, int epi, float c) {
    float v = rb(acc);
    if (epi == 1) {  // m = rb(silu(rb(v * c)))
        v = rb(v * c);
        return silu_f(v);
    }
    if (epi == 2) {  // iw = rb(2 * rb(sigmoid(rb(v * c))))
        v = rb(v * c);
        v = rb(sigmoid_f(v));
        return v * 2.0f;
    }
    if (epi == 3) return sigmoid_f(v);
    return v;
}

template <int N>
__device__ __forceinline__ void gv_step(float acc[N], const uint4 wv, const bf16* __restrict__ x, int ldx, int k, int n) {
    float wf[8];
    unpack8(wv, wf);
#pragma unroll
    for (int t = 0; t < N; t++) {
        if (t < n) {
            uint4 xv = __ldg((const uint4*)(x + (size_t)t * ldx + k));
            float xf[8];
            unpack8(xv, xf);
#pragma unroll
            for (int e = 0; e < 8; e++) acc[t] = fmaf(xf[e], wf[e], acc[t]);
        }
    }
}

// acc[t] += sum over this lane's columns, k ascending (the same order for
// every N, so a row's result doesn't depend on the batch). Weight loads are
// issued GV_U at a time before any math, to keep enough bytes in flight.
#define GV_U 8
template <int N>
__device__ __forceinline__ void gv_dot(float acc[N], const bf16* __restrict__ w, const bf16* __restrict__ x, int ldx, int k0, int k1, int lane, int n) {
    int k = k0 + lane * 8;
    for (; k + (GV_U - 1) * 256 < k1; k += GV_U * 256) {
        uint4 wv[GV_U];
#pragma unroll
        for (int u = 0; u < GV_U; u++) wv[u] = __ldg((const uint4*)(w + k + u * 256));
#pragma unroll
        for (int u = 0; u < GV_U; u++) gv_step<N>(acc, wv[u], x, ldx, k + u * 256, n);
    }
    for (; k < k1; k += 256) gv_step<N>(acc, __ldg((const uint4*)(w + k)), x, ldx, k, n);
}

// The NVFP4 form of gv_step / gv_dot: the same lane columns and sum order as for bf16 (8
// columns per lane per 256, k ascending), each weight rb(e2m1 * fp8(scale) * g). A step
// reads 4 weight bytes and one scale byte per lane, so loads are issued in groups of up
// to 16 before any math.
template <int N>
__device__ __forceinline__ void gv_step4(float acc[N], uint32_t wv, float sc, const bf16* __restrict__ x, int ldx, int k, int n) {
    float wf[8];
    nv4x8(wv, sc, wf);
#pragma unroll
    for (int t = 0; t < N; t++) {
        if (t < n) {
            uint4 xv = __ldg((const uint4*)(x + (size_t)t * ldx + k));
            float xf[8];
            unpack8(xv, xf);
#pragma unroll
            for (int e = 0; e < 8; e++) acc[t] = fmaf(xf[e], wf[e], acc[t]);
        }
    }
}

template <int N, int U>
__device__ __forceinline__ void gv_group4(float acc[N], const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc, float g, const bf16* __restrict__ x, int ldx, int k, int n) {
    uint32_t wv[U];
    uint8_t sv[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
        wv[u] = __ldg((const unsigned int*)(w + (k + u * 256) / 2));
        sv[u] = __ldg(sc + (k + u * 256) / 16);
    }
#pragma unroll
    for (int u = 0; u < U; u++) gv_step4<N>(acc, wv[u], fp8_e4m3(sv[u]) * g, x, ldx, k + u * 256, n);
}

template <int N>
__device__ __forceinline__ void gv_dot4(float acc[N], const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc, float g, const bf16* __restrict__ x, int ldx,
                                        int k0, int k1, int lane, int n) {
    int k = k0 + lane * 8;
    for (; k + 15 * 256 < k1; k += 16 * 256) gv_group4<N, 16>(acc, w, sc, g, x, ldx, k, n);
    if (k + 7 * 256 < k1) { gv_group4<N, 8>(acc, w, sc, g, x, ldx, k, n); k += 8 * 256; }
    if (k + 3 * 256 < k1) { gv_group4<N, 4>(acc, w, sc, g, x, ldx, k, n); k += 4 * 256; }
    for (; k < k1; k += 256) gv_group4<N, 1>(acc, w, sc, g, x, ldx, k, n);
}

// The FP8 form: the same lane columns and sum order again (8 columns per lane per 256, k
// ascending); a step reads 8 weight bytes and the float32 scale of the lane's block (a block
// is at least 8 columns wide, so the lane's 8 columns share it). `sr` is the scale row of this
// weight row's block row, `sh1` the block's log2 width.
template <int N, bool I8>
__device__ __forceinline__ void gv_step8(float acc[N], uint2 wv, float sc, const bf16* __restrict__ x, int ldx, int k, int n) {
    float wf[8];
    if (I8)
        i8x8(wv, sc, wf);
    else
        f8x8(wv, sc, wf);
#pragma unroll
    for (int t = 0; t < N; t++) {
        if (t < n) {
            uint4 xv = __ldg((const uint4*)(x + (size_t)t * ldx + k));
            float xf[8];
            unpack8(xv, xf);
#pragma unroll
            for (int e = 0; e < 8; e++) acc[t] = fmaf(xf[e], wf[e], acc[t]);
        }
    }
}

template <int N, int U, bool I8>
__device__ __forceinline__ void gv_group8(float acc[N], const uint8_t* __restrict__ w, const float* __restrict__ sr, int sh1, const bf16* __restrict__ x, int ldx, int k, int n) {
    uint2 wv[U];
    float sv[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
        wv[u] = __ldg((const uint2*)(w + k + u * 256));
        sv[u] = __ldg(sr + ((k + u * 256) >> sh1));
    }
#pragma unroll
    for (int u = 0; u < U; u++) gv_step8<N, I8>(acc, wv[u], sv[u], x, ldx, k + u * 256, n);
}

// I8: the bytes are int8 (bit F8_INT8 of GvSeg::f8), each weight q * scale in float32
template <int N, bool I8>
__device__ __forceinline__ void gv_dot8(float acc[N], const uint8_t* __restrict__ w, const float* __restrict__ sr, int sh1, const bf16* __restrict__ x, int ldx,
                                        int k0, int k1, int lane, int n) {
    int k = k0 + lane * 8;
    for (; k + 15 * 256 < k1; k += 16 * 256) gv_group8<N, 16, I8>(acc, w, sr, sh1, x, ldx, k, n);
    if (k + 7 * 256 < k1) { gv_group8<N, 8, I8>(acc, w, sr, sh1, x, ldx, k, n); k += 8 * 256; }
    if (k + 3 * 256 < k1) { gv_group8<N, 4, I8>(acc, w, sr, sh1, x, ldx, k, n); k += 4 * 256; }
    for (; k < k1; k += 256) gv_group8<N, 1, I8>(acc, w, sr, sh1, x, ldx, k, n);
}

// The scale row of FP8 row r, and the block's log2 width (f8 = GvSeg::f8, K the row length).
__device__ __forceinline__ const float* f8_scale_row(const uint8_t* s, int f8, int r, int K, int* sh1) {
    int sh0 = min((f8 >> 8) & 0xFF, 24), s1 = min((f8 >> 16) & 0xFF, 24);
    *sh1 = s1;
    int ncb = (K + (1 << s1) - 1) >> s1;
    return (const float*)s + (size_t)(r >> sh0) * ncb;
}

template <int N>
__device__ void gemv_impl(const GvArgs& a) {
    int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    int ks = a.ksplit;
    int rows_per_block = 8 / ks;
    int row = blockIdx.x * rows_per_block + wib / ks;
    int part = wib % ks;
    int total = a.row_start[a.nseg];
    __shared__ float partial[8][N];
    bool live = row < total;
    int sidx = 0;
    if (live) {
        while (row >= a.row_start[sidx + 1]) sidx++;
    }
    float acc[N];
#pragma unroll
    for (int t = 0; t < N; t++) acc[t] = 0.0f;
    if (live) {
        const GvSeg& s = a.seg[sidx];
        int r = row - a.row_start[sidx];
        int kc = a.K / ks;
        if (s.f8) {
            int sh1;
            const float* sr = f8_scale_row(s.s, s.f8, r, a.K, &sh1);
            if (s.f8 & 2)
                gv_dot8<N, true>(acc, (const uint8_t*)s.w + (size_t)r * a.K, sr, sh1, a.x, a.ldx, part * kc, (part + 1) * kc, lane, a.n);
            else
                gv_dot8<N, false>(acc, (const uint8_t*)s.w + (size_t)r * a.K, sr, sh1, a.x, a.ldx, part * kc, (part + 1) * kc, lane, a.n);
        } else if (s.s)
            gv_dot4<N>(acc, (const uint8_t*)s.w + (size_t)r * (a.K / 2), s.s + (size_t)r * (a.K / 16), s.g, a.x, a.ldx, part * kc, (part + 1) * kc, lane, a.n);
        else
            gv_dot<N>(acc, s.w + (size_t)r * a.K, a.x, a.ldx, part * kc, (part + 1) * kc, lane, a.n);
    }
#pragma unroll
    for (int t = 0; t < N; t++) acc[t] = warp_sum(acc[t]);
    if (ks > 1) {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < N; t++) partial[wib][t] = acc[t];
        }
        __syncthreads();
        if (part != 0) return;
        for (int t = 0; t < N; t++) {
            float v = 0.0f;
            for (int p = 0; p < ks; p++) v += partial[wib + p][t];
            acc[t] = v;
        }
    }
    if (!live || lane != 0) return;
    const GvSeg& s = a.seg[sidx];
    int r = row - a.row_start[sidx];
    for (int t = 0; t < a.n && t < N; t++) s.y[(size_t)t * s.ldy + r] = f2b(gv_epilogue(acc[t], s.epi, s.c));
}

extern "C" {

__global__ void __launch_bounds__(256) gemv_n1(const GvArgs a) { gemv_impl<1>(a); }
__global__ void __launch_bounds__(256) gemv_n2(const GvArgs a) { gemv_impl<2>(a); }
__global__ void __launch_bounds__(256) gemv_n4(const GvArgs a) { gemv_impl<4>(a); }
__global__ void __launch_bounds__(256) gemv_n8(const GvArgs a) { gemv_impl<8>(a); }

// ---------------------------------------------------------------- hyper-connections

// x[t, i] = rb( sum_s rb(u_s * xn[t, s*D + i]) / S ),  u_s = rb(sigmoid(rb(m[t,:] . up[s*D + i, :])))
// One warp per (t, i). R (the low rank) is a multiple of 256.
__global__ void hc_up_mix(bf16* out, const bf16* m, const bf16* up, const bf16* xn, int n, int D, int S, int R) {
    size_t wid = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= (size_t)n * D) return;
    int t = wid / D, i = wid % D;
    float acc = 0.0f;
    for (int s = 0; s < S; s++) {
        float d[1] = {0.0f};
        gv_dot<1>(d, up + (size_t)(s * D + i) * R, m + (size_t)t * R, R, 0, R, lane, 1);
        float u = rb(sigmoid_f(rb(warp_sum(d[0]))));
        acc += rb(u * b2f(xn[(size_t)t * S * D + (size_t)s * D + i]));
    }
    if (lane == 0) out[(size_t)t * D + i] = f2b(acc / (float)S);
}

// hc_up_mix with NVFP4 `up` ([S*D, R/2] packed, scales [S*D, R/16], global g): same sums.
__global__ void hc_up_mix_fp4(bf16* out, const bf16* m, const uint8_t* upw, const uint8_t* ups, float g, const bf16* xn, int n, int D, int S, int R) {
    size_t wid = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= (size_t)n * D) return;
    int t = wid / D, i = wid % D;
    float acc = 0.0f;
    for (int s = 0; s < S; s++) {
        float d[1] = {0.0f};
        size_t row = (size_t)s * D + i;
        gv_dot4<1>(d, upw + row * (R / 2), ups + row * (R / 16), g, m + (size_t)t * R, R, 0, R, lane, 1);
        float u = rb(sigmoid_f(rb(warp_sum(d[0]))));
        acc += rb(u * b2f(xn[(size_t)t * S * D + (size_t)s * D + i]));
    }
    if (lane == 0) out[(size_t)t * D + i] = f2b(acc / (float)S);
}

// ---------------------------------------------------------------- MoE

// Routing, one warp per token: softmax (float32) over E bf16 logits, top-k (ties keep
// the lower expert index), renormalize, round to bf16. Lane l holds experts l, l+32, ...
__global__ void moe_topk(int* expert, float* weight, const bf16* logits, int ldl, int n, int E, int k, int normalize) {
    int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (t >= n) return;
    const int PER = 32;  // E <= 1024
    float p[PER];
    unsigned taken = 0;
    int per = (E + 31) / 32;
    float mx = -INFINITY;
    for (int j = 0; j < per; j++) {
        int e = j * 32 + lane;
        p[j] = e < E ? b2f(logits[(size_t)t * ldl + e]) : -INFINITY;
        mx = fmaxf(mx, p[j]);
    }
    mx = warp_max(mx);
    float sum = 0.0f;
    for (int j = 0; j < per; j++) {
        int e = j * 32 + lane;
        p[j] = e < E ? expf(p[j] - mx) : 0.0f;
        sum += p[j];
    }
    sum = warp_sum(sum);
    for (int j = 0; j < per; j++) p[j] = p[j] / sum;
    float chosen_p[32];
    int chosen_e[32];
    float total = 0.0f;
    for (int r = 0; r < k; r++) {
        float bp = -1.0f;
        int be = 0x7fffffff;
        for (int j = 0; j < per; j++) {
            int e = j * 32 + lane;
            if (e < E && !(taken >> j & 1u) && p[j] > bp) { bp = p[j]; be = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float op = __shfl_xor_sync(0xffffffff, bp, o);
            int oe = __shfl_xor_sync(0xffffffff, be, o);
            if (op > bp || (op == bp && oe < be)) { bp = op; be = oe; }
        }
        if (be >= E) {
            // nothing beat -1: the probabilities are NaN (a NaN/Inf router
            // logit from a bad checkpoint). Take the lowest expert not yet
            // chosen, with weight 0, so no index can run past E.
            int fe = 0x7fffffff;
            for (int j = 0; j < per; j++) {
                int e = j * 32 + lane;
                if (e < E && !(taken >> j & 1u)) { fe = e; break; }
            }
            for (int o = 16; o > 0; o >>= 1) fe = min(fe, __shfl_xor_sync(0xffffffff, fe, o));
            be = fe < E ? fe : 0;
            bp = 0.0f;
        }
        if ((be & 31) == lane) taken |= 1u << (be >> 5);
        chosen_p[r] = bp;
        chosen_e[r] = be;
        total += bp;
    }
    if (lane == 0) {
        for (int r = 0; r < k; r++) {
            float w = normalize ? chosen_p[r] / total : chosen_p[r];
            expert[t * k + r] = chosen_e[r];
            weight[t * k + r] = rb(w);
        }
    }
}

// hc_up_mix with FP8 `up` ([S*D, R] E4M3, float32 block scales, f8 as GvSeg::f8; or int8 with
// F8_INT8 set): same sums.
__global__ void hc_up_mix_fp8(bf16* out, const bf16* m, const uint8_t* upw, const uint8_t* ups, int f8, const bf16* xn, int n, int D, int S, int R) {
    size_t wid = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= (size_t)n * D) return;
    int t = wid / D, i = wid % D;
    float acc = 0.0f;
    for (int s = 0; s < S; s++) {
        float d[1] = {0.0f};
        int row = s * D + i, sh1;
        const float* sr = f8_scale_row(ups, f8, row, R, &sh1);
        if (f8 & 2)
            gv_dot8<1, true>(d, upw + (size_t)row * R, sr, sh1, m + (size_t)t * R, R, 0, R, lane, 1);
        else
            gv_dot8<1, false>(d, upw + (size_t)row * R, sr, sh1, m + (size_t)t * R, R, 0, R, lane, 1);
        float u = rb(sigmoid_f(rb(warp_sum(d[0]))));
        acc += rb(u * b2f(xn[(size_t)t * S * D + (size_t)s * D + i]));
    }
    if (lane == 0) out[(size_t)t * D + i] = f2b(acc / (float)S);
}

// 16 FP8 values (one uint4) times 16 bf16 activations, dequantized as the reference does.
__device__ __forceinline__ float fp8_dot16(uint4 wv, float sc, const bf16* x, float acc) {
    const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
    uint4 xa = *(const uint4*)x, xb = *(const uint4*)(x + 8);
    float xf[16];
    unpack8(xa, xf);
    unpack8(xb, xf + 8);
#pragma unroll
    for (int q = 0; q < 4; q++) {
#ifdef SS_NATIVE_FP8
        // one hardware conversion per two weights; same products, same order
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float2 w = e4m3x2_f2(ws[q] >> (16 * j));
            acc = fmaf(xf[4 * q + 2 * j], rb(w.x * sc), acc);
            acc = fmaf(xf[4 * q + 2 * j + 1], rb(w.y * sc), acc);
        }
#else
#pragma unroll
        for (int e = 0; e < 4; e++) {
            float wv1 = rb(fp8_e4m3((ws[q] >> (8 * e)) & 0xFF) * sc);
            acc = fmaf(xf[4 * q + e], wv1, acc);
        }
#endif
    }
    return acc;
}

// gate and up for each route, then SwiGLU:
//   a[r, row] = rb( rb(silu(rb(gate_e . x))) * rb(up_e . x) ),  e = expert[r], token r / k.
// grid (inter / 8, routes); one warp per row. K multiple of 512, b1 multiple of 16.
__global__ void __launch_bounds__(256) moe_gateup_fp8(bf16* a, const bf16* x, int ldx, const int* expert, int k,
                                                     const uint64_t* gw, const uint64_t* gs, const uint64_t* uw, const uint64_t* us,
                                                     int inter, int K, int b0, int b1) {
    int r = blockIdx.y;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= inter) return;
    int e = expert[r];
    int sk = (K + b1 - 1) / b1;
    const uint8_t* g = (const uint8_t*)gw[e] + (size_t)row * K;
    const uint8_t* u = (const uint8_t*)uw[e] + (size_t)row * K;
    const float* gsc = (const float*)gs[e] + (size_t)(row / b0) * sk;
    const float* usc = (const float*)us[e] + (size_t)(row / b0) * sk;
    const bf16* xr = x + (size_t)(r / k) * ldx;
    float ag = 0.0f, au = 0.0f;
#pragma unroll 2
    for (int c = lane * 16; c < K; c += 512) {
        uint4 gv = __ldg((const uint4*)(g + c));
        uint4 uv = __ldg((const uint4*)(u + c));
        ag = fp8_dot16(gv, gsc[c / b1], xr + c, ag);
        au = fp8_dot16(uv, usc[c / b1], xr + c, au);
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    if (lane == 0) a[(size_t)r * inter + row] = f2b(rb(silu_f(rb(ag))) * rb(au));
}

// down for each route, the weighted sum over the token's routes (slot order), the shared
// expert, and the final add:
//   routed = rb( sum_j rb( rb(down_e . a[t*k+j]) * w[t*k+j] ) )
//   sh     = rb( rb(sh_down . rb(rb(silu(gsh)) * ush)) * sg )
//   y[t,i] = rb( routed + sh )
// One warp per (t, i). inter multiple of 512.
__global__ void __launch_bounds__(256) moe_down_fp8(bf16* y, const bf16* a, const int* expert, const float* weight, int k,
                                                   const uint64_t* dw, const uint64_t* ds, int D, int inter, int b0, int b1,
                                                   const bf16* sh_down, const bf16* gsh, const bf16* ush, int ldsh, const bf16* sg, int ldsg, int n) {
    size_t wid = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= (size_t)n * D) return;
    int t = wid / D, i = wid % D;
    int sk = (inter + b1 - 1) / b1;
    float routed = 0.0f;
    for (int j = 0; j < k; j++) {
        int r = t * k + j;
        int e = expert[r];
        const uint8_t* w = (const uint8_t*)dw[e] + (size_t)i * inter;
        const float* sc = (const float*)ds[e] + (size_t)(i / b0) * sk;
        float acc = 0.0f;
        for (int c = lane * 16; c < inter; c += 512) acc = fp8_dot16(__ldg((const uint4*)(w + c)), sc[c / b1], a + (size_t)r * inter + c, acc);
        acc = warp_sum(acc);
        routed += rb(rb(acc) * weight[r]);
    }
    // shared expert (bf16 weights), SwiGLU formed on the fly
    float acc = 0.0f;
    const bf16* wr = sh_down + (size_t)i * inter;
    for (int c = lane * 8; c < inter; c += 256) {
        float wf[8], gf[8], uf[8];
        unpack8(__ldg((const uint4*)(wr + c)), wf);
        unpack8(*(const uint4*)(gsh + (size_t)t * ldsh + c), gf);
        unpack8(*(const uint4*)(ush + (size_t)t * ldsh + c), uf);
#pragma unroll
        for (int e = 0; e < 8; e++) acc = fmaf(rb(rb(silu_f(gf[e])) * uf[e]), wf[e], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float sh = rb(rb(acc) * b2f(sg[(size_t)t * ldsg]));
        y[(size_t)t * D + i] = f2b(rb(routed) + sh);
    }
}

// ---------------------------------------------------------------- DeltaNet

// Causal depthwise conv with SiLU, state updated in place; one thread per channel, tokens in order.
// u = state rows ++ x rows; y[t,c] = rb(silu(rb(sum_j w[c,j] * u[t + j*dil, c]))).
// ckpt (optional): ckpt[t] = the state after token t, for t < n-1 (MTP rollback).
__global__ void conv_step(bf16* out, const bf16* x, int ldx, const bf16* w, bf16* state, bf16* ckpt, int n, int C, int K, int dil, int do_silu) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    int hist = (K - 1) * dil;
    // u[idx] for idx < hist is the old state, after that x
    for (int t = 0; t < n; t++) {
        float acc = 0.0f;
        for (int j = 0; j < K; j++) {
            int ui = t + j * dil;
            float u = ui < hist ? b2f(state[(size_t)ui * C + ch]) : b2f(x[(size_t)(ui - hist) * ldx + ch]);
            acc += b2f(w[(size_t)ch * K + j]) * u;
        }
        float v = rb(acc);
        out[(size_t)t * C + ch] = f2b(do_silu ? silu_f(v) : v);
        if (ckpt != nullptr && t + 1 < n) {
            for (int r = 0; r < hist; r++) {
                int ui = t + 1 + r;
                bf16 val = ui < hist ? state[(size_t)ui * C + ch] : x[(size_t)(ui - hist) * ldx + ch];
                ckpt[(size_t)t * hist * C + (size_t)r * C + ch] = val;
            }
        }
    }
    // new state: last hist rows of u (reads of old rows happen before their overwrite: r + n > r)
    for (int r = 0; r < hist; r++) {
        int ui = n + r;
        bf16 val = ui < hist ? state[(size_t)ui * C + ch] : x[(size_t)(ui - hist) * ldx + ch];
        state[(size_t)r * C + ch] = val;
    }
}

// Gates + delta rule + gated RMS norm for one value head per block (128 threads = dv = dk).
//   g = -exp(a_log) * softplus(a + dt_bias), beta = rb(sigmoid(b))
//   (delta rule as delta_rule_impl)   o -> rb(o)
//   y = rb( rb(w * rb(o * rsqrt(mean(o^2) + eps))) * sigmoid(z) )
// ckpt (optional): the state after token t for t < n-1.
__global__ void __launch_bounds__(128) dn_fused_128(bf16* out, const bf16* qkv, int ldq, const bf16* z, int ldz, const bf16* av, const bf16* bv, int ldab,
                                                    const bf16* a_log, const bf16* dt_bias, const bf16* nw, float* state, float* ckpt,
                                                    int n, int hk, int hv, float eps) {
    const int DK = 128, dv = 128;
    int h = blockIdx.x, j = threadIdx.x;
    int ratio = hv / hk, kh = h / ratio;
    __shared__ float qs[DK], ks[DK];
    float s[DK];
    float* st = state + (size_t)h * DK * dv;
#pragma unroll
    for (int i = 0; i < DK; i++) s[i] = st[(size_t)i * dv + j];
    float scale = rsqrtf((float)DK);
    float alog = expf(b2f(a_log[h])), dtb = b2f(dt_bias[h]);
    float wn = b2f(nw[j]);
    for (int t = 0; t < n; t++) {
        const bf16* row = qkv + (size_t)t * ldq;
        float xg = b2f(av[(size_t)t * ldab + h]) + dtb;
        float sp = xg > 20.0f ? xg : log1pf(expf(xg));
        float g = -alog * sp;
        float b = rb(sigmoid_f(b2f(bv[(size_t)t * ldab + h])));
        float qv = b2f(row[kh * DK + j]), kv = b2f(row[hk * DK + kh * DK + j]);
        float qn = block_sum(qv * qv), kn = block_sum(kv * kv);
        qs[j] = qv * rsqrtf(qn + 1e-6f) * scale;
        ks[j] = kv * rsqrtf(kn + 1e-6f);
        __syncthreads();
        float decay = expf(g);
        float v = b2f(row[2 * hk * DK + h * dv + j]);
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; i++) { s[i] *= decay; m += s[i] * ks[i]; }
        float delta = (v - m) * b;
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; i++) { s[i] += ks[i] * delta; o += s[i] * qs[i]; }
        __syncthreads();
        float ob = rb(o);
        float ss = block_sum(ob * ob);
        float inv = rsqrtf(ss / (float)dv + eps);
        float nrm = rb(ob * inv);
        float aa = rb(wn * nrm);
        out[(size_t)t * hv * dv + (size_t)h * dv + j] = f2b(aa * sigmoid_f(b2f(z[(size_t)t * ldz + h * dv + j])));
        if (ckpt != nullptr && t + 1 < n) {
            float* c = ckpt + (size_t)t * hv * DK * dv + (size_t)h * DK * dv;
#pragma unroll
            for (int i = 0; i < DK; i++) c[(size_t)i * dv + j] = s[i];
        }
    }
#pragma unroll
    for (int i = 0; i < DK; i++) st[(size_t)i * dv + j] = s[i];
}

// ---------------------------------------------------------------- sparse attention

// RMS norm (unit offset) over one head of `hd` values held by one block, then rotary on
// the first `rot` dims, exactly as rms_norm + rope do it. sm: hd floats of scratch.
__device__ void norm_rope_head(bf16* dst, const bf16* src, const bf16* w, int hd, int rot, float eps, uint32_t pos, const float* inv_freq, float* sm) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) { float v = b2f(src[i]); ss += v * v; }
    ss = block_sum(ss);
    float inv = rsqrtf(ss / (float)hd + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) sm[i] = rb(b2f(src[i]) * inv * (b2f(w[i]) + 1.0f));
    __syncthreads();
    int half = rot / 2;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        if (d >= rot) { dst[d] = f2b(sm[d]); continue; }
        int jj = d < half ? d : d - half;
        float ang = (float)pos * inv_freq[jj];
        float c = rb((float)cos((double)ang)), s = rb((float)sin((double)ang));
        float x1 = sm[jj], x2 = sm[jj + half];
        float y = d < half ? rb(rb(x1 * c) + rb(-x2 * s)) : rb(rb(x2 * c) + rb(x1 * s));
        dst[d] = f2b(y);
    }
    __syncthreads();
}

// After the projections: q/k norms + rope, the cache writes, the indexer query.
// Blocks per token: H (q heads) + Hkv (k heads) + Hi (indexer q heads) + 1 (gate copy, indexer key).
__global__ void attn_prep(bf16* q_out, bf16* gate_out, bf16* iq_out, const bf16* qg, int ldqg, const bf16* kraw, int ldk, const bf16* qk, int ldqk,
                          bf16* kc, bf16* idx_raw, const bf16* q_norm, const bf16* k_norm, const bf16* iq_norm, const uint32_t* pos, const float* inv_freq,
                          int p0, int H, int Hkv, int hd, int Hi, int di, int rot, float eps) {
    __shared__ float sm[512];
    int per = H + Hkv + Hi + 1;
    int t = blockIdx.x / per, b = blockIdx.x % per;
    uint32_t p = pos[t];
    if (b < H) {
        norm_rope_head(q_out + (size_t)t * H * hd + (size_t)b * hd, qg + (size_t)t * ldqg + (size_t)b * 2 * hd, q_norm, hd, rot, eps, p, inv_freq, sm);
    } else if (b < H + Hkv) {
        int kh = b - H;
        norm_rope_head(kc + (size_t)(p0 + t) * Hkv * hd + (size_t)kh * hd, kraw + (size_t)t * ldk + (size_t)kh * hd, k_norm, hd, rot, eps, p, inv_freq, sm);
    } else if (b < H + Hkv + Hi) {
        int ih = b - H - Hkv;
        norm_rope_head(iq_out + (size_t)t * Hi * di + (size_t)ih * di, qk + (size_t)t * ldqk + (size_t)ih * di, iq_norm, di, rot, eps, p, inv_freq, sm);
    } else {
        for (int i = threadIdx.x; i < H * hd; i += blockDim.x) {
            int h = i / hd, d = i % hd;
            gate_out[(size_t)t * H * hd + i] = qg[(size_t)t * ldqg + (size_t)h * 2 * hd + hd + d];
        }
        for (int i = threadIdx.x; i < di; i += blockDim.x) idx_raw[(size_t)(p0 + t) * di + i] = qk[(size_t)t * ldqk + (size_t)Hi * di + i];
    }
}

// ---- indexer key selection (Backend::attention_indexed) ----
// One block of 256 per query. Group g's sort key is (score in total order,
// then lower g first) packed into 64 bits, so keys are distinct; the
// budget-th largest is found bit by bit (count(K >= T) >= budget), and the
// chosen groups are written in increasing order, each expanded to its gs
// positions, followed by the unfinished tail: the same list the host
// builds (selected_keys in backend.rs).
__device__ __forceinline__ unsigned long long idx_key(float s, uint32_t g) {
    uint32_t b = __float_as_uint(s);
    uint32_t o = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((unsigned long long)o << 32) | (0xFFFFFFFFu - g);
}
__device__ __forceinline__ uint32_t block_sum256(uint32_t v, uint32_t* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    uint32_t t = 0;
    for (int w = 0; w < 8; w++) t += sh[w];
    return t;
}
__global__ void idx_select(uint32_t* keys, const uint32_t* off, const float* scores, const uint32_t* pos, int ldm, int budget, int gs) {
    __shared__ uint32_t sh[8];
    int i = blockIdx.x, tid = threadIdx.x;
    uint32_t p = pos[i], base = off[i];
    uint32_t cg = (p + 1) / gs;
    const float* row = scores + (size_t)i * ldm;
    if (cg <= (uint32_t)budget) {
        for (uint32_t k = tid; k <= p; k += 256) keys[base + k] = k;
        return;
    }
    unsigned long long T = 0;
    for (int bit = 63; bit >= 0; bit--) {
        unsigned long long cand = T | (1ull << bit);
        uint32_t c = 0;
        for (uint32_t g = tid; g < cg; g += 256) c += idx_key(row[g], g) >= cand;
        if (block_sum256(c, sh) >= (uint32_t)budget) T = cand;
    }
    __shared__ uint32_t wpre[8];
    uint32_t run = 0;
    int lane = tid & 31, warp = tid >> 5;
    for (uint32_t g0 = 0; g0 < cg; g0 += 256) {
        uint32_t g = g0 + tid;
        bool f = g < cg && idx_key(row[g], g) >= T;
        uint32_t bal = __ballot_sync(0xffffffffu, f);
        __syncthreads();
        if (lane == 0) wpre[warp] = __popc(bal);
        __syncthreads();
        uint32_t before = run;
        for (int w = 0; w < warp; w++) before += wpre[w];
        before += __popc(bal & ((1u << lane) - 1u));
        if (f)
            for (int j = 0; j < gs; j++) keys[base + (size_t)before * gs + j] = g * gs + j;
        for (int w = 0; w < 8; w++) run += wpre[w];
    }
    for (uint32_t k = cg * gs + tid; k <= p; k += 256) keys[base + (size_t)budget * gs + (k - cg * gs)] = k;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// attn_split for head size 256 (8 values per lane) with its arrays at fixed
// size, so they stay in registers: built from the sm_121a PTX, the general
// version below keeps qv/acc in local memory (indexed by the runtime `per`)
// and ran 4.5x slower than the JIT-compiled compute_80 code (2026-12-06).
// The same operations in the same order as the per == 8 branch below, so the
// same bits. Only in code for compute capability 12.0 and up (GB10's sm_121a
// here); the 3090 and portable code are as before. (Keep the two copies in step.)
__device__ __forceinline__ void attn_split_hd256(float* part, const bf16* q, const bf16* kc, const bf16* vc, const uint32_t* keys, uint32_t base,
                                                 uint32_t a, uint32_t b, int i, int h, int kh, int heads, int hd, size_t qcols, size_t kcols,
                                                 float scale, int splits, int s, int lane) {
    float qv[8], acc[8];
#pragma unroll
    for (int e = 0; e < 8; e++) { qv[e] = b2f(q[i * qcols + (size_t)h * hd + lane * 8 + e]); acc[e] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (uint32_t kk = a; kk < b; kk += 8) {
        int cnt = min(8u, b - kk);
        float d[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {
            d[u] = -INFINITY;
            if (u < cnt) {
                size_t p = keys ? keys[base + kk + u] : kk + u;
                float kf[8];
                unpack8(*(const uint4*)(kc + p * kcols + (size_t)kh * hd + lane * 8), kf);
                float x = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; e++) x = fmaf(qv[e], kf[e], x);
                d[u] = x;
            }
        }
        float mn = m;
#pragma unroll
        for (int u = 0; u < 8; u++) {
            if (u < cnt) {
                d[u] = warp_sum(d[u]) * scale;
                mn = fmaxf(mn, d[u]);
            }
        }
        float corr = expf(m - mn);
        l *= corr;
#pragma unroll
        for (int e = 0; e < 8; e++) acc[e] *= corr;
#pragma unroll
        for (int u = 0; u < 8; u++) {
            if (u < cnt) {
                size_t p = keys ? keys[base + kk + u] : kk + u;
                float vf[8];
                unpack8(*(const uint4*)(vc + p * kcols + (size_t)kh * hd + lane * 8), vf);
                float w = expf(d[u] - mn);
#pragma unroll
                for (int e = 0; e < 8; e++) acc[e] = fmaf(w, vf[e], acc[e]);
                l += w;
            }
        }
        m = mn;
    }
    float* o = part + (((size_t)i * heads + h) * splits + s) * (hd + 2);
#pragma unroll
    for (int e = 0; e < 8; e++) o[lane * 8 + e] = acc[e];
    if (lane == 0) { o[hd] = m; o[hd + 1] = l; }
}
#endif

// Split attention, part 1. grid (kv_heads, splits, n); one warp per query head sharing the
// kv head (blockDim = 32 * heads/kv_heads). Query i's keys: keys[off[i]..off[i+1]) or, if
// keys is null, positions 0..pos[i]. Split s takes keys [s*chunk, (s+1)*chunk) of that list;
// how many splits a query uses depends only on its own key count (batch invariant).
// part[((i*heads + h)*splits + s) * (hd+2)]: acc[hd], m, l (online softmax, float32).
__global__ void attn_split(float* part, const bf16* q, const bf16* kc, const bf16* vc, const uint32_t* keys, const uint32_t* off, const uint32_t* pos,
                           int heads, int kv_heads, int hd, float scale, int chunk, int splits) {
    int kh = blockIdx.x, s = blockIdx.y, i = blockIdx.z;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int h = kh * (heads / kv_heads) + warp;
    int per = hd / 32;
    size_t qcols = (size_t)heads * hd, kcols = (size_t)kv_heads * hd;
    uint32_t base = keys ? off[i] : 0;
    uint32_t L = keys ? off[i + 1] - off[i] : pos[i] + 1;
    uint32_t a = (uint32_t)s * chunk, b = min(L, a + (uint32_t)chunk);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if (per == 8) {
        attn_split_hd256(part, q, kc, vc, keys, base, a, b, i, h, kh, heads, hd, qcols, kcols, scale, splits, s, lane);
        return;
    }
#endif
    float qv[MAX_PER], acc[MAX_PER];
    for (int e = 0; e < per; e++) { qv[e] = b2f(q[i * qcols + (size_t)h * hd + lane * per + e]); acc[e] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    if (per == 8) {
        // head size 256: one 16-byte load per lane per row, 8 keys per step
        // (their loads in flight together), one softmax rescale per step
        for (uint32_t kk = a; kk < b; kk += 8) {
            int cnt = min(8u, b - kk);
            float d[8];
#pragma unroll
            for (int u = 0; u < 8; u++) {
                d[u] = -INFINITY;
                if (u < cnt) {
                    size_t p = keys ? keys[base + kk + u] : kk + u;
                    float kf[8];
                    unpack8(*(const uint4*)(kc + p * kcols + (size_t)kh * hd + lane * 8), kf);
                    float x = 0.0f;
#pragma unroll
                    for (int e = 0; e < 8; e++) x = fmaf(qv[e], kf[e], x);
                    d[u] = x;
                }
            }
            float mn = m;
#pragma unroll
            for (int u = 0; u < 8; u++) {
                if (u < cnt) {
                    d[u] = warp_sum(d[u]) * scale;
                    mn = fmaxf(mn, d[u]);
                }
            }
            float corr = expf(m - mn);
            l *= corr;
#pragma unroll
            for (int e = 0; e < 8; e++) acc[e] *= corr;
#pragma unroll
            for (int u = 0; u < 8; u++) {
                if (u < cnt) {
                    size_t p = keys ? keys[base + kk + u] : kk + u;
                    float vf[8];
                    unpack8(*(const uint4*)(vc + p * kcols + (size_t)kh * hd + lane * 8), vf);
                    float w = expf(d[u] - mn);
#pragma unroll
                    for (int e = 0; e < 8; e++) acc[e] = fmaf(w, vf[e], acc[e]);
                    l += w;
                }
            }
            m = mn;
        }
    } else
    for (uint32_t kk = a; kk < b; kk++) {
        size_t p = keys ? keys[base + kk] : kk;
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
    float* o = part + (((size_t)i * heads + h) * splits + s) * (hd + 2);
    for (int e = 0; e < per; e++) o[lane * per + e] = acc[e];
    if (lane == 0) { o[hd] = m; o[hd + 1] = l; }
}

// Split attention, part 2: merge the splits in order, then the output gate:
//   y = rb( rb(o) * rb(sigmoid(gate)) ). One warp per (query, head).
__global__ void attn_merge(bf16* out, const float* part, const bf16* gate, const uint32_t* keys, const uint32_t* off, const uint32_t* pos,
                           int n, int heads, int hd, int chunk, int splits) {
    size_t wid = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= (size_t)n * heads) return;
    int i = wid / heads, h = wid % heads;
    uint32_t L = keys ? off[i + 1] - off[i] : pos[i] + 1;
    int used = (L + chunk - 1) / chunk;
    int per = hd / 32;
    const float* pp = part + ((size_t)i * heads + h) * splits * (hd + 2);
    float M = -INFINITY;
    for (int s = 0; s < used; s++) M = fmaxf(M, pp[(size_t)s * (hd + 2) + hd]);
    float Lsum = 0.0f;
    float o[MAX_PER];
    for (int e = 0; e < per; e++) o[e] = 0.0f;
    for (int s = 0; s < used; s++) {
        const float* q = pp + (size_t)s * (hd + 2);
        if (q[hd + 1] == 0.0f) continue;
        float f = expf(q[hd] - M);
        Lsum += q[hd + 1] * f;
        for (int e = 0; e < per; e++) o[e] += q[lane * per + e] * f;
    }
    for (int e = 0; e < per; e++) {
        size_t idx = (size_t)i * heads * hd + (size_t)h * hd + lane * per + e;
        float att = rb(o[e] / Lsum);
        float g = gate ? rb(sigmoid_f(b2f(gate[idx]))) : 1.0f;
        out[idx] = f2b(att * g);
    }
}


// ---------------------------------------------------------------- MoE for prompts: grouped GEMM
//
// Routes are sorted by expert on the GPU (moe_sort), each expert's routes cut into tiles of
// GG_BM rows, and two tensor-core kernels run every tile: gate+up+SwiGLU, then down. Experts
// nobody picked get no tiles. FP8 weights become their exact bf16 values (rb(fp8 * scale), as
// the reference dequantizes) in shared memory; products are summed in float32 (wmma).

#define GG_BM 32
#define GG_BN 64
#define GG_BK 32
#define GG_LD (GG_BK + 8)

// One block (1024 threads). route r = token * k + slot has expert[r].
// Out: sorted[pos] = r (routes grouped by expert), tiles: tile_expert, tile_row0, tile_rows,
// ntiles[0] = tile count (grids are launched for the upper bound R/BM + E).
__global__ void moe_sort(int* sorted, int* tile_expert, int* tile_row0, int* tile_rows, int* ntiles, const int* expert, int R, int E) {
    __shared__ int counts[1024];
    __shared__ int offs[1025];
    for (int e = threadIdx.x; e < E; e += blockDim.x) counts[e] = 0;
    __syncthreads();
    for (int r = threadIdx.x; r < R; r += blockDim.x) atomicAdd(&counts[expert[r]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0, nt = 0;
        for (int e = 0; e < E; e++) {
            offs[e] = acc;
            for (int s = 0; s < counts[e]; s += GG_BM) {
                tile_expert[nt] = e;
                tile_row0[nt] = acc + s;
                tile_rows[nt] = min(GG_BM, counts[e] - s);
                nt++;
            }
            acc += counts[e];
        }
        offs[E] = acc;
        ntiles[0] = nt;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) counts[e] = 0;
    __syncthreads();
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        int e = expert[r];
        sorted[offs[e] + atomicAdd(&counts[e], 1)] = r;
    }
}

// 16 FP8 bytes -> 16 bf16 (rb(fp8 * scale)) into shared memory.
__device__ __forceinline__ void fp8x16_to_smem(bf16* dst, uint4 v, float sc) {
    const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; q++) {
#ifdef SS_NATIVE_FP8
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float2 w = e4m3x2_f2(ws[q] >> (16 * j));
            *reinterpret_cast<__nv_bfloat162*>(dst + 4 * q + 2 * j) = __floats2bfloat162_rn(w.x * sc, w.y * sc);
        }
#else
#pragma unroll
        for (int e = 0; e < 4; e++) dst[4 * q + e] = f2b(fp8_e4m3((ws[q] >> (8 * e)) & 0xFF) * sc);
#endif
    }
}

// gate+up+SwiGLU for every tile. grid (inter / GG_BN, max tiles), 128 threads.
// a[pos, c] = rb( rb(silu(rb(gate_e . x_tok))) * rb(up_e . x_tok) ), pos = sorted position.
__global__ void __launch_bounds__(128) moe_gg_gateup(bf16* a, const bf16* x, int ldx, const int* sorted, int k,
                                                    const int* tile_expert, const int* tile_row0, const int* tile_rows, const int* ntiles,
                                                    const uint64_t* gw, const uint64_t* gs, const uint64_t* uw, const uint64_t* us,
                                                    int inter, int K, int b0, int b1) {
    using namespace nvcuda;
    int t = blockIdx.y;
    if (t >= ntiles[0]) return;
    int e = tile_expert[t], row0 = tile_row0[t], rows = tile_rows[t];
    int n0 = blockIdx.x * GG_BN;
    __shared__ __align__(32) bf16 As[GG_BM * GG_LD];
    __shared__ __align__(32) bf16 Bg[GG_BN * GG_LD];
    __shared__ __align__(32) bf16 Bu[GG_BN * GG_LD];
    __shared__ __align__(32) float Cs[2][GG_BM * GG_BN];
    __shared__ int tok[GG_BM];
    int tid = threadIdx.x, warp = tid >> 5;
    if (tid < GG_BM) tok[tid] = tid < rows ? sorted[row0 + tid] / k : -1;
    __syncthreads();
    const uint8_t* G = (const uint8_t*)gw[e];
    const uint8_t* U = (const uint8_t*)uw[e];
    const float* GS = (const float*)gs[e];
    const float* US = (const float*)us[e];
    int sk = (K + b1 - 1) / b1;
    int wr = (warp >> 1) * 16, wc = (warp & 1) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> cg[2], cu[2];
    for (int j = 0; j < 2; j++) { wmma::fill_fragment(cg[j], 0.0f); wmma::fill_fragment(cu[j], 0.0f); }
    // loaders: A 32x32 bf16 = 128 x uint4 (8 bf16); B 64x32 fp8 = 128 x 16 bytes
    int ar = tid >> 2, ac = (tid & 3) * 8;
    int br = tid >> 1, bc = (tid & 1) * 16;
    for (int k0 = 0; k0 < K; k0 += GG_BK) {
        int tk = tok[ar];
        uint4 av = tk >= 0 ? *(const uint4*)(x + (size_t)tk * ldx + k0 + ac) : make_uint4(0, 0, 0, 0);
        *(uint4*)(As + ar * GG_LD + ac) = av;
        int row = n0 + br;
        size_t off = (size_t)row * K + k0 + bc;
        fp8x16_to_smem(Bg + br * GG_LD + bc, __ldg((const uint4*)(G + off)), GS[(row / b0) * sk + (k0 + bc) / b1]);
        fp8x16_to_smem(Bu + br * GG_LD + bc, __ldg((const uint4*)(U + off)), US[(row / b0) * sk + (k0 + bc) / b1]);
        __syncthreads();
        for (int kk = 0; kk < GG_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, As + wr * GG_LD + kk, GG_LD);
            for (int j = 0; j < 2; j++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, Bg + (wc + 16 * j) * GG_LD + kk, GG_LD);
                wmma::mma_sync(cg[j], fa, fb, cg[j]);
                wmma::load_matrix_sync(fb, Bu + (wc + 16 * j) * GG_LD + kk, GG_LD);
                wmma::mma_sync(cu[j], fa, fb, cu[j]);
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 2; j++) {
        wmma::store_matrix_sync(Cs[0] + wr * GG_BN + wc + 16 * j, cg[j], GG_BN, wmma::mem_row_major);
        wmma::store_matrix_sync(Cs[1] + wr * GG_BN + wc + 16 * j, cu[j], GG_BN, wmma::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < GG_BM * GG_BN; i += blockDim.x) {
        int r = i / GG_BN, c = i % GG_BN;
        if (r < rows) a[(size_t)(row0 + r) * inter + n0 + c] = f2b(rb(silu_f(rb(Cs[0][i]))) * rb(Cs[1][i]));
    }
}

// down for every tile: y[route, c] = rb(down_e . a[pos]) (rows of y by route index).
// grid (D / GG_BN, max tiles), 128 threads.
__global__ void __launch_bounds__(128) moe_gg_down(bf16* y, const bf16* a, const int* sorted,
                                                  const int* tile_expert, const int* tile_row0, const int* tile_rows, const int* ntiles,
                                                  const uint64_t* dw, const uint64_t* ds, int D, int inter, int b0, int b1) {
    using namespace nvcuda;
    int t = blockIdx.y;
    if (t >= ntiles[0]) return;
    int e = tile_expert[t], row0 = tile_row0[t], rows = tile_rows[t];
    int n0 = blockIdx.x * GG_BN;
    __shared__ __align__(32) bf16 As[GG_BM * GG_LD];
    __shared__ __align__(32) bf16 Bs[GG_BN * GG_LD];
    __shared__ __align__(32) float Cs[GG_BM * GG_BN];
    int tid = threadIdx.x, warp = tid >> 5;
    const uint8_t* W = (const uint8_t*)dw[e];
    const float* WS = (const float*)ds[e];
    int sk = (inter + b1 - 1) / b1;
    int wr = (warp >> 1) * 16, wc = (warp & 1) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> cacc[2];
    for (int j = 0; j < 2; j++) wmma::fill_fragment(cacc[j], 0.0f);
    int ar = tid >> 2, ac = (tid & 3) * 8;
    int br = tid >> 1, bc = (tid & 1) * 16;
    for (int k0 = 0; k0 < inter; k0 += GG_BK) {
        uint4 av = ar < rows ? *(const uint4*)(a + (size_t)(row0 + ar) * inter + k0 + ac) : make_uint4(0, 0, 0, 0);
        *(uint4*)(As + ar * GG_LD + ac) = av;
        int row = n0 + br;
        fp8x16_to_smem(Bs + br * GG_LD + bc, __ldg((const uint4*)(W + (size_t)row * inter + k0 + bc)), WS[(row / b0) * sk + (k0 + bc) / b1]);
        __syncthreads();
        for (int kk = 0; kk < GG_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, As + wr * GG_LD + kk, GG_LD);
            for (int j = 0; j < 2; j++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, Bs + (wc + 16 * j) * GG_LD + kk, GG_LD);
                wmma::mma_sync(cacc[j], fa, fb, cacc[j]);
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 2; j++) wmma::store_matrix_sync(Cs + wr * GG_BN + wc + 16 * j, cacc[j], GG_BN, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < GG_BM * GG_BN; i += blockDim.x) {
        int r = i / GG_BN, c = i % GG_BN;
        if (r < rows) y[(size_t)sorted[row0 + r] * D + n0 + c] = f2b(Cs[i]);
    }
}

// ---------------------------------------------------------------- NVFP4 experts
//
// Weight-only NVFP4 (ModelOpt): w[o, i] = rb(e2m1(nibble) * (fp8(scale[o, i/16]) * global)),
// low nibble first. Same structure and sum order as the FP8 kernels above.

// (e2m1f is defined near the top of this file: the small-n GEMV uses it too.)

// 16 FP4 values (8 bytes) times 16 bf16 activations; sc = fp8(scale) * global.
__device__ __forceinline__ float fp4_dot16(uint2 wv, float sc, const bf16* x, float acc) {
    const uint32_t ws[2] = {wv.x, wv.y};
    uint4 xa = *(const uint4*)x, xb = *(const uint4*)(x + 8);
    float xf[16];
    unpack8(xa, xf);
    unpack8(xb, xf + 8);
#pragma unroll
    for (int q = 0; q < 2; q++) {
#ifdef SS_NATIVE_FP4
        // one hardware conversion per two weights; same products, same order
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 w = e2m1x2_f2((ws[q] >> (8 * j)) & 0xFFu);
            acc = fmaf(xf[8 * q + 2 * j], rb(w.x * sc), acc);
            acc = fmaf(xf[8 * q + 2 * j + 1], rb(w.y * sc), acc);
        }
#else
#pragma unroll
        for (int e = 0; e < 8; e++) acc = fmaf(xf[8 * q + e], rb(e2m1f(ws[q] >> (4 * e)) * sc), acc);
#endif
    }
    return acc;
}

// gate and up for each route, then SwiGLU:
//   a[r, row] = rb( rb(silu(rb(gate_e . x))) * rb(up_e . x) ),  e = expert[r], token r / k.
// grid (inter / 8, routes); one warp per row. NVFP4 weights; K multiple of 1024.
__global__ void __launch_bounds__(256) moe_gateup_fp4(bf16* a, const bf16* x, int ldx, const int* expert, int k,
                                                     const uint64_t* gw, const uint64_t* gs, const uint64_t* uw, const uint64_t* us,
                                                     const float* gglob, const float* uglob, int inter, int K) {
    int r = blockIdx.y;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= inter) return;
    int e = expert[r];
    const uint8_t* g = (const uint8_t*)gw[e] + (size_t)row * (K / 2);
    const uint8_t* u = (const uint8_t*)uw[e] + (size_t)row * (K / 2);
    const uint8_t* gsc = (const uint8_t*)gs[e] + (size_t)row * (K / 16);
    const uint8_t* usc = (const uint8_t*)us[e] + (size_t)row * (K / 16);
    float g2 = gglob[e], u2 = uglob[e];
    const bf16* xr = x + (size_t)(r / k) * ldx;
    float ag = 0.0f, au = 0.0f;
    // 32 values (16 bytes) per lane per step, two scale groups
    for (int c = lane * 32; c < K; c += 1024) {
        uint4 gv = __ldg((const uint4*)(g + c / 2));
        uint4 uv = __ldg((const uint4*)(u + c / 2));
        ag = fp4_dot16(make_uint2(gv.x, gv.y), fp8_e4m3(gsc[c / 16]) * g2, xr + c, ag);
        ag = fp4_dot16(make_uint2(gv.z, gv.w), fp8_e4m3(gsc[c / 16 + 1]) * g2, xr + c + 16, ag);
        au = fp4_dot16(make_uint2(uv.x, uv.y), fp8_e4m3(usc[c / 16]) * u2, xr + c, au);
        au = fp4_dot16(make_uint2(uv.z, uv.w), fp8_e4m3(usc[c / 16 + 1]) * u2, xr + c + 16, au);
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    if (lane == 0) a[(size_t)r * inter + row] = f2b(rb(silu_f(rb(ag))) * rb(au));
}

// down for each route, the weighted sum over the token's routes (slot order), the shared
// expert, and the final add:
//   routed = rb( sum_j rb( rb(down_e . a[t*k+j]) * w[t*k+j] ) )
//   sh     = rb( rb(sh_down . rb(rb(silu(gsh)) * ush)) * sg )
//   y[t,i] = rb( routed + sh )
// One warp per (t, i). inter multiple of 512.
__global__ void __launch_bounds__(256) moe_down_fp4(bf16* y, const bf16* a, const int* expert, const float* weight, int k,
                                                   const uint64_t* dw, const uint64_t* ds, const float* dglob, int D, int inter,
                                                   const bf16* sh_down, const bf16* gsh, const bf16* ush, int ldsh, const bf16* sg, int ldsg, int n,
                                                   const uint8_t* sh_scale, float sh_g) {
    size_t wid = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= (size_t)n * D) return;
    int t = wid / D, i = wid % D;
    float routed = 0.0f;
    for (int j = 0; j < k; j++) {
        int r = t * k + j;
        int e = expert[r];
        const uint8_t* w = (const uint8_t*)dw[e] + (size_t)i * (inter / 2);
        const uint8_t* sc = (const uint8_t*)ds[e] + (size_t)i * (inter / 16);
        float d2 = dglob[e];
        float acc = 0.0f;
        for (int c = lane * 16; c < inter; c += 512) acc = fp4_dot16(__ldg((const uint2*)(w + c / 2)), fp8_e4m3(sc[c / 16]) * d2, a + (size_t)r * inter + c, acc);
        acc = warp_sum(acc);
        routed += rb(rb(acc) * weight[r]);
    }
    // shared expert (bf16 weights, or NVFP4 when sh_scale is set), SwiGLU formed on the fly
    float acc = 0.0f;
    const bf16* wr = sh_down + (size_t)i * inter;
    const uint8_t* wr4 = (const uint8_t*)sh_down + (size_t)i * (inter / 2);
    for (int c = lane * 8; c < inter; c += 256) {
        float wf[8], gf[8], uf[8];
        if (sh_scale)
            nv4x8(__ldg((const unsigned int*)(wr4 + c / 2)), fp8_e4m3(__ldg(sh_scale + (size_t)i * (inter / 16) + c / 16)) * sh_g, wf);
        else
            unpack8(__ldg((const uint4*)(wr + c)), wf);
        unpack8(*(const uint4*)(gsh + (size_t)t * ldsh + c), gf);
        unpack8(*(const uint4*)(ush + (size_t)t * ldsh + c), uf);
#pragma unroll
        for (int e = 0; e < 8; e++) acc = fmaf(rb(rb(silu_f(gf[e])) * uf[e]), wf[e], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float sh = rb(rb(acc) * b2f(sg[(size_t)t * ldsg]));
        y[(size_t)t * D + i] = f2b(rb(routed) + sh);
    }
}

// 16 FP4 values (8 bytes) -> 16 bf16 (rb(e2m1 * sc)) into shared memory.
__device__ __forceinline__ void fp4x16_to_smem(bf16* dst, uint2 v, float sc) {
    const uint32_t ws[2] = {v.x, v.y};
#pragma unroll
    for (int q = 0; q < 2; q++) {
#ifdef SS_NATIVE_FP4
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 w = e2m1x2_f2((ws[q] >> (8 * j)) & 0xFFu);
            *reinterpret_cast<__nv_bfloat162*>(dst + 8 * q + 2 * j) = __floats2bfloat162_rn(w.x * sc, w.y * sc);
        }
#else
#pragma unroll
        for (int e = 0; e < 8; e++) dst[8 * q + e] = f2b(e2m1f(ws[q] >> (4 * e)) * sc);
#endif
    }
}

// gate+up+SwiGLU for every tile. grid (inter / GG_BN, max tiles), 128 threads.
// a[pos, c] = rb( rb(silu(rb(gate_e . x_tok))) * rb(up_e . x_tok) ), pos = sorted position.
__global__ void __launch_bounds__(128) moe_gg_gateup_fp4(bf16* a, const bf16* x, int ldx, const int* sorted, int k,
                                                    const int* tile_expert, const int* tile_row0, const int* tile_rows, const int* ntiles,
                                                    const uint64_t* gw, const uint64_t* gs, const uint64_t* uw, const uint64_t* us,
                                                    const float* gglob, const float* uglob, int inter, int K) {
    using namespace nvcuda;
    int t = blockIdx.y;
    if (t >= ntiles[0]) return;
    int e = tile_expert[t], row0 = tile_row0[t], rows = tile_rows[t];
    int n0 = blockIdx.x * GG_BN;
    __shared__ __align__(32) bf16 As[GG_BM * GG_LD];
    __shared__ __align__(32) bf16 Bg[GG_BN * GG_LD];
    __shared__ __align__(32) bf16 Bu[GG_BN * GG_LD];
    __shared__ __align__(32) float Cs[2][GG_BM * GG_BN];
    __shared__ int tok[GG_BM];
    int tid = threadIdx.x, warp = tid >> 5;
    if (tid < GG_BM) tok[tid] = tid < rows ? sorted[row0 + tid] / k : -1;
    __syncthreads();
    const uint8_t* G = (const uint8_t*)gw[e];
    const uint8_t* U = (const uint8_t*)uw[e];
    const uint8_t* GS = (const uint8_t*)gs[e];
    const uint8_t* US = (const uint8_t*)us[e];
    float g2 = gglob[e], u2 = uglob[e];
    int wr = (warp >> 1) * 16, wc = (warp & 1) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> cg[2], cu[2];
    for (int j = 0; j < 2; j++) { wmma::fill_fragment(cg[j], 0.0f); wmma::fill_fragment(cu[j], 0.0f); }
    // loaders: A 32x32 bf16 = 128 x uint4 (8 bf16); B 64x32 fp4 = 128 x 8 bytes
    int ar = tid >> 2, ac = (tid & 3) * 8;
    int br = tid >> 1, bc = (tid & 1) * 16;
    for (int k0 = 0; k0 < K; k0 += GG_BK) {
        int tk = tok[ar];
        uint4 av = tk >= 0 ? *(const uint4*)(x + (size_t)tk * ldx + k0 + ac) : make_uint4(0, 0, 0, 0);
        *(uint4*)(As + ar * GG_LD + ac) = av;
        int row = n0 + br;
        size_t off = ((size_t)row * K + k0 + bc) / 2, so = ((size_t)row * K + k0 + bc) / 16;
        fp4x16_to_smem(Bg + br * GG_LD + bc, __ldg((const uint2*)(G + off)), fp8_e4m3(GS[so]) * g2);
        fp4x16_to_smem(Bu + br * GG_LD + bc, __ldg((const uint2*)(U + off)), fp8_e4m3(US[so]) * u2);
        __syncthreads();
        for (int kk = 0; kk < GG_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, As + wr * GG_LD + kk, GG_LD);
            for (int j = 0; j < 2; j++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, Bg + (wc + 16 * j) * GG_LD + kk, GG_LD);
                wmma::mma_sync(cg[j], fa, fb, cg[j]);
                wmma::load_matrix_sync(fb, Bu + (wc + 16 * j) * GG_LD + kk, GG_LD);
                wmma::mma_sync(cu[j], fa, fb, cu[j]);
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 2; j++) {
        wmma::store_matrix_sync(Cs[0] + wr * GG_BN + wc + 16 * j, cg[j], GG_BN, wmma::mem_row_major);
        wmma::store_matrix_sync(Cs[1] + wr * GG_BN + wc + 16 * j, cu[j], GG_BN, wmma::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < GG_BM * GG_BN; i += blockDim.x) {
        int r = i / GG_BN, c = i % GG_BN;
        if (r < rows) a[(size_t)(row0 + r) * inter + n0 + c] = f2b(rb(silu_f(rb(Cs[0][i]))) * rb(Cs[1][i]));
    }
}

// down for every tile: y[route, c] = rb(down_e . a[pos]) (rows of y by route index).
// grid (D / GG_BN, max tiles), 128 threads.
__global__ void __launch_bounds__(128) moe_gg_down_fp4(bf16* y, const bf16* a, const int* sorted,
                                                  const int* tile_expert, const int* tile_row0, const int* tile_rows, const int* ntiles,
                                                  const uint64_t* dw, const uint64_t* ds, const float* dglob, int D, int inter) {
    using namespace nvcuda;
    int t = blockIdx.y;
    if (t >= ntiles[0]) return;
    int e = tile_expert[t], row0 = tile_row0[t], rows = tile_rows[t];
    int n0 = blockIdx.x * GG_BN;
    __shared__ __align__(32) bf16 As[GG_BM * GG_LD];
    __shared__ __align__(32) bf16 Bs[GG_BN * GG_LD];
    __shared__ __align__(32) float Cs[GG_BM * GG_BN];
    int tid = threadIdx.x, warp = tid >> 5;
    const uint8_t* W = (const uint8_t*)dw[e];
    const uint8_t* WS = (const uint8_t*)ds[e];
    float d2 = dglob[e];
    int wr = (warp >> 1) * 16, wc = (warp & 1) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> cacc[2];
    for (int j = 0; j < 2; j++) wmma::fill_fragment(cacc[j], 0.0f);
    int ar = tid >> 2, ac = (tid & 3) * 8;
    int br = tid >> 1, bc = (tid & 1) * 16;
    for (int k0 = 0; k0 < inter; k0 += GG_BK) {
        uint4 av = ar < rows ? *(const uint4*)(a + (size_t)(row0 + ar) * inter + k0 + ac) : make_uint4(0, 0, 0, 0);
        *(uint4*)(As + ar * GG_LD + ac) = av;
        int row = n0 + br;
        size_t col = (size_t)row * inter + k0 + bc;
        fp4x16_to_smem(Bs + br * GG_LD + bc, __ldg((const uint2*)(W + col / 2)), fp8_e4m3(WS[col / 16]) * d2);
        __syncthreads();
        for (int kk = 0; kk < GG_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, As + wr * GG_LD + kk, GG_LD);
            for (int j = 0; j < 2; j++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, Bs + (wc + 16 * j) * GG_LD + kk, GG_LD);
                wmma::mma_sync(cacc[j], fa, fb, cacc[j]);
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 2; j++) wmma::store_matrix_sync(Cs + wr * GG_BN + wc + 16 * j, cacc[j], GG_BN, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < GG_BM * GG_BN; i += blockDim.x) {
        int r = i / GG_BN, c = i % GG_BN;
        if (r < rows) y[(size_t)sorted[row0 + r] * D + n0 + c] = f2b(Cs[i]);
    }
}

// Dense NVFP4 linear for prompts (n > SMALL_N), read straight from the 4-bit data: weight
// tiles are expanded to bf16 in shared memory only (as moe_gg_down_fp4 does), never in
// global memory. y[t, o] = rb(x[t, :] . w[o, :]), float32 accumulation.
// grid (ceil(M / GG_BN), ceil(n / GG_BM)), 128 threads; K a multiple of GG_BK.
__global__ void __launch_bounds__(128) gemm_fp4(bf16* y, const bf16* x, const uint8_t* W, const uint8_t* WS, float g, int n, int M, int K) {
    using namespace nvcuda;
    int m0 = blockIdx.y * GG_BM, n0 = blockIdx.x * GG_BN;
    __shared__ __align__(32) bf16 As[GG_BM * GG_LD];
    __shared__ __align__(32) bf16 Bs[GG_BN * GG_LD];
    __shared__ __align__(32) float Cs[GG_BM * GG_BN];
    int tid = threadIdx.x, warp = tid >> 5;
    int wr = (warp >> 1) * 16, wc = (warp & 1) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> cacc[2];
    for (int j = 0; j < 2; j++) wmma::fill_fragment(cacc[j], 0.0f);
    int ar = tid >> 2, ac = (tid & 3) * 8;
    int br = tid >> 1, bc = (tid & 1) * 16;
    for (int k0 = 0; k0 < K; k0 += GG_BK) {
        uint4 av = m0 + ar < n ? *(const uint4*)(x + (size_t)(m0 + ar) * K + k0 + ac) : make_uint4(0, 0, 0, 0);
        *(uint4*)(As + ar * GG_LD + ac) = av;
        int row = n0 + br;
        if (row < M) {
            size_t col = (size_t)row * K + k0 + bc;
            fp4x16_to_smem(Bs + br * GG_LD + bc, __ldg((const uint2*)(W + col / 2)), fp8_e4m3(WS[col / 16]) * g);
        } else {
            *(uint4*)(Bs + br * GG_LD + bc) = make_uint4(0, 0, 0, 0);
            *(uint4*)(Bs + br * GG_LD + bc + 8) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        for (int kk = 0; kk < GG_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, As + wr * GG_LD + kk, GG_LD);
            for (int j = 0; j < 2; j++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, Bs + (wc + 16 * j) * GG_LD + kk, GG_LD);
                wmma::mma_sync(cacc[j], fa, fb, cacc[j]);
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 2; j++) wmma::store_matrix_sync(Cs + wr * GG_BN + wc + 16 * j, cacc[j], GG_BN, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < GG_BM * GG_BN; i += blockDim.x) {
        int r = i / GG_BN, c = i % GG_BN;
        if (m0 + r < n && n0 + c < M) y[(size_t)(m0 + r) * M + n0 + c] = f2b(Cs[i]);
    }
}

// y[n, M] = x[n, K] W^T for int8 W [M, K] (two's complement) with one float32 scale per g columns
// of a row (g a multiple of GG_BK = 32, K a multiple of g): LinearWeight::Quant's sums, the
// prompt-sized form of the gemv's. The bytes are exact in bf16 and each product x * q is exact,
// so the tensor cores sum those products (in float32, their own order and rounding) over each
// 32 columns; that partial sum times its scale is added in float32 (the scale applied once per
// partial sum; never a bf16-rounded weight).
__global__ void __launch_bounds__(128) gemm_i8(bf16* y, const bf16* x, const int8_t* W, const float* WS, int n, int M, int K, int g) {
    using namespace nvcuda;
    int m0 = blockIdx.y * GG_BM, n0 = blockIdx.x * GG_BN;
    __shared__ __align__(32) bf16 As[GG_BM * GG_LD];
    __shared__ __align__(32) bf16 Bs[GG_BN * GG_LD];
    __shared__ __align__(32) float Cs[GG_BM * GG_BN];
    int tid = threadIdx.x, warp = tid >> 5;
    int wr = (warp >> 1) * 16, wc = (warp & 1) * 32;
    const int OWN = GG_BM * GG_BN / 128;
    float acc[OWN];
#pragma unroll
    for (int e = 0; e < OWN; e++) acc[e] = 0.0f;
    int ar = tid >> 2, ac = (tid & 3) * 8;
    int br = tid >> 1, bc = (tid & 1) * 16;
    int ng = K / g;
    for (int k0 = 0; k0 < K; k0 += GG_BK) {
        uint4 av = m0 + ar < n ? *(const uint4*)(x + (size_t)(m0 + ar) * K + k0 + ac) : make_uint4(0, 0, 0, 0);
        *(uint4*)(As + ar * GG_LD + ac) = av;
        int row = n0 + br;
        if (row < M) {
            uint4 wv = __ldg((const uint4*)(W + (size_t)row * K + k0 + bc));
            const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int q = 0; q < 4; q++)
#pragma unroll
                for (int e = 0; e < 4; e++) Bs[br * GG_LD + bc + 4 * q + e] = __float2bfloat16((float)(int8_t)((ws[q] >> (8 * e)) & 0xFF));
        } else {
            *(uint4*)(Bs + br * GG_LD + bc) = make_uint4(0, 0, 0, 0);
            *(uint4*)(Bs + br * GG_LD + bc + 8) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> part[2];
        for (int j = 0; j < 2; j++) wmma::fill_fragment(part[j], 0.0f);
        for (int kk = 0; kk < GG_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, As + wr * GG_LD + kk, GG_LD);
            for (int j = 0; j < 2; j++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, Bs + (wc + 16 * j) * GG_LD + kk, GG_LD);
                wmma::mma_sync(part[j], fa, fb, part[j]);
            }
        }
        for (int j = 0; j < 2; j++) wmma::store_matrix_sync(Cs + wr * GG_BN + wc + 16 * j, part[j], GG_BN, wmma::mem_row_major);
        __syncthreads();
        // every element this thread owns is in column tid % GG_BN (128 is a multiple of GG_BN),
        // so one scale serves them all; the next k0 step writes Cs only after its first barrier
        int c = tid % GG_BN;
        float sc = n0 + c < M ? WS[(size_t)(n0 + c) * ng + k0 / g] : 0.0f;
#pragma unroll
        for (int e = 0; e < OWN; e++) acc[e] = fmaf(Cs[tid + e * 128], sc, acc[e]);
    }
#pragma unroll
    for (int e = 0; e < OWN; e++) {
        int i = tid + e * 128, r = i / GG_BN, c = i % GG_BN;
        if (m0 + r < n && n0 + c < M) y[(size_t)(m0 + r) * M + n0 + c] = f2b(acc[e]);
    }
}

// out[t, i] = rb( sum_j rb(y[t*k + j, i] * w[t*k + j]) ), slot order.
__global__ void moe_combine_k(bf16* out, const bf16* y, const float* w, int n, int D, int k) {
    size_t total = (size_t)n * D;
    for (size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        int t = idx / D, i = idx % D;
        float acc = 0.0f;
        for (int j = 0; j < k; j++) acc += rb(b2f(y[(size_t)(t * k + j) * D + i]) * w[t * k + j]);
        out[idx] = f2b(acc);
    }
}

// Two-stage argmax: part p of row r covers columns [p*per, (p+1)*per);
// ties keep the lowest index at both stages (as the host argmax does).
__global__ void argmax_part(float* pv, int* pi, const bf16* x, int cols, int per) {
    int r = blockIdx.y, p = blockIdx.x, parts = gridDim.x;
    int lo = p * per, hi = min(cols, lo + per);
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        float v = b2f(x[(size_t)r * cols + i]);
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = best;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            float ov = sv[threadIdx.x + o];
            int oi = si[threadIdx.x + o];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) { sv[threadIdx.x] = ov; si[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { pv[r * parts + p] = sv[0]; pi[r * parts + p] = si[0]; }
}

__global__ void argmax_final(int* out, const float* pv, const int* pi, int parts) {
    int r = blockIdx.x;
    if (threadIdx.x != 0) return;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int p = 0; p < parts; p++) {
        float v = pv[r * parts + p];
        int i = pi[r * parts + p];
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    out[r] = bi == 0x7fffffff ? 0 : bi;
}

}  // extern "C"
