// SquatchServe Metal kernels.
//
// Each kernel implements one Backend op with the rounding points written in
// squatchserve-core/src/backend.rs. bf16 values are stored as `ushort` and
// converted by hand (round to nearest, ties to even, exactly like
// numerics::f32_to_bf16_bits), so nothing depends on the compiler's bfloat
// rounding. Compiled at start with fast math OFF.
//
// Conventions: buffers at indices 0.., integer parameters in `I`
// (buffer 20), float parameters in `F` (buffer 21).

#include <metal_stdlib>
using namespace metal;

// a*b + c must stay two roundings where the contract says so (e.g. the MLX
// dequantization rb(scale·q + bias)): no fused multiply-add contraction.
#pragma METAL fp contract(off)

#define IP constant int* I [[buffer(20)]]
#define FP constant float* F [[buffer(21)]]

inline float b2f(ushort x) { return as_type<float>(uint(x) << 16); }
inline ushort f2b(float x) {
    uint b = as_type<uint>(x);
    if (isnan(x)) return ushort((b >> 16) | 0x40);
    uint lsb = (b >> 16) & 1u;
    return ushort((b + 0x7FFFu + lsb) >> 16);
}
inline float rb(float x) { return b2f(f2b(x)); }
// Hardware float -> bfloat (round to nearest even; checked over all 2^32
// floats: identical to rb except subnormal inputs, which it flushes to zero).
// Only for values that cannot be subnormal: dequantized MLX weights. The
// loader refuses any nonzero scale or bias below 2^-119, so both are
// multiples of 2^-126 (bf16 has 8 significant bits) and scale·q + bias is 0
// or at least 2^-126 in magnitude: never subnormal, and rb_normal = rb.
inline float rb_normal(float x) { return float(bfloat(x)); }
inline float silu_f(float x) { return x / (1.0f + precise::exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + precise::exp(-x)); }

// FP8 E4M3 (fn) -> float, exact.
inline float fp8_e4m3(uchar b) {
    uint sign = b >> 7, ex = (b >> 3) & 0xF, man = b & 0x7;
    float mag;
    if (ex == 0xF && man == 0x7) mag = as_type<float>(0x7fc00000u);
    else if (ex == 0) mag = float(man) * (1.0f / 512.0f);
    else mag = as_type<float>(((ex + 120u) << 23) | (man << 20));
    return sign ? -mag : mag;
}

// Sum over a threadgroup of `nsg` simdgroups. `sh` holds >= 32 floats.
inline float tg_sum(float v, threadgroup float* sh, uint lane, uint sg, uint nsg) {
    v = simd_sum(v);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint i = 0; i < nsg; i++) s += sh[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// ---------------------------------------------------------------- weight loaders

// bf16 [m, k]
struct WBf16 {
    device const ushort* w;
    int k;
    inline float at(int o, int c) const { return b2f(w[(ulong)o * k + c]); }
    inline void load8(int o, int c, thread float* v) const {
        device const ushort* p = w + (ulong)o * k + c;
        for (int i = 0; i < 8; i++) v[i] = b2f(p[i]);
    }
};

// FP8 E4M3 [m, k] with float32 block scales [ceil(m/b0), ceil(k/b1)].
// Effective weight rb(fp8 * scale): the reference's dequantized bf16.
struct WFp8 {
    device const uchar* w;
    device const float* s;
    int k, b0, b1, sc;
    inline float at(int o, int c) const { return rb(fp8_e4m3(w[(ulong)o * k + c]) * s[(o / b0) * sc + c / b1]); }
    // 8 values from c (c % 8 == 0, b1 % 8 == 0: one scale)
    inline void load8(int o, int c, thread float* v) const {
        // 32-bit index math (a weight matrix is < 4 GB) and shifts for the
        // usual power-of-two block sizes: integer division is slow on the GPU
        device const uchar* p = w + (uint(o) * uint(k) + uint(c));
        uint bo = ((b0 & (b0 - 1)) == 0) ? (uint(o) >> ctz(uint(b0))) : uint(o / b0);
        uint bc = ((b1 & (b1 - 1)) == 0) ? (uint(c) >> ctz(uint(b1))) : uint(c / b1);
        float sv = s[bo * uint(sc) + bc];
        for (int i = 0; i < 8; i++) v[i] = rb(fp8_e4m3(p[i]) * sv);
    }
};

// MLX affine quantization: `bits` per value packed little-endian into uint32
// words, groups of `gs` values along k with bf16 scale and bias:
// w = scale * q + bias, computed in float32 and rounded to bf16 (what MLX's
// dequantize gives for bf16 scales).
struct WAffine {
    device const uint* w;
    device const ushort* s;
    device const ushort* bz;
    int k, bits, gs;
    inline float at(int o, int c) const {
        ulong bitpos = ((ulong)o * k + c) * bits;
        ulong word = bitpos >> 5;
        uint sh = uint(bitpos & 31);
        ulong two = (ulong)w[word] | ((sh + bits > 32) ? ((ulong)w[word + 1] << 32) : 0ul);
        uint q = uint((two >> sh) & ((1ul << bits) - 1));
        int g = (o * (k / gs)) + c / gs;
        return rb(b2f(s[g]) * float(q) + b2f(bz[g]));
    }
    // 8 values from c (c % 8 == 0, gs % 8 == 0: one group). 8 values are
    // `bits` bytes: read them from at most two 32-bit words.
    inline void load8(int o, int c, thread float* v) const {
        // each row is k·bits/32 whole words (the host checks k·bits % 32 == 0);
        // 32-bit index math and a shift for power-of-two group sizes
        uint ub = uint(bits), uc = uint(c);
        uint cb = uc * ub;
        uint word = uint(o) * ((uint(k) * ub) >> 5) + (cb >> 5);
        uint gpr, gi;
        if ((gs & (gs - 1)) == 0) {
            uint sh = ctz(uint(gs));
            gpr = uint(k) >> sh;
            gi = uc >> sh;
        } else {
            gpr = uint(k / gs);
            gi = uc / uint(gs);
        }
        uint g = uint(o) * gpr + gi;
        // scale·q is exact in float32 (8-bit scale mantissa, q < 256), so
        // fma(scale, q, bias) rounds once exactly as scale·q + bias does
        float sv = b2f(s[g]), bv = b2f(bz[g]);
        if (bits == 4) {
            // 8 values = one aligned word (c % 8 == 0, k % 8 == 0)
            uint a = w[word];
            for (int i = 0; i < 8; i++) v[i] = rb_normal(fma(sv, float((a >> (4 * i)) & 15u), bv));
            return;
        }
        if (bits == 8) {
            uint a = w[word], b = w[word + 1];
            for (int i = 0; i < 4; i++) v[i] = rb_normal(fma(sv, float((a >> (8 * i)) & 255u), bv));
            for (int i = 0; i < 4; i++) v[4 + i] = rb_normal(fma(sv, float((b >> (8 * i)) & 255u), bv));
            return;
        }
        // other widths: 8 values may straddle two words
        uint sh = cb & 31;
        uint lo = w[word];
        uint hi = (sh + 8 * bits > 32) ? w[word + 1] : 0u;
        uint mask = (1u << bits) - 1u;
        for (int i = 0; i < 8; i++) {
            uint b = sh + uint(i * bits);
            uint q = b >= 32 ? (hi >> (b - 32)) : (b == 0 ? lo : ((lo >> b) | (hi << (32 - b))));
            v[i] = rb_normal(fma(sv, float(q & mask), bv));
        }
    }
};

// ---------------------------------------------------------------- GEMM

// y[n, m] = rb(x[n, k] · W[m, k]ᵀ), float32 accumulation.
// Tile 64 (rows of x) x 64 (outputs), k step 32, 4 simdgroups each owning a
// 32x32 block of 8x8 simdgroup matrices. Rows of x may come through a map
// (MoE: the tokens of one expert), and so may the output rows.
#define TM 64
#define TN 64
#define TK 32

template <typename WL>
inline void gemm_tile_scalar(WL wl, device const ushort* x, int x_cols, device const uint* xmap, int use_xmap,
                      int row0, int nrows, int col0, int m, int k,
                      device ushort* y, int y_cols, device const uint* ymap, int use_ymap,
                      threadgroup float* sh, uint tid, uint sg, bool wl_vec8) {
    threadgroup float* Xs = sh;            // [TM][TK]
    threadgroup float* Ws = sh + TM * TK;  // [TN][TK]
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    int sr = sg / 2, sc = sg % 2;
    // each thread fills 8 consecutive k of 2 rows of each tile per step
    bool vec = (k % 8) == 0 && wl_vec8;
    for (int k0 = 0; k0 < k; k0 += TK) {
        if (vec) {
            for (int e = tid; e < TM * TK / 8; e += 128) {
                int r = e / (TK / 8), c = (e % (TK / 8)) * 8;
                float xv[8], wv[8];
                if (r < nrows && k0 + c < k) {
                    int xr = use_xmap ? int(xmap[row0 + r]) : row0 + r;
                    device const ushort* xp = x + (ulong)xr * x_cols + k0 + c;
                    for (int i = 0; i < 8; i++) xv[i] = b2f(xp[i]);
                } else {
                    for (int i = 0; i < 8; i++) xv[i] = 0.0f;
                }
                int o = col0 + r;
                if (o < m && k0 + c < k) wl.load8(o, k0 + c, wv);
                else for (int i = 0; i < 8; i++) wv[i] = 0.0f;
                for (int i = 0; i < 8; i++) { Xs[r * TK + c + i] = xv[i]; Ws[r * TK + c + i] = wv[i]; }
            }
        } else {
            for (int e = tid; e < TM * TK; e += 128) {
                int r = e / TK, c = e % TK;
                float xv = 0.0f, wv = 0.0f;
                if (r < nrows && k0 + c < k) {
                    int xr = use_xmap ? int(xmap[row0 + r]) : row0 + r;
                    xv = b2f(x[(ulong)xr * x_cols + k0 + c]);
                }
                int o = col0 + r;
                if (o < m && k0 + c < k) wv = wl.at(o, k0 + c);
                Xs[e] = xv;
                Ws[e] = wv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_float8x8 a[4], b[4];
            for (int i = 0; i < 4; i++) simdgroup_load(a[i], Xs + (sr * 32 + i * 8) * TK + kk, TK);
            for (int j = 0; j < 4; j++) simdgroup_load(b[j], Ws + (sc * 32 + j * 8) * TK + kk, TK, ulong2(0, 0), true);
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // results through threadgroup memory (reuses the tile space: TM*TN floats)
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], sh + (sr * 32 + i * 8) * TN + sc * 32 + j * 8, TN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tid; e < TM * TN; e += 128) {
        int r = e / TN, c = e % TN;
        if (r < nrows && col0 + c < m) {
            int yr = use_ymap ? int(ymap[row0 + r]) : row0 + r;
            y[(ulong)yr * y_cols + col0 + c] = f2b(sh[e]);
        }
    }
}

// Fast tile (k % 8 == 0 and 8-wide weight reads allowed): bf16 tiles in
// threadgroup memory, bf16 x bf16 -> float32 simdgroup products (exact
// products, float32 sums), double-buffered so the next tile's loads overlap
// this tile's products.
template <typename WL>
inline void gemm_tile(WL wl, device const ushort* x, int x_cols, device const uint* xmap, int use_xmap,
                      int row0, int nrows, int col0, int m, int k,
                      device ushort* y, int y_cols, device const uint* ymap, int use_ymap,
                      threadgroup float* sh, uint tid, uint sg, bool wl_vec8) {
    if (!wl_vec8 || (k % 8) != 0) {
        gemm_tile_scalar(wl, x, x_cols, xmap, use_xmap, row0, nrows, col0, m, k, y, y_cols, ymap, use_ymap, sh, tid, sg, false);
        return;
    }
    threadgroup bfloat* buf = (threadgroup bfloat*)sh;  // [2][Xs | Ws], each TM*TK
    const int T = TM * TK;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    int sr = sg / 2, sc = sg % 2;
    // this thread's two rows and 8 columns of each tile
    int lr0 = tid / 4, lc = (tid % 4) * 8;
    int xr[2];
    for (int h = 0; h < 2; h++) {
        int r = lr0 + h * 32;
        xr[h] = r < nrows ? (use_xmap ? int(xmap[row0 + r]) : row0 + r) : -1;
    }
    float xv[2][8], wv[2][8];
    auto fetch = [&](int k0) {
        for (int h = 0; h < 2; h++) {
            int c = k0 + lc;
            if (xr[h] >= 0 && c < k) {
                device const ushort* xp = x + (ulong)xr[h] * x_cols + c;
                for (int i = 0; i < 8; i++) xv[h][i] = b2f(xp[i]);
            } else {
                for (int i = 0; i < 8; i++) xv[h][i] = 0.0f;
            }
            int o = col0 + lr0 + h * 32;
            if (o < m && c < k) wl.load8(o, c, wv[h]);
            else for (int i = 0; i < 8; i++) wv[h][i] = 0.0f;
        }
    };
    auto stash = [&](int b) {
        threadgroup bfloat* Xs = buf + b * 2 * T;
        threadgroup bfloat* Ws = Xs + T;
        for (int h = 0; h < 2; h++) {
            int r = lr0 + h * 32;
            for (int i = 0; i < 8; i++) {
                Xs[r * TK + lc + i] = bfloat(xv[h][i]);
                Ws[r * TK + lc + i] = bfloat(wv[h][i]);
            }
        }
    };
    fetch(0);
    stash(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int b = 0;
    for (int k0 = 0; k0 < k; k0 += TK) {
        bool more = k0 + TK < k;
        if (more) fetch(k0 + TK);  // global loads in flight during the products
        threadgroup bfloat* Xs = buf + b * 2 * T;
        threadgroup bfloat* Ws = Xs + T;
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_bfloat8x8 a[4], bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(a[i], Xs + (sr * 32 + i * 8) * TK + kk, TK);
            for (int j = 0; j < 4; j++) simdgroup_load(bm[j], Ws + (sc * 32 + j * 8) * TK + kk, TK, ulong2(0, 0), true);
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
        }
        if (more) stash(b ^ 1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        b ^= 1;
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], sh + (sr * 32 + i * 8) * TN + sc * 32 + j * 8, TN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tid; e < TM * TN; e += 128) {
        int r = e / TN, c = e % TN;
        if (r < nrows && col0 + c < m) {
            int yr = use_ymap ? int(ymap[row0 + r]) : row0 + r;
            y[(ulong)yr * y_cols + col0 + c] = f2b(sh[e]);
        }
    }
}

// I: n, m, k
kernel void gemm_bf16(device ushort* y [[buffer(0)]], device const ushort* x [[buffer(1)]], device const ushort* w [[buffer(2)]], IP,
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[TM * TN];
    int n = I[0], m = I[1], k = I[2];
    WBf16 wl = {w, k};
    int row0 = tg.y * TM;
    gemm_tile(wl, x, k, (device const uint*)x, 0, row0, min(TM, n - row0), tg.x * TN, m, k, y, m, (device const uint*)x, 0, sh, tid, sg, I[15] != 0);
}

// I: n, m, k, b0, b1
kernel void gemm_fp8(device ushort* y [[buffer(0)]], device const ushort* x [[buffer(1)]], device const uchar* w [[buffer(2)]],
                     device const float* s [[buffer(3)]], IP,
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[TM * TN];
    int n = I[0], m = I[1], k = I[2];
    WFp8 wl = {w, s, k, I[3], I[4], (k + I[4] - 1) / I[4]};
    int row0 = tg.y * TM;
    gemm_tile(wl, x, k, (device const uint*)x, 0, row0, min(TM, n - row0), tg.x * TN, m, k, y, m, (device const uint*)x, 0, sh, tid, sg, I[15] != 0);
}

// I: n, m, k, bits, group
kernel void gemm_affine(device ushort* y [[buffer(0)]], device const ushort* x [[buffer(1)]], device const uint* w [[buffer(2)]],
                        device const ushort* s [[buffer(3)]], device const ushort* bz [[buffer(4)]], IP,
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[TM * TN];
    int n = I[0], m = I[1], k = I[2];
    WAffine wl = {w, s, bz, k, I[3], I[4]};
    int row0 = tg.y * TM;
    gemm_tile(wl, x, k, (device const uint*)x, 0, row0, min(TM, n - row0), tg.x * TN, m, k, y, m, (device const uint*)x, 0, sh, tid, sg, I[15] != 0);
}

// ---------------------------------------------------------------- GEMV (few rows)

// One simdgroup per output row, up to 8 input rows at once (decoding).
#define GV_MAXN 8
// Elementwise ops after a linear, each rounded as the unary kernel rounds:
// codes 0 silu, 1 sigmoid, 2 scale by sc[i].
inline float unary_chain(float v, int nops, constant int* ops, constant float* sc) {
    v = rb(v);
    for (int i = 0; i < nops; i++) {
        int op = ops[i];
        v = rb(op == 0 ? silu_f(v) : (op == 1 ? sigmoid_f(v) : v * sc[i]));
    }
    return v;
}

// Each lane takes 8 consecutive inputs per step (k % 8 == 0). `nops` ops of
// `unary_chain` are applied to each output.
template <typename WL>
inline void gemv_row(WL wl, device const ushort* x, int x_stride, int n, int k, device ushort* y, int y_stride, int row, uint lane,
                     int nops = 0, constant int* ops = nullptr, constant float* sc = nullptr) {
    float acc[GV_MAXN];
    for (int t = 0; t < GV_MAXN; t++) acc[t] = 0.0f;
    float wv[4][8];
    int c = lane * 8;
    // four steps at a time: their weight loads are all in flight together
    for (; c + 768 < k; c += 1024) {
        for (int j = 0; j < 4; j++) wl.load8(row, c + 256 * j, wv[j]);
        for (int t = 0; t < n; t++) {
            float a = 0.0f;
            for (int j = 0; j < 4; j++) {
                device const ushort* xr = x + (ulong)t * x_stride + c + 256 * j;
                for (int i = 0; i < 8; i++) a += b2f(xr[i]) * wv[j][i];
            }
            acc[t] += a;
        }
    }
    for (; c < k; c += 256) {
        wl.load8(row, c, wv[0]);
        for (int t = 0; t < n; t++) {
            device const ushort* xr = x + (ulong)t * x_stride + c;
            float a = 0.0f;
            for (int i = 0; i < 8; i++) a += b2f(xr[i]) * wv[0][i];
            acc[t] += a;
        }
    }
    for (int t = 0; t < n; t++) {
        float v = simd_sum(acc[t]);
        if (nops > 0) v = unary_chain(v, nops, ops, sc);
        if (lane == 0) y[(ulong)t * y_stride + row] = f2b(v);
    }
}

// I: n, m, k, (format), ..., I[10] = number of ops after the product (<= 4),
// I[11..15) their codes, F[0..4) their scales.
// Grid (ceil(m/8), ceil(n/8)): 8 output rows per threadgroup, 8 tokens per grid row.
#define GEMV_ARGS uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
#define GEMV_SETUP int n = I[0], m = I[1], k = I[2]; int row = tg.x * 8 + sg; if (row >= m) return; \
    int t0 = tg.y * GV_MAXN; int nn = min(GV_MAXN, n - t0); device const ushort* xs = x + (ulong)t0 * k; device ushort* ys = y + (ulong)t0 * m;
kernel void gemv_bf16(device ushort* y [[buffer(0)]], device const ushort* x [[buffer(1)]], device const ushort* w [[buffer(2)]], IP, FP, GEMV_ARGS) {
    GEMV_SETUP
    WBf16 wl = {w, k};
    gemv_row(wl, xs, k, nn, k, ys, m, row, lane, I[10], I + 11, F);
}

kernel void gemv_fp8(device ushort* y [[buffer(0)]], device const ushort* x [[buffer(1)]], device const uchar* w [[buffer(2)]],
                     device const float* s [[buffer(3)]], IP, FP, GEMV_ARGS) {
    GEMV_SETUP
    WFp8 wl = {w, s, k, I[3], I[4], (k + I[4] - 1) / I[4]};
    gemv_row(wl, xs, k, nn, k, ys, m, row, lane, I[10], I + 11, F);
}

kernel void gemv_affine(device ushort* y [[buffer(0)]], device const ushort* x [[buffer(1)]], device const uint* w [[buffer(2)]],
                        device const ushort* s [[buffer(3)]], device const ushort* bz [[buffer(4)]], IP, FP, GEMV_ARGS) {
    GEMV_SETUP
    WAffine wl = {w, s, bz, k, I[3], I[4]};
    gemv_row(wl, xs, k, nn, k, ys, m, row, lane, I[10], I + 11, F);
}

// Decoding with MLX affine 4- or 8-bit weights (NT = 1, 2, 4 or 8 input rows
// per threadgroup; grid.y covers the rest, up to GEMV_MAX_ROWS).
// Each simdgroup takes 4 output rows at once, so every input value it loads
// serves 4 rows, and the 4 rows' weight words are in flight together. SK
// simdgroups split the inputs (blocks of 256: simdgroup s takes blocks s,
// s+SK, ...) and their sums are added in simdgroup order, so a row's result
// never depends on how many input rows came with it (MTP needs that).
// Per weight the arithmetic is load8's: rb(scale·q + bias), product exact
// in float32, 8 products summed per step.
// I: n, m, k, bits, gs, SK, G, ..., I[10..15) ops, F their scales.
// A threadgroup is G row groups (4 rows each) × SK input splits
// (SK·G ≤ 16). Grid (ceil(m/(4G)), ceil(n/NT)), 32·SK·G threads.
#define AF_R 4
template <int BITS>
inline void aff_load8(device const uint* w, device const ushort* s, device const ushort* bz, uint wpr, uint gpr, uint gsh, int row, int c, thread float* v) {
    uint g = uint(row) * gpr + (uint(c) >> gsh);
    float sv = b2f(s[g]), bv = b2f(bz[g]);
    if (BITS == 4) {
        uint a = w[uint(row) * wpr + (uint(c) >> 3)];
        for (int i = 0; i < 8; i++) v[i] = rb_normal(fma(sv, float((a >> (4 * i)) & 15u), bv));
    } else {
        uint o = uint(row) * wpr + (uint(c) >> 2);
        uint a = w[o], b = w[o + 1];
        for (int i = 0; i < 4; i++) v[i] = rb_normal(fma(sv, float((a >> (8 * i)) & 255u), bv));
        for (int i = 0; i < 4; i++) v[4 + i] = rb_normal(fma(sv, float((b >> (8 * i)) & 255u), bv));
    }
}

// aff_load8 in two halves: the raw words, scale and bias (aff_raw), then
// the same dequantization (aff_deq), so loads can be issued ahead.
struct AffRaw { uint a, b; ushort s, z; };
template <int BITS>
inline AffRaw aff_raw(device const uint* w, device const ushort* s, device const ushort* bz, uint wpr, uint gpr, uint gsh, int row, int c) {
    uint g = uint(row) * gpr + (uint(c) >> gsh);
    AffRaw r;
    r.s = s[g];
    r.z = bz[g];
    if (BITS == 4) {
        r.a = w[uint(row) * wpr + (uint(c) >> 3)];
        r.b = 0u;
    } else {
        uint o = uint(row) * wpr + (uint(c) >> 2);
        r.a = w[o];
        r.b = w[o + 1];
    }
    return r;
}
template <int BITS>
inline void aff_deq(AffRaw r, thread float* v) {
    float sv = b2f(r.s), bv = b2f(r.z);
    if (BITS == 4) {
        for (int i = 0; i < 8; i++) v[i] = rb_normal(fma(sv, float((r.a >> (4 * i)) & 15u), bv));
    } else {
        for (int i = 0; i < 4; i++) v[i] = rb_normal(fma(sv, float((r.a >> (8 * i)) & 255u), bv));
        for (int i = 0; i < 4; i++) v[4 + i] = rb_normal(fma(sv, float((r.b >> (8 * i)) & 255u), bv));
    }
}

template <int BITS, int NT>
kernel void gemv_aff(device ushort* y [[buffer(0)]], device const ushort* x [[buffer(1)]], device const uint* w [[buffer(2)]],
                     device const ushort* s [[buffer(3)]], device const ushort* bz [[buffer(4)]], IP, FP,
                     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[16 * AF_R * NT];
    const int n = I[0], m = I[1], k = I[2], SK = I[5], G = I[6];
    const int rg = int(sg) / SK, ks = int(sg) % SK;
    const uint wpr = uint(k) * BITS / 32, gsh = ctz(uint(I[4])), gpr = uint(k) >> gsh;
    const int row0 = (int(tg.x) * G + rg) * AF_R, t0 = int(tg.y) * NT, nn = min(NT, n - t0);
    device const ushort* xs = x + (ulong)t0 * k;
    int rows[AF_R];
    for (int r = 0; r < AF_R; r++) rows[r] = min(row0 + r, m - 1);
    float acc[AF_R][NT];
    for (int r = 0; r < AF_R; r++)
        for (int t = 0; t < NT; t++) acc[r][t] = 0.0f;
    const int nb = k / 256;
    // Blocks b = ks, ks+SK, ... in that order, two per pass, in both
    // branches, and each lane's sums run in the same order: a row gets the
    // same bits from every variant. Several rows (drafting checks): the raw
    // weight words, scales and biases of the next pass are fetched before
    // this pass's products, so memory stays busy while the ALUs work on all
    // rows (plain decoding is faster without the prefetch).
    if (NT == 1) {
    // one row (plain decoding): both blocks' weight words in flight together
    for (int b = ks; b < nb; b += 2 * SK) {
        const bool two = b + SK < nb;
        float wv[2][AF_R][8];
        for (int r = 0; r < AF_R; r++) aff_load8<BITS>(w, s, bz, wpr, gpr, gsh, rows[r], b * 256 + int(lane) * 8, wv[0][r]);
        if (two)
            for (int r = 0; r < AF_R; r++) aff_load8<BITS>(w, s, bz, wpr, gpr, gsh, rows[r], (b + SK) * 256 + int(lane) * 8, wv[1][r]);
        for (int j = 0; j < 2; j++) {
            if (j == 1 && !two) break;
            const int c = (b + j * SK) * 256 + int(lane) * 8;
            float xv[8];
            device const ushort* xr = xs + c;
            for (int i = 0; i < 8; i++) xv[i] = b2f(xr[i]);
            for (int r = 0; r < AF_R; r++) {
                float a = 0.0f;
                // x and w are bf16 values, so x·w is exact in float32 and
                // fma gives a + x·w's bits, unless |x·w| < 2^-126 (then the
                // two can differ in the last bit). Every NT variant uses the
                // same fma in the same order, so rows stay bit-identical.
                for (int i = 0; i < 8; i++) a = fma(xv[i], wv[j][r][i], a);
                acc[r][0] += a;
            }
        }
    }
    } else {
    AffRaw raw[2][2][AF_R];
    auto fetch = [&](int slot, int b0) {
        for (int j = 0; j < 2; j++) {
            const int b = min(b0 + j * SK, nb - 1);
            for (int r = 0; r < AF_R; r++) raw[slot][j][r] = aff_raw<BITS>(w, s, bz, wpr, gpr, gsh, rows[r], b * 256 + int(lane) * 8);
        }
    };
    if (ks < nb) fetch(0, ks);
    int cur = 0;
    for (int b = ks; b < nb; b += 2 * SK) {
        const bool two = b + SK < nb;
        if (b + 2 * SK < nb) fetch(cur ^ 1, b + 2 * SK);
        for (int j = 0; j < 2; j++) {
            if (j == 1 && !two) break;
            float wv[AF_R][8];
            for (int r = 0; r < AF_R; r++) aff_deq<BITS>(raw[cur][j][r], wv[r]);
            const int c = (b + j * SK) * 256 + int(lane) * 8;
            for (int t = 0; t < NT; t++) {
                // constant trip count (fully unrolled, accumulators in
                // registers): rows past the end re-read the last row and
                // are never stored
                float xv[8];
                device const ushort* xr = xs + (ulong)min(t, nn - 1) * k + c;
                for (int i = 0; i < 8; i++) xv[i] = b2f(xr[i]);
                for (int r = 0; r < AF_R; r++) {
                    float a = 0.0f;
                    for (int i = 0; i < 8; i++) a = fma(xv[i], wv[r][i], a);
                    acc[r][t] += a;
                }
            }
        }
        cur ^= 1;
    }
    }
    for (int r = 0; r < AF_R; r++)
        for (int t = 0; t < NT; t++) {
            float v = simd_sum(acc[r][t]);
            if (lane == 0) red[(int(sg) * AF_R + r) * NT + t] = v;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks != 0 || int(lane) >= AF_R * NT) return;
    const int r = int(lane) / NT, t = int(lane) % NT;
    if (row0 + r >= m || t >= nn) return;
    float v = 0.0f;
    for (int q = 0; q < SK; q++) v += red[((rg * SK + q) * AF_R + r) * NT + t];
    if (I[10] > 0) v = unary_chain(v, I[10], I + 11, F);
    y[(ulong)(t0 + t) * m + row0 + r] = f2b(v);
}
template [[host_name("gemv_aff4_1")]] kernel void gemv_aff<4, 1>(device ushort*, device const ushort*, device const uint*, device const ushort*, device const ushort*, constant int*, constant float*, uint2, uint, uint);
template [[host_name("gemv_aff4_8")]] kernel void gemv_aff<4, 8>(device ushort*, device const ushort*, device const uint*, device const ushort*, device const ushort*, constant int*, constant float*, uint2, uint, uint);
template [[host_name("gemv_aff8_1")]] kernel void gemv_aff<8, 1>(device ushort*, device const ushort*, device const uint*, device const ushort*, device const ushort*, constant int*, constant float*, uint2, uint, uint);
template [[host_name("gemv_aff8_8")]] kernel void gemv_aff<8, 8>(device ushort*, device const ushort*, device const uint*, device const ushort*, device const ushort*, constant int*, constant float*, uint2, uint, uint);
template [[host_name("gemv_aff4_2")]] kernel void gemv_aff<4, 2>(device ushort*, device const ushort*, device const uint*, device const ushort*, device const ushort*, constant int*, constant float*, uint2, uint, uint);
template [[host_name("gemv_aff4_4")]] kernel void gemv_aff<4, 4>(device ushort*, device const ushort*, device const uint*, device const ushort*, device const ushort*, constant int*, constant float*, uint2, uint, uint);
template [[host_name("gemv_aff8_2")]] kernel void gemv_aff<8, 2>(device ushort*, device const ushort*, device const uint*, device const ushort*, device const ushort*, constant int*, constant float*, uint2, uint, uint);
template [[host_name("gemv_aff8_4")]] kernel void gemv_aff<8, 4>(device ushort*, device const ushort*, device const uint*, device const ushort*, device const ushort*, constant int*, constant float*, uint2, uint, uint);

// Several input rows (drafting checks), lean: the same per-row sums as
// gemv_aff (blocks ks, ks+SK, ... in that order, an 8-term fma chain per
// block per lane, then simd_sum and the SK partials in order), so each row
// gets exactly the bits gemv_aff<BITS, 1> gives it alone; but RR output rows
// per simdgroup (gemv_aff: 4), each lane's 8 inputs of a row in one 16-byte
// load, and only the current pair of blocks' weight words in flight. The
// fewer registers let more simdgroups run (on the M5 Max, 8 rows: dense
// matrix time per token 11.5 -> 8.5 ms). I as gemv_aff. A threadgroup is G
// row groups (RR rows each) × SK input splits; grid (ceil(m/(RR·G)),
// ceil(n/NT)). x rows must start 16-byte aligned (k % 256 == 0 and the
// buffer offset, host checked).
template <int BITS, int NT, int RR>
kernel void gemv_affv(device ushort* y [[buffer(0)]], device const ushort* x [[buffer(1)]], device const uint* w [[buffer(2)]],
                      device const ushort* s [[buffer(3)]], device const ushort* bz [[buffer(4)]], IP, FP,
                      uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[16 * RR * NT];
    const int n = I[0], m = I[1], k = I[2], SK = I[5], G = I[6];
    const int rg = int(sg) / SK, ks = int(sg) % SK;
    const uint wpr = uint(k) * BITS / 32, gsh = ctz(uint(I[4])), gpr = uint(k) >> gsh;
    const int row0 = (int(tg.x) * G + rg) * RR, t0 = int(tg.y) * NT, nn = min(NT, n - t0);
    device const ushort* xs = x + (ulong)t0 * k;
    int rows[RR];
    for (int r = 0; r < RR; r++) rows[r] = min(row0 + r, m - 1);
    float acc[RR][NT];
    for (int r = 0; r < RR; r++)
        for (int t = 0; t < NT; t++) acc[r][t] = 0.0f;
    const int nb = k / 256;
    for (int b = ks; b < nb; b += 2 * SK) {
        const bool two = b + SK < nb;
        AffRaw raw[2][RR];
        for (int r = 0; r < RR; r++) raw[0][r] = aff_raw<BITS>(w, s, bz, wpr, gpr, gsh, rows[r], b * 256 + int(lane) * 8);
        if (two)
            for (int r = 0; r < RR; r++) raw[1][r] = aff_raw<BITS>(w, s, bz, wpr, gpr, gsh, rows[r], (b + SK) * 256 + int(lane) * 8);
        for (int j = 0; j < 2; j++) {
            if (j == 1 && !two) break;
            float wv[RR][8];
            for (int r = 0; r < RR; r++) aff_deq<BITS>(raw[j][r], wv[r]);
            const int c = (b + j * SK) * 256 + int(lane) * 8;
            for (int t = 0; t < NT; t++) {
                // rows past the end re-read the last row and are never stored
                const uint4 q = *((device const uint4*)(xs + (ulong)min(t, nn - 1) * k + c));
                float xv[8];
                xv[0] = as_type<float>(q.x << 16);
                xv[1] = as_type<float>(q.x & 0xFFFF0000u);
                xv[2] = as_type<float>(q.y << 16);
                xv[3] = as_type<float>(q.y & 0xFFFF0000u);
                xv[4] = as_type<float>(q.z << 16);
                xv[5] = as_type<float>(q.z & 0xFFFF0000u);
                xv[6] = as_type<float>(q.w << 16);
                xv[7] = as_type<float>(q.w & 0xFFFF0000u);
                for (int r = 0; r < RR; r++) {
                    float a = 0.0f;
                    for (int i = 0; i < 8; i++) a = fma(xv[i], wv[r][i], a);
                    acc[r][t] += a;
                }
            }
        }
    }
    for (int r = 0; r < RR; r++)
        for (int t = 0; t < NT; t++) {
            float v = simd_sum(acc[r][t]);
            if (lane == 0) red[(int(sg) * RR + r) * NT + t] = v;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks != 0) return;
    for (int o = int(lane); o < RR * NT; o += 32) {
        const int r = o / NT, t = o % NT;
        if (row0 + r >= m || t >= nn) continue;
        float v = 0.0f;
        for (int q = 0; q < SK; q++) v += red[((rg * SK + q) * RR + r) * NT + t];
        if (I[10] > 0) v = unary_chain(v, I[10], I + 11, F);
        y[(ulong)(t0 + t) * m + row0 + r] = f2b(v);
    }
}
#define AFV_ARGS (device ushort*, device const ushort*, device const uint*, device const ushort*, device const ushort*, constant int*, constant float*, uint2, uint, uint)
template [[host_name("gemv_affv4_2")]] kernel void gemv_affv<4, 2, 2> AFV_ARGS;
template [[host_name("gemv_affv4_4")]] kernel void gemv_affv<4, 4, 2> AFV_ARGS;
template [[host_name("gemv_affv8_2")]] kernel void gemv_affv<8, 2, 2> AFV_ARGS;
template [[host_name("gemv_affv8_4")]] kernel void gemv_affv<8, 4, 2> AFV_ARGS;

// ---------------------------------------------------------------- MoE

// Per-expert weight addresses (GPU addresses written by the host).
struct ExpertFp8 {
    device const uchar* gw; device const float* gs;
    device const uchar* uw; device const float* us;
    device const uchar* dw; device const float* ds;
};
struct ExpertAffine {
    device const uint* gw; device const ushort* gs; device const ushort* gb;
    device const uint* uw; device const ushort* us; device const ushort* ub;
    device const uint* dw; device const ushort* ds; device const ushort* db;
};

inline WFp8 fp8_of(device const ExpertFp8& e, int which, int inter, int hidden, int b0, int b1) {
    if (which == 0) return WFp8{e.gw, e.gs, hidden, b0, b1, (hidden + b1 - 1) / b1};
    if (which == 1) return WFp8{e.uw, e.us, hidden, b0, b1, (hidden + b1 - 1) / b1};
    return WFp8{e.dw, e.ds, inter, b0, b1, (inter + b1 - 1) / b1};
}
// bits: gate/up bits, down bits (MLX mixes them per layer)
inline WAffine aff_of(device const ExpertAffine& e, int which, int inter, int hidden, int bits_gu, int bits_d, int gs) {
    if (which == 0) return WAffine{e.gw, e.gs, e.gb, hidden, bits_gu, gs};
    if (which == 1) return WAffine{e.uw, e.us, e.ub, hidden, bits_gu, gs};
    return WAffine{e.dw, e.ds, e.db, inter, bits_d, gs};
}

// Decoding: gate and up for one route and one row of the intermediate, then
// a = rb(rb(silu(rb(g))) * rb(u)). Grid (ceil(inter/8), routes).
// I: inter, hidden, b0, b1 (fp8) | bits_gu, bits_d, gs (affine), kind (0 fp8, 1 affine)
template <typename WL>
inline void gate_up_row(WL g, WL u, device const ushort* xr, int k, uint lane, thread float& ag, thread float& au, int row) {
    float a1 = 0.0f, a2 = 0.0f;
    float gv[2][8], uv[2][8];
    int c = lane * 8;
    // two steps at a time (four weight loads in flight)
    for (; c + 256 < k; c += 512) {
        for (int j = 0; j < 2; j++) {
            g.load8(row, c + 256 * j, gv[j]);
            u.load8(row, c + 256 * j, uv[j]);
        }
        for (int j = 0; j < 2; j++)
            for (int i = 0; i < 8; i++) {
                float xv = b2f(xr[c + 256 * j + i]);
                a1 += xv * gv[j][i];
                a2 += xv * uv[j][i];
            }
    }
    for (; c < k; c += 256) {
        g.load8(row, c, gv[0]);
        u.load8(row, c, uv[0]);
        for (int i = 0; i < 8; i++) {
            float xv = b2f(xr[c + i]);
            a1 += xv * gv[0][i];
            a2 += xv * uv[0][i];
        }
    }
    ag = simd_sum(a1);
    au = simd_sum(a2);
}

kernel void moe_gate_up(device ushort* a [[buffer(0)]], device const ushort* x [[buffer(1)]], device const uint* rtok [[buffer(2)]],
                        device const uint* rexp [[buffer(3)]], device const ExpertFp8* ef [[buffer(4)]], device const ExpertAffine* ea [[buffer(5)]], IP,
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    int inter = I[0], hidden = I[1];
    int row = tg.x * 8 + sg;
    if (row >= inter) return;
    int r = tg.y;
    device const ushort* xr = x + (ulong)rtok[r] * hidden;
    float g, u;
    if (I[7] == 0) {
        device const ExpertFp8& e = ef[min(rexp[r], uint(I[9] - 1))];
        gate_up_row(fp8_of(e, 0, inter, hidden, I[2], I[3]), fp8_of(e, 1, inter, hidden, I[2], I[3]), xr, hidden, lane, g, u, row);
    } else {
        device const ExpertAffine& e = ea[min(rexp[r], uint(I[9] - 1))];
        gate_up_row(aff_of(e, 0, inter, hidden, I[4], I[5], I[6]), aff_of(e, 1, inter, hidden, I[4], I[5], I[6]), xr, hidden, lane, g, u, row);
    }
    if (lane == 0) a[(ulong)r * inter + row] = f2b(rb(silu_f(rb(g))) * rb(u));
}

// y[r, row] = rb(a[r] · down[row]). Grid (ceil(hidden/8), routes). Same I as above.
kernel void moe_down(device ushort* y [[buffer(0)]], device const ushort* a [[buffer(1)]], device const uint* rexp [[buffer(3)]],
                     device const ExpertFp8* ef [[buffer(4)]], device const ExpertAffine* ea [[buffer(5)]], IP,
                     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    int inter = I[0], hidden = I[1];
    int row = tg.x * 8 + sg;
    if (row >= hidden) return;
    int r = tg.y;
    device const ushort* ar = a + (ulong)r * inter;
    uint ex = min(rexp[r], uint(I[9] - 1));  // never past the table (bad routes give wrong numbers, not bad reads)
    if (I[7] == 0) gemv_row(fp8_of(ef[ex], 2, inter, hidden, I[2], I[3]), ar, inter, 1, inter, y + (ulong)r * hidden, hidden, row, lane);
    else gemv_row(aff_of(ea[ex], 2, inter, hidden, I[4], I[5], I[6]), ar, inter, 1, inter, y + (ulong)r * hidden, hidden, row, lane);
}

// Decoding with MLX affine experts: 16 values per lane per step (a block of
// 512 inputs per simdgroup), 4 output rows per simdgroup sharing each input
// load. The lane's 16·BITS bits start at bit c·BITS; c is a multiple of 16, so
// the start is word-aligned for even BITS and 0 or 16 bits in for odd BITS.
// AFW words always cover them and never pass the row's end (rows are whole
// words; an odd-BITS lane starting aligned is followed by another lane in the
// same row). Plain 32-bit shifts only. Requires k % 512 == 0, gs % 16 == 0.
#define AFW(B) (((B) % 2 == 0) ? (B) / 2 : ((B) + 1) / 2)
template <int BITS>
inline void aff_load16(device const uint* w, device const ushort* s, device const ushort* bz, uint k, uint gsh, uint row, uint c, thread float* v) {
    const uint g = row * (k >> gsh) + (c >> gsh);
    const float sv = b2f(s[g]), bv = b2f(bz[g]);
    const uint bit0 = c * BITS;                       // within the row (c < k <= 2^20)
    const uint word = row * ((k * BITS) >> 5) + (bit0 >> 5);
    uint ws[AFW(BITS) + 1];
    for (int i = 0; i < AFW(BITS); i++) ws[i] = w[word + i];
    ws[AFW(BITS)] = 0u;
    if (BITS % 2 == 1 && (bit0 & 31u) != 0u) {
        for (int i = 0; i < AFW(BITS); i++) ws[i] = (ws[i] >> 16) | (ws[i + 1] << 16);
    }
    const uint mask = (1u << BITS) - 1u;
    for (int i = 0; i < 16; i++) {
        const int p = i * BITS, j = p >> 5, sh = p & 31;
        uint q = ws[j] >> sh;
        if (sh + BITS > 32) q |= ws[j + 1] << (32 - sh);
        v[i] = rb_normal(fma(sv, float(q & mask), bv));
    }
}

// Gate and up of one route: a[r, row] = rb(rb(silu(rb(g))) * rb(u)), R rows
// per simdgroup. Grid (ceil(inter/(R·G)), routes), 32·G threads. Decoding uses
// R = 1 (on the M5 Max more simdgroups in flight beat 4 rows each: plain
// 95.5 -> 97.2 tok/s); each row's arithmetic is the same for every R, and the
// _r4 instantiations (the earlier 4 rows) are kept for the tests.
// I: inter, hidden, gs, experts, G
template <int BITS, int R>
kernel void moe_gate_up_aff(device ushort* a [[buffer(0)]], device const ushort* x [[buffer(1)]], device const uint* rtok [[buffer(2)]],
                            device const uint* rexp [[buffer(3)]], device const ExpertAffine* ea [[buffer(4)]], IP,
                            uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const int inter = I[0], hidden = I[1], G = I[4];
    const uint gsh = ctz(uint(I[2]));
    const int row0 = (int(tg.x) * G + int(sg)) * R;
    if (row0 >= inter) return;
    const int r = tg.y;
    device const ExpertAffine& e = ea[min(rexp[r], uint(I[3] - 1))];
    device const ushort* xr = x + (ulong)rtok[r] * hidden;
    int rows[R];
    for (int q = 0; q < R; q++) rows[q] = min(row0 + q, inter - 1);
    float ag[R], au[R];
    for (int q = 0; q < R; q++) ag[q] = au[q] = 0.0f;
    for (int c = int(lane) * 16; c < hidden; c += 512) {
        float xv[16];
        for (int i = 0; i < 16; i++) xv[i] = b2f(xr[c + i]);
        for (int q = 0; q < R; q++) {
            float gv[16], uv[16];
            aff_load16<BITS>(e.gw, e.gs, e.gb, uint(hidden), gsh, uint(rows[q]), uint(c), gv);
            aff_load16<BITS>(e.uw, e.us, e.ub, uint(hidden), gsh, uint(rows[q]), uint(c), uv);
            for (int h = 0; h < 2; h++) {
                float s1 = 0.0f, s2 = 0.0f;
                for (int i = 0; i < 8; i++) {
                    s1 += xv[8 * h + i] * gv[8 * h + i];
                    s2 += xv[8 * h + i] * uv[8 * h + i];
                }
                ag[q] += s1;
                au[q] += s2;
            }
        }
    }
    for (int q = 0; q < R; q++) {
        float g = simd_sum(ag[q]), u = simd_sum(au[q]);
        if (lane == 0 && row0 + q < inter) a[(ulong)r * inter + row0 + q] = f2b(rb(silu_f(rb(g))) * rb(u));
    }
}
template [[host_name("moe_gate_up_aff4")]] kernel void moe_gate_up_aff<4, 1>(device ushort*, device const ushort*, device const uint*, device const uint*, device const ExpertAffine*, constant int*, uint2, uint, uint);
template [[host_name("moe_gate_up_aff4_r4")]] kernel void moe_gate_up_aff<4, 4>(device ushort*, device const ushort*, device const uint*, device const uint*, device const ExpertAffine*, constant int*, uint2, uint, uint);
template [[host_name("moe_gate_up_aff8")]] kernel void moe_gate_up_aff<8, 1>(device ushort*, device const ushort*, device const uint*, device const uint*, device const ExpertAffine*, constant int*, uint2, uint, uint);
template [[host_name("moe_gate_up_aff8_r4")]] kernel void moe_gate_up_aff<8, 4>(device ushort*, device const ushort*, device const uint*, device const uint*, device const ExpertAffine*, constant int*, uint2, uint, uint);

// Down and combine for one token: out[t, row] = rb(Σ over the token's routes,
// in slot order, of rb(rb(a[r] · down[row]) · w[r])), the same arithmetic as
// moe_down then moe_combine. Simdgroup j takes routes j, j+8 (k <= 16), R rows
// each; the per-route values meet in threadgroup memory and are added in slot
// order. Grid (ceil(hidden/R), tokens), 256 threads.
// I: inter, hidden, gs, experts
template <int BITS, int R>
kernel void moe_down_comb(device ushort* out [[buffer(0)]], device const ushort* a [[buffer(1)]], device const uint* tok_off [[buffer(2)]],
                          device const uint* tok_routes [[buffer(3)]], device const float* wts [[buffer(4)]], device const uint* rexp [[buffer(5)]],
                          device const ExpertAffine* ea [[buffer(6)]], IP,
                          uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[16 * R];
    const int inter = I[0], hidden = I[1];
    const uint gsh = ctz(uint(I[2]));
    const int row0 = int(tg.x) * R, t = tg.y;
    const uint q0 = tok_off[t], nq = min(tok_off[t + 1] - q0, 16u);
    int rows[R];
    for (int q = 0; q < R; q++) rows[q] = min(row0 + q, hidden - 1);
    for (uint j = sg; j < nq; j += 8) {
        const uint r = tok_routes[q0 + j];
        device const ExpertAffine& e = ea[min(rexp[r], uint(I[3] - 1))];
        device const ushort* ar = a + (ulong)r * inter;
        float acc[R];
        for (int q = 0; q < R; q++) acc[q] = 0.0f;
        for (int c = int(lane) * 16; c < inter; c += 512) {
            float xv[16];
            for (int i = 0; i < 16; i++) xv[i] = b2f(ar[c + i]);
            for (int q = 0; q < R; q++) {
                float dv[16];
                aff_load16<BITS>(e.dw, e.ds, e.db, uint(inter), gsh, uint(rows[q]), uint(c), dv);
                for (int h = 0; h < 2; h++) {
                    float s1 = 0.0f;
                    for (int i = 0; i < 8; i++) s1 += xv[8 * h + i] * dv[8 * h + i];
                    acc[q] += s1;
                }
            }
        }
        const float wr = wts[r];
        for (int q = 0; q < R; q++) {
            float v = simd_sum(acc[q]);
            if (lane == 0) red[j * R + q] = rb(rb(v) * wr);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0 || lane >= uint(R) || row0 + int(lane) >= hidden) return;
    float acc = 0.0f;
    for (uint j = 0; j < nq; j++) acc += red[j * R + lane];
    out[(ulong)t * hidden + row0 + lane] = f2b(acc);
}
template [[host_name("moe_down_comb4")]] kernel void moe_down_comb<4, 1>(device ushort*, device const ushort*, device const uint*, device const uint*, device const float*, device const uint*, device const ExpertAffine*, constant int*, uint2, uint, uint);
template [[host_name("moe_down_comb4_r4")]] kernel void moe_down_comb<4, 4>(device ushort*, device const ushort*, device const uint*, device const uint*, device const float*, device const uint*, device const ExpertAffine*, constant int*, uint2, uint, uint);
template [[host_name("moe_down_comb5")]] kernel void moe_down_comb<5, 1>(device ushort*, device const ushort*, device const uint*, device const uint*, device const float*, device const uint*, device const ExpertAffine*, constant int*, uint2, uint, uint);
template [[host_name("moe_down_comb5_r4")]] kernel void moe_down_comb<5, 4>(device ushort*, device const ushort*, device const uint*, device const uint*, device const float*, device const uint*, device const ExpertAffine*, constant int*, uint2, uint, uint);
template [[host_name("moe_down_comb6")]] kernel void moe_down_comb<6, 1>(device ushort*, device const ushort*, device const uint*, device const uint*, device const float*, device const uint*, device const ExpertAffine*, constant int*, uint2, uint, uint);
template [[host_name("moe_down_comb6_r4")]] kernel void moe_down_comb<6, 4>(device ushort*, device const ushort*, device const uint*, device const uint*, device const float*, device const uint*, device const ExpertAffine*, constant int*, uint2, uint, uint);
template [[host_name("moe_down_comb8")]] kernel void moe_down_comb<8, 1>(device ushort*, device const ushort*, device const uint*, device const uint*, device const float*, device const uint*, device const ExpertAffine*, constant int*, uint2, uint, uint);
template [[host_name("moe_down_comb8_r4")]] kernel void moe_down_comb<8, 4>(device ushort*, device const ushort*, device const uint*, device const uint*, device const float*, device const uint*, device const ExpertAffine*, constant int*, uint2, uint, uint);


// Prompt reading: grouped GEMM over all experts in one dispatch. Routes are
// sorted by expert on the host; `tiles[t] = (expert, first sorted route,
// count <= 64)`. which: 0 gate, 1 up (x rows through rtok), 2 down (x rows are
// the sorted routes themselves). Output row = sorted route.
// Grid (tiles, ceil(m/64)). I: inter, hidden, b0, b1, bits_gu, bits_d, gs, kind, which
kernel void moe_gemm(device ushort* y [[buffer(0)]], device const ushort* x [[buffer(1)]], device const uint* rtok [[buffer(2)]],
                     device const int* tiles [[buffer(3)]], device const ExpertFp8* ef [[buffer(4)]], device const ExpertAffine* ea [[buffer(5)]], IP,
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[TM * TN];
    int inter = I[0], hidden = I[1], which = I[8];
    int e = tiles[tg.x * 3], start = tiles[tg.x * 3 + 1], cnt = tiles[tg.x * 3 + 2];
    int m = which == 2 ? hidden : inter, k = which == 2 ? inter : hidden;
    int use_map = which == 2 ? 0 : 1;
    if (I[7] == 0)
        gemm_tile(fp8_of(ef[e], which, inter, hidden, I[2], I[3]), x, k, rtok, use_map, start, cnt, tg.y * TN, m, k, y, m, rtok, 0, sh, tid, sg, I[15] != 0);
    else
        gemm_tile(aff_of(ea[e], which, inter, hidden, I[4], I[5], I[6]), x, k, rtok, use_map, start, cnt, tg.y * TN, m, k, y, m, rtok, 0, sh, tid, sg, I[15] != 0);
}

// out[t] = rb( sum over the token's routes (slot order) of rb(y[r] * w[r]) ). I: n, d
kernel void moe_combine(device ushort* out [[buffer(0)]], device const ushort* y [[buffer(1)]], device const uint* tok_off [[buffer(2)]],
                        device const uint* tok_routes [[buffer(3)]], device const float* wts [[buffer(4)]], IP, uint gid [[thread_position_in_grid]]) {
    int n = I[0], d = I[1];
    if (gid >= uint(n * d)) return;
    int t = gid / d, i = gid % d;
    float acc = 0.0f;
    for (uint q = tok_off[t]; q < tok_off[t + 1]; q++) {
        uint r = tok_routes[q];
        acc += rb(b2f(y[(ulong)r * d + i]) * wts[r]);
    }
    out[gid] = f2b(acc);
}

constant float EXP_LH = 0.0108184814453125f, EXP_LM = 1.1943250683543738e-05f, EXP_LL = 2.5310171168115014e-13f;
constant float EXP_T[128] = {0x1.0000000000000p+0f, 0x0.0p+0f, 0x1.02c9a40000000p+0f, -0x1.887fa00000000p-28f, 0x1.059b0e0000000p+0f, -0x1.9d4f520000000p-25f, 0x1.0874520000000p+0f, -0x1.e2990e0000000p-26f, 0x1.0b55860000000p+0f, 0x1.9f31220000000p-25f, 0x1.0e3ec40000000p+0f, -0x1.a585cc0000000p-25f, 0x1.11301e0000000p+0f, -0x1.fdb4960000000p-25f, 0x1.1429aa0000000p+0f, 0x1.d525bc0000000p-25f, 0x1.172b840000000p+0f, -0x1.c157420000000p-27f, 0x1.1a35be0000000p+0f, 0x1.6df96e0000000p-25f, 0x1.1d48740000000p+0f, -0x1.d2e8ca0000000p-25f, 0x1.2063b80000000p+0f, 0x1.0c519a0000000p-25f, 0x1.2387a60000000p+0f, 0x1.ceac480000000p-25f, 0x1.26b4560000000p+0f, 0x1.789f380000000p-26f, 0x1.29e9e00000000p+0f, -0x1.5c04240000000p-25f, 0x1.2d285a0000000p+0f, 0x1.b900c20000000p-26f, 0x1.306fe00000000p+0f, 0x1.4636e20000000p-25f, 0x1.33c08c0000000p+0f, -0x1.b37d200000000p-25f, 0x1.371a740000000p+0f, -0x1.18aac60000000p-25f, 0x1.3a7db40000000p+0f, -0x1.634c020000000p-25f, 0x1.3dea640000000p+0f, 0x1.8246840000000p-25f, 0x1.4160a20000000p+0f, 0x1.f72e2a0000000p-28f, 0x1.44e0860000000p+0f, 0x1.8624b40000000p-30f, 0x1.486a2c0000000p+0f, -0x1.47d8660000000p-25f, 0x1.4bfdae0000000p+0f, -0x1.593abc0000000p-25f, 0x1.4f9b280000000p+0f, -0x1.2c5a6c0000000p-25f, 0x1.5342b60000000p+0f, -0x1.2c56100000000p-25f, 0x1.56f4740000000p+0f, -0x1.295b040000000p-25f, 0x1.5ab07e0000000p+0f, -0x1.5bd5ec0000000p-27f, 0x1.5e76f20000000p+0f, -0x1.4a5bd60000000p-25f, 0x1.6247ec0000000p+0f, -0x1.f8b5500000000p-25f, 0x1.6623880000000p+0f, 0x1.2a91120000000p-27f, 0x1.6a09e60000000p+0f, 0x1.9fcef40000000p-26f, 0x1.6dfb240000000p+0f, -0x1.cd72e80000000p-27f, 0x1.71f75e0000000p+0f, 0x1.1d8bee0000000p-25f, 0x1.75feb60000000p+0f, -0x1.37b3060000000p-25f, 0x1.7a11480000000p+0f, -0x1.829fd00000000p-25f, 0x1.7e2f340000000p+0f, -0x1.2616340000000p-25f, 0x1.82589a0000000p+0f, -0x1.accc7c0000000p-26f, 0x1.868d9a0000000p+0f, -0x1.2edb440000000p-26f, 0x1.8ace540000000p+0f, 0x1.15506e0000000p-27f, 0x1.8f1aea0000000p+0f, -0x1.baa2320000000p-26f, 0x1.93737c0000000p+0f, -0x1.e647440000000p-25f, 0x1.97d82a0000000p+0f, -0x1.0d8d840000000p-31f, 0x1.9c49180000000p+0f, 0x1.51f8480000000p-27f, 0x1.a0c6680000000p+0f, -0x1.2886a60000000p-26f, 0x1.a5503c0000000p+0f, -0x1.b83b540000000p-25f, 0x1.a9e6b60000000p+0f, -0x1.50c0480000000p-25f, 0x1.ae89fa0000000p+0f, -0x1.a94b140000000p-26f, 0x1.b33a2c0000000p+0f, -0x1.ec3a820000000p-26f, 0x1.b7f7700000000p+0f, -0x1.a094380000000p-25f, 0x1.bcc1ea0000000p+0f, -0x1.f687c60000000p-25f, 0x1.c199be0000000p+0f, -0x1.3d56b20000000p-27f, 0x1.c67f120000000p+0f, 0x1.cafa2a0000000p-25f, 0x1.cb720e0000000p+0f, -0x1.8837cc0000000p-27f, 0x1.d072d40000000p+0f, 0x1.40f1300000000p-25f, 0x1.d5818e0000000p+0f, -0x1.822dbc0000000p-27f, 0x1.da9e600000000p+0f, 0x1.ed99420000000p-27f, 0x1.dfc9740000000p+0f, -0x1.908c940000000p-25f, 0x1.e502ee0000000p+0f, 0x1.e2cffe0000000p-26f, 0x1.ea4afa0000000p+0f, 0x1.52486c0000000p-27f, 0x1.efa1be0000000p+0f, 0x1.cc2b440000000p-25f, 0x1.f507660000000p+0f, -0x1.246eb00000000p-26f, 0x1.fa7c180000000p+0f, 0x1.9e90d80000000p-28f};

// exp(x) for x <= 0, correctly rounded in practice (float-float evaluation,
// error ~2^-50, one final rounding; checked over every float32 x <= 0).
// Metal's precise::exp is off by one bit on 40% of inputs. x = (64m + j)·ln2/64 + r, exp(x) = 2^m · 2^(j/64) · e^r.
inline float exp_exact(float x) {
    if (x < -104.0f) return 0.0f;
    if (x == 0.0f) return 1.0f;
    float k = rint(x * 92.33248261689366f);
    float t = x - k * EXP_LH;                 // exact (Cody-Waite, Sterbenz)
    float p = k * EXP_LM;
    float pe = fma(k, EXP_LM, -p);            // k·Lm = p + pe exactly
    float rh = t - p;                         // two-sum (t, -p)
    float bb = rh - t;
    float rl = (t - (rh - bb)) + (-p - bb);
    rl = rl - pe - k * EXP_LL;
    // e^r - 1 = r + r^2/2 + r^3/6 + ...
    float s = rh * rh;
    float se = fma(rh, rh, -s);
    float qh = 0.5f * s;
    float ql = 0.5f * se + rh * rl;
    float c = s * rh * (0.16666666666666666f + rh * (0.041666666666666664f + rh * (0.008333333333333333f + rh * 0.001388888888888889f)));
    float eh = rh + qh;                       // two-sum (rh, qh)
    float b2 = eh - rh;
    float el = (rh - (eh - b2)) + (qh - b2);
    el += rl + ql + c;
    int ki = int(k);
    int j = ki & 63, m = ki >> 6;
    float th = EXP_T[2 * j], tl = EXP_T[2 * j + 1];
    float ph = th * eh;
    float pl = fma(th, eh, -ph);
    float low = tl + pl + th * el + tl * eh;
    float sh = th + ph;                       // two-sum (th, ph)
    float b3 = sh - th;
    float sl = (th - (sh - b3)) + (ph - b3);
    sl += low;
    if (m < -125) {
        // result may be subnormal: scale in two steps
        return ldexp(ldexp(sh + sl, m + 64), -64);
    }
    return ldexp(sh + sl, m);
}

// MoE routing on the GPU, the same arithmetic as fused::route on the host:
// p = exp(l - max) / Σ exp (sum in expert order), top-k by p with ties to the
// lower expert, w = p / Σ_topk p (slot order) if normalizing, rounded to bf16.
// One simdgroup per token. I: experts (<= 1024), k (<= 16), normalize.
// A NaN p never wins a round; a -inf logit gets p = 0, after every expert
// with p > 0; a round with no winner (NaN sum, all -inf or +inf) takes expert s.
// After the sum each lane only touches its own experts (lane, lane + 32,
// ...): it divides them, and the lane owning a chosen expert marks it, so the
// k rounds need no barriers. Every round scans in the same order and reduces
// with the same shuffles as `moe_route_scan` (the earlier version, kept for
// the op test), so it picks the same experts with the same weights.
kernel void moe_route(device uint* oe [[buffer(0)]], device float* ow [[buffer(1)]], device const ushort* logits [[buffer(2)]], IP,
                      uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    int ne = I[0], k = I[1];
    threadgroup float p[1024] __attribute__((aligned(16)));
    device const ushort* row = logits + (ulong)t * ne;
    float m = -INFINITY;
    for (int e = lane; e < ne; e += 32) m = max(m, b2f(row[e]));
    m = simd_max(m);
    for (int e = lane; e < ne; e += 32) p[e] = exp_exact(b2f(row[e]) - m);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    if (lane == 0) {
        // in expert order, as the host does; 4 at a time from threadgroup
        // memory so the adds don't wait on each load (p is 16-byte aligned)
        threadgroup const float4* p4 = (threadgroup const float4*)p;
        int e = 0;
        for (; e + 4 <= ne; e += 4) {
            float4 q = p4[e / 4];
            sum += q.x;
            sum += q.y;
            sum += q.z;
            sum += q.w;
        }
        for (; e < ne; e++) sum += p[e];
    }
    sum = simd_broadcast(sum, 0);
    // (lane 0's reads above are done before any lane writes: every write
    // below needs `sum`, and the barrier orders the rest; this relies on the
    // threadgroup being one simdgroup of 32, as both dispatches send)
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = lane; e < ne; e += 32) p[e] = p[e] / sum;
    float cp[16];
    uint ci[16];
    for (int s = 0; s < k; s++) {
        float best = -INFINITY;
        int bi = ne;
        for (int e = lane; e < ne; e += 32) {
            float v = p[e];
            if (v > best) { best = v; bi = e; }
        }
        // (NaN or all -inf logits leave bi = ne: fall back below)
        for (ushort off = 16; off > 0; off /= 2) {
            float ob = simd_shuffle_xor(best, off);
            int oi = simd_shuffle_xor(bi, off);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
        if (bi >= ne) bi = s;  // only with NaN/inf logits: any valid expert (k <= ne)
        cp[s] = best;
        ci[s] = uint(bi);
        if (bi % 32 == int(lane)) p[bi] = -INFINITY;
    }
    if (lane == 0) {
        float total = 0.0f;
        for (int s = 0; s < k; s++) total += cp[s];
        for (int s = 0; s < k; s++) {
            oe[t * k + s] = ci[s];
            ow[t * k + s] = rb(I[2] != 0 ? cp[s] / total : cp[s]);
        }
    }
}

kernel void moe_route_scan(device uint* oe [[buffer(0)]], device float* ow [[buffer(1)]], device const ushort* logits [[buffer(2)]], IP,
                      uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    int ne = I[0], k = I[1];
    threadgroup float p[1024];
    device const ushort* row = logits + (ulong)t * ne;
    float m = -INFINITY;
    for (int e = lane; e < ne; e += 32) m = max(m, b2f(row[e]));
    m = simd_max(m);
    for (int e = lane; e < ne; e += 32) p[e] = exp_exact(b2f(row[e]) - m);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    if (lane == 0)
        for (int e = 0; e < ne; e++) sum += p[e];
    sum = simd_broadcast(sum, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = lane; e < ne; e += 32) p[e] = p[e] / sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float cp[16];
    uint ci[16];
    for (int s = 0; s < k; s++) {
        float best = -INFINITY;
        int bi = ne;
        for (int e = lane; e < ne; e += 32) {
            float v = p[e];
            if (v > best) { best = v; bi = e; }
        }
        // (NaN or all -inf logits leave bi = ne: fall back below)
        for (ushort off = 16; off > 0; off /= 2) {
            float ob = simd_shuffle_xor(best, off);
            int oi = simd_shuffle_xor(bi, off);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
        if (bi >= ne) bi = s;  // only with NaN/inf logits: any valid expert (k <= ne)
        cp[s] = best;
        ci[s] = uint(bi);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) p[bi] = -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        float total = 0.0f;
        for (int s = 0; s < k; s++) total += cp[s];
        for (int s = 0; s < k; s++) {
            oe[t * k + s] = ci[s];
            ow[t * k + s] = rb(I[2] != 0 ? cp[s] / total : cp[s]);
        }
    }
}

// ---------------------------------------------------------------- copies

// Index of the largest value in each bf16 row, exactly as the host's
// sampling::argmax picks it: the first index holding the strict maximum,
// NaN never chosen, and 0 when nothing is above -inf. One threadgroup per
// row; each thread scans indices tid, tid + T, ... (its first maximum), then
// the larger value wins and ties go to the lower index.
// I: cols. Grid (rows, 1), 1024 threads.
inline void am_pick(thread float& v, thread uint& i, float v2, uint i2) {
    if (v2 > v || (v2 == v && i2 < i)) {
        v = v2;
        i = i2;
    }
}
kernel void argmax_rows(device uint* out [[buffer(0)]], device const ushort* x [[buffer(1)]], IP,
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tv[32];
    threadgroup uint ti[32];
    const uint c = uint(I[0]);
    device const ushort* xr = x + (ulong)row * c;
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint j = tid; j < c; j += nt) {
        float v = b2f(xr[j]);
        if (v > bv) {  // NaN never compares greater; -inf never beats -inf
            bv = v;
            bi = j;
        }
    }
    for (uint o = 16; o > 0; o >>= 1) am_pick(bv, bi, simd_shuffle_down(bv, o), simd_shuffle_down(bi, o));
    if (lane == 0) {
        tv[sg] = bv;
        ti[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    const uint nsg = (nt + 31) / 32;
    bv = lane < nsg ? tv[lane] : -INFINITY;
    bi = lane < nsg ? ti[lane] : 0xFFFFFFFFu;
    for (uint o = 16; o > 0; o >>= 1) am_pick(bv, bi, simd_shuffle_down(bv, o), simd_shuffle_down(bi, o));
    if (lane == 0) out[row] = bi == 0xFFFFFFFFu ? 0u : bi;
}

kernel void fill_zero(device uint* out [[buffer(0)]], IP, uint gid [[thread_position_in_grid]]) {
    if (gid < uint(I[0])) out[gid] = 0;
}

// byte-granular copy in 2-byte units: dst[doff + i] = src[soff + i]. I: count, doff, soff (in ushorts)
kernel void copy_u16(device ushort* dst [[buffer(0)]], device const ushort* src [[buffer(1)]], IP, uint gid [[thread_position_in_grid]]) {
    if (gid < uint(I[0])) dst[(ulong)I[1] + gid] = src[(ulong)I[2] + gid];
}

// concat_cols, one part at a time: out[r, off + j] = part[r, j] for a part
// of cp columns, in an output of total columns. I: n, cp, total, off
kernel void place_cols(device ushort* out [[buffer(0)]], device const ushort* part [[buffer(1)]], IP, uint gid [[thread_position_in_grid]]) {
    const uint n = uint(I[0]), cp = uint(I[1]);
    if (gid >= n * cp) return;
    const uint r = gid / cp, j = gid % cp;
    out[(ulong)r * uint(I[2]) + uint(I[3]) + j] = part[gid];
}

// The DFlash2 block convolution (Backend::block_conv2), as the host does it:
// y[t,c] = rb(k0·x[t,c] + k1·x[t-1,c]) with k_o = base[o,c] + dk[t, col + o·G + c/group]
// in float32, each product and sum rounded on its own (fp contract is off
// for this file), x[-1] = 0. I: n, c, ldk, col, group
kernel void block_conv2(device ushort* out [[buffer(0)]], device const ushort* x [[buffer(1)]], device const ushort* base [[buffer(2)]],
                        device const ushort* dk [[buffer(3)]], IP, uint gid [[thread_position_in_grid]]) {
    const uint n = uint(I[0]), c = uint(I[1]), group = uint(I[4]);
    if (gid >= n * c) return;
    const uint t = gid / c, ch = gid % c, g = c / group;
    device const ushort* d = dk + (ulong)t * uint(I[2]) + uint(I[3]);
    const float k0 = b2f(base[ch]) + b2f(d[ch / group]);
    float s = k0 * b2f(x[gid]);
    if (t > 0) {
        const float k1 = b2f(base[c + ch]) + b2f(d[g + ch / group]);
        s = s + k1 * b2f(x[gid - c]);
    }
    out[gid] = f2b(s);
}

// I: n, d
kernel void embedding(device ushort* out [[buffer(0)]], device const ushort* table [[buffer(1)]], device const uint* ids [[buffer(2)]], IP,
                      uint gid [[thread_position_in_grid]]) {
    int n = I[0], d = I[1];
    if (gid >= uint(n * d)) return;
    int r = gid / d, i = gid % d;
    out[gid] = table[(ulong)ids[r] * d + i];
}

// I: n, cols, groups, stride, offset, len
kernel void strided_cols(device ushort* out [[buffer(0)]], device const ushort* x [[buffer(1)]], IP, uint gid [[thread_position_in_grid]]) {
    int n = I[0], cols = I[1], groups = I[2], stride = I[3], offset = I[4], len = I[5];
    if (gid >= uint(n * groups * len)) return;
    int r = gid / (groups * len), rem = gid % (groups * len);
    int g = rem / len, i = rem % len;
    out[gid] = x[(ulong)r * cols + g * stride + offset + i];
}

// I: n, d, times
kernel void tile_cols(device ushort* out [[buffer(0)]], device const ushort* x [[buffer(1)]], IP, uint gid [[thread_position_in_grid]]) {
    int n = I[0], d = I[1], times = I[2];
    if (gid >= uint(n * d * times)) return;
    int r = gid / (d * times), i = (gid % (d * times)) % d;
    out[gid] = x[(ulong)r * d + i];
}

// ---------------------------------------------------------------- norms

// One threadgroup (256) per (row, group). I: cols, group, wlen, unit_offset. F: eps
kernel void rms_norm(device ushort* out [[buffer(0)]], device const ushort* x [[buffer(1)]], device const ushort* w [[buffer(2)]], IP, FP,
                     uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int cols = I[0], group = I[1], wlen = I[2], unit = I[3];
    int groups = cols / group;
    ulong row = tg / groups;
    int g = tg % groups;
    device const ushort* xs = x + row * cols + g * group;
    float ss = 0.0f;
    for (int i = tid; i < group; i += nt) { float v = b2f(xs[i]); ss += v * v; }
    ss = tg_sum(ss, sh, lane, sg, nsg);
    float inv = precise::rsqrt(ss / float(group) + F[0]);
    for (int i = tid; i < group; i += nt) {
        int col = g * group + i;
        float wi = b2f(w[col % wlen]);
        if (unit) wi += 1.0f;
        out[row * cols + col] = f2b(b2f(xs[i]) * inv * wi);
    }
}

// n = rb(x*rsqrt(mean+eps)); y = rb(rb(w*n) * sigmoid(z)). I: cols, group, wlen. F: eps
kernel void gated_rms_norm(device ushort* out [[buffer(0)]], device const ushort* x [[buffer(1)]], device const ushort* z [[buffer(2)]],
                           device const ushort* w [[buffer(3)]], IP, FP,
                           uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int cols = I[0], group = I[1], wlen = I[2];
    int groups = cols / group;
    ulong row = tg / groups;
    int g = tg % groups;
    ulong base = row * cols + g * group;
    float ss = 0.0f;
    for (int i = tid; i < group; i += nt) { float v = b2f(x[base + i]); ss += v * v; }
    ss = tg_sum(ss, sh, lane, sg, nsg);
    float inv = precise::rsqrt(ss / float(group) + F[0]);
    for (int i = tid; i < group; i += nt) {
        int col = g * group + i;
        float nrm = rb(b2f(x[base + i]) * inv);
        float a = rb(b2f(w[col % wlen]) * nrm);
        out[base + i] = f2b(a * sigmoid_f(b2f(z[base + i])));
    }
}

// ---------------------------------------------------------------- elementwise

// I: total, op (0 silu, 1 sigmoid, 2 scale). F: c
kernel void unary(device ushort* out [[buffer(0)]], device const ushort* x [[buffer(1)]], IP, FP, uint gid [[thread_position_in_grid]]) {
    if (gid >= uint(I[0])) return;
    float v = b2f(x[gid]);
    int op = I[1];
    float r = op == 0 ? silu_f(v) : (op == 1 ? sigmoid_f(v) : v * F[0]);
    out[gid] = f2b(r);
}

// I: total, cols, op (0 add, 1 mul), bcast (0 same, 1 row scalar)
kernel void binary(device ushort* out [[buffer(0)]], device const ushort* a [[buffer(1)]], device const ushort* b [[buffer(2)]], IP,
                   uint gid [[thread_position_in_grid]]) {
    if (gid >= uint(I[0])) return;
    float x = b2f(a[gid]);
    float y = I[3] ? b2f(b[gid / I[1]]) : b2f(b[gid]);
    out[gid] = f2b(I[2] == 0 ? x + y : x * y);
}

// I: total
kernel void swiglu(device ushort* out [[buffer(0)]], device const ushort* g [[buffer(1)]], device const ushort* u [[buffer(2)]], IP,
                   uint gid [[thread_position_in_grid]]) {
    if (gid >= uint(I[0])) return;
    out[gid] = f2b(rb(silu_f(b2f(g[gid]))) * b2f(u[gid]));
}

// y[r, i] = rb( sum_s rb(w*x) / S ). I: n, streams, d
kernel void hc_mix(device ushort* out [[buffer(0)]], device const ushort* x [[buffer(1)]], device const ushort* w [[buffer(2)]], IP,
                   uint gid [[thread_position_in_grid]]) {
    int n = I[0], streams = I[1], d = I[2];
    if (gid >= uint(n * d)) return;
    int r = gid / d, i = gid % d;
    float acc = 0.0f;
    for (int s = 0; s < streams; s++) {
        ulong idx = (ulong)r * streams * d + s * d + i;
        acc += rb(b2f(w[idx]) * b2f(x[idx]));
    }
    out[gid] = f2b(acc / float(streams));
}

// y_s = rb(hyper_s + rb(h * iw[s])). I: n, streams, d
kernel void hc_inject(device ushort* out [[buffer(0)]], device const ushort* hyper [[buffer(1)]], device const ushort* h [[buffer(2)]],
                      device const ushort* iw [[buffer(3)]], IP, uint gid [[thread_position_in_grid]]) {
    int n = I[0], streams = I[1], d = I[2];
    if (gid >= uint(n * streams * d)) return;
    int r = gid / (streams * d), rem = gid % (streams * d);
    int s = rem / d, i = rem % d;
    out[gid] = f2b(b2f(hyper[gid]) + rb(b2f(h[(ulong)r * d + i]) * b2f(iw[r * streams + s])));
}

// ---------------------------------------------------------------- convolution

// u = state rows ++ x rows; y[t,c] = rb(sum_j w[c,j] * u[t + j*dil, c]); optional rb(silu(y)).
// I: n, c, k, dil, silu
kernel void conv1d_causal(device ushort* out [[buffer(0)]], device const ushort* x [[buffer(1)]], device const ushort* w [[buffer(2)]],
                          device const ushort* state [[buffer(3)]], IP, uint gid [[thread_position_in_grid]]) {
    int n = I[0], c = I[1], k = I[2], dil = I[3];
    if (gid >= uint(n * c)) return;
    int hist = (k - 1) * dil;
    int t = gid / c, ch = gid % c;
    float acc = 0.0f;
    for (int j = 0; j < k; j++) {
        int ui = t + j * dil;
        float u = ui < hist ? b2f(state[(ulong)ui * c + ch]) : b2f(x[(ulong)(ui - hist) * c + ch]);
        acc += b2f(w[(ulong)ch * k + j]) * u;
    }
    float v = rb(acc);
    out[gid] = f2b(I[4] ? silu_f(v) : v);
}

// next[r] = u[n + r] for r < hist. I: n, c, hist
kernel void conv_state_next(device ushort* next [[buffer(0)]], device const ushort* x [[buffer(1)]], device const ushort* state [[buffer(2)]], IP,
                            uint gid [[thread_position_in_grid]]) {
    int n = I[0], c = I[1], hist = I[2];
    if (gid >= uint(hist * c)) return;
    int r = gid / c, ch = gid % c;
    int ui = n + r;
    next[gid] = ui < hist ? state[(ulong)ui * c + ch] : x[(ulong)(ui - hist) * c + ch];
}

// ---------------------------------------------------------------- DeltaNet

// I: n, h
kernel void deltanet_gates(device float* g [[buffer(0)]], device ushort* beta [[buffer(1)]], device const ushort* a [[buffer(2)]],
                           device const ushort* b [[buffer(3)]], device const ushort* a_log [[buffer(4)]], device const ushort* dt_bias [[buffer(5)]], IP,
                           uint gid [[thread_position_in_grid]]) {
    int n = I[0], h = I[1];
    if (gid >= uint(n * h)) return;
    int i = gid % h;
    float x = b2f(a[gid]) + b2f(dt_bias[i]);
    // softplus = log1p(exp(x)) with PyTorch's threshold 20. MSL has no log1p:
    // log(u)·e/(u-1) with u = 1+e is accurate to a few ulp (Goldberg's trick).
    float sp = x;
    if (x <= 20.0f) {
        float ex = precise::exp(x);
        float u = 1.0f + ex;
        sp = (u == 1.0f) ? ex : precise::log(u) * ex / (u - 1.0f);
    }
    g[gid] = -precise::exp(b2f(a_log[i])) * sp;
    beta[gid] = f2b(sigmoid_f(b2f(b[gid])));
}

// The delta rule for prompts (more rows than a drafting check): as
// delta_rule_128, but each value column's 128-long sums are split over 4
// lanes (32 keys each, combined with two shuffles), so 4 times as many
// threads share the recurrence and each token's chain is a quarter as long.
// Its sums run in a different order from delta_rule_128, so prompts round
// slightly differently; decoding and drafting checks keep delta_rule_128.
kernel void delta_rule_128_wide(device ushort* out [[buffer(0)]], device const ushort* qkv [[buffer(1)]], device const float* g [[buffer(2)]],
                                device const ushort* beta [[buffer(3)]], device float* state [[buffer(4)]], IP,
                                uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int DK = 128, P = 4, KP = DK / P;
    int n = I[0], hk = I[1], hv = I[2], dv = I[3];
    // a simdgroup: 8 value columns x 4 key parts
    int slices = dv / 8;
    int h = tg / slices, j = (tg % slices) * 8 + int(lane) / P, part = int(lane) % P;
    int kh = h / (hv / hk);
    int cols = 2 * hk * DK + hv * dv;
    threadgroup float qs[DK], ks[DK];
    float s[KP];
    device float* st = state + (ulong)h * DK * dv;
    // lane part holds keys part, part + 4, ... (neighbouring lanes read
    // neighbouring threadgroup words: no bank conflicts)
    for (int i = 0; i < KP; i++) s[i] = st[(ulong)(i * P + part) * dv + j];
    float scale = precise::rsqrt(float(DK));
    for (int t = 0; t < n; t++) {
        device const ushort* row = qkv + (ulong)t * cols;
        float qv[4], kv[4];
        float qn = 0.0f, kn = 0.0f;
        for (int e = 0; e < 4; e++) {
            qv[e] = b2f(row[kh * DK + lane * 4 + e]);
            kv[e] = b2f(row[hk * DK + kh * DK + lane * 4 + e]);
            qn += qv[e] * qv[e];
            kn += kv[e] * kv[e];
        }
        qn = simd_sum(qn);
        kn = simd_sum(kn);
        float qi = precise::rsqrt(qn + 1e-6f), ki = precise::rsqrt(kn + 1e-6f);
        for (int e = 0; e < 4; e++) {
            qs[lane * 4 + e] = qv[e] * qi * scale;
            ks[lane * 4 + e] = kv[e] * ki;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float decay = precise::exp(g[(ulong)t * hv + h]);
        float b = b2f(beta[(ulong)t * hv + h]);
        float v = b2f(row[2 * hk * DK + h * dv + j]);
        float m = 0.0f;
        for (int i = 0; i < KP; i++) { s[i] *= decay; m += s[i] * ks[i * P + part]; }
        m += simd_shuffle_xor(m, 1);
        m += simd_shuffle_xor(m, 2);
        float delta = (v - m) * b;
        float o = 0.0f;
        for (int i = 0; i < KP; i++) { s[i] += ks[i * P + part] * delta; o += s[i] * qs[i * P + part]; }
        o += simd_shuffle_xor(o, 1);
        o += simd_shuffle_xor(o, 2);
        if (part == 0) out[(ulong)t * hv * dv + h * dv + j] = f2b(o);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < KP; i++) st[(ulong)(i * P + part) * dv + j] = s[i];
}

// The gated delta rule, sequential over tokens. Key head size 128.
// One simdgroup per (value head, 32 value columns): lane j owns column
// slice*32 + j of the state (128 floats in registers). q/k norms are computed
// in every simdgroup (cheap) so no simdgroups wait on each other.
// I: n, hk, hv, dv
kernel void delta_rule_128(device ushort* out [[buffer(0)]], device const ushort* qkv [[buffer(1)]], device const float* g [[buffer(2)]],
                           device const ushort* beta [[buffer(3)]], device float* state [[buffer(4)]], IP,
                           uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int DK = 128;
    int n = I[0], hk = I[1], hv = I[2], dv = I[3];
    int slices = dv / 32;
    int h = tg / slices, j = (tg % slices) * 32 + lane;
    int kh = h / (hv / hk);
    int cols = 2 * hk * DK + hv * dv;
    threadgroup float qs[DK], ks[DK];
    float s[DK];
    device float* st = state + (ulong)h * DK * dv;
    for (int i = 0; i < DK; i++) s[i] = st[(ulong)i * dv + j];
    float scale = precise::rsqrt(float(DK));
    for (int t = 0; t < n; t++) {
        device const ushort* row = qkv + (ulong)t * cols;
        float qv[4], kv[4];
        float qn = 0.0f, kn = 0.0f;
        for (int e = 0; e < 4; e++) {
            qv[e] = b2f(row[kh * DK + lane * 4 + e]);
            kv[e] = b2f(row[hk * DK + kh * DK + lane * 4 + e]);
            qn += qv[e] * qv[e];
            kn += kv[e] * kv[e];
        }
        qn = simd_sum(qn);
        kn = simd_sum(kn);
        float qi = precise::rsqrt(qn + 1e-6f), ki = precise::rsqrt(kn + 1e-6f);
        for (int e = 0; e < 4; e++) {
            qs[lane * 4 + e] = qv[e] * qi * scale;
            ks[lane * 4 + e] = kv[e] * ki;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float decay = precise::exp(g[(ulong)t * hv + h]);
        float b = b2f(beta[(ulong)t * hv + h]);
        float v = b2f(row[2 * hk * DK + h * dv + j]);
        float m = 0.0f;
        for (int i = 0; i < DK; i++) { s[i] *= decay; m += s[i] * ks[i]; }
        float delta = (v - m) * b;
        float o = 0.0f;
        for (int i = 0; i < DK; i++) { s[i] += ks[i] * delta; o += s[i] * qs[i]; }
        out[(ulong)t * hv * dv + h * dv + j] = f2b(o);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < DK; i++) st[(ulong)i * dv + j] = s[i];
}

// ---------------------------------------------------------------- rotary

// cs[r * half + j] = (c, s): rb(cos), rb(sin) of the angle, computed on the
// host in float64 from the float32 angle (exactly like the CPU backend).
// I: n, heads, hd, rot
kernel void rope(device ushort* out [[buffer(0)]], device const ushort* x [[buffer(1)]], device const float2* cs [[buffer(2)]], IP,
                 uint gid [[thread_position_in_grid]]) {
    int n = I[0], heads = I[1], hd = I[2], rot = I[3];
    if (gid >= uint(n * heads * hd)) return;
    int half_ = rot / 2;
    int r = gid / (heads * hd);
    int d = gid % hd;
    ulong base = gid - d;
    if (d >= rot) { out[gid] = x[gid]; return; }
    int jj = d < half_ ? d : d - half_;
    float2 t = cs[r * half_ + jj];
    float c = t.x, s = t.y;
    float x1 = b2f(x[base + jj]), x2 = b2f(x[base + jj + half_]);
    float y = d < half_ ? rb(rb(x1 * c) + rb(-x2 * s)) : rb(rb(x2 * c) + rb(x1 * s));
    out[gid] = f2b(y);
}

// I: nout, c, group
kernel void mean_rows(device ushort* out [[buffer(0)]], device const ushort* x [[buffer(1)]], IP, uint gid [[thread_position_in_grid]]) {
    int nout = I[0], c = I[1], group = I[2];
    if (gid >= uint(nout * c)) return;
    int r = gid / c, i = gid % c;
    float acc = 0.0f;
    for (int g = 0; g < group; g++) acc += b2f(x[((ulong)r * group + g) * c + i]);
    out[gid] = f2b(acc / float(group));
}

// ---------------------------------------------------------------- attention

// One threadgroup (8 simdgroups) per (query, head). Keys for query i:
// keys[off[i] .. off[i+1]). Simdgroup w takes every 8th key; lane l owns dims
// l*per .. l*per+per. Online softmax per simdgroup, merged at the end.
// I: heads, kv_heads, hd. F: scale
#define ATT_SG 8
#define MAX_PER 16
kernel void attention(device ushort* out [[buffer(0)]], device const ushort* q [[buffer(1)]], device const ushort* kc [[buffer(2)]],
                      device const ushort* vc [[buffer(3)]], device const uint* keys [[buffer(4)]], device const uint* off [[buffer(5)]], IP, FP,
                      uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    int heads = I[0], kv_heads = I[1], hd = I[2];
    float scale = F[0];
    int i = tg / heads, h = tg % heads;
    int kh = h / (heads / kv_heads);
    int per = hd / 32;
    ulong qcols = (ulong)heads * hd, kcols = (ulong)kv_heads * hd;
    float qv[MAX_PER], acc[MAX_PER];
    for (int e = 0; e < per; e++) { qv[e] = b2f(q[i * qcols + h * hd + lane * per + e]); acc[e] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    uint a = off[i], b = off[i + 1];
    for (uint kk = a + sg; kk < b; kk += ATT_SG) {
        ulong p = keys[kk];
        device const ushort* kr = kc + p * kcols + kh * hd + lane * per;
        float d = 0.0f;
        for (int e = 0; e < per; e++) d += qv[e] * b2f(kr[e]);
        d = simd_sum(d) * scale;
        float mn = max(m, d);
        float corr = precise::exp(m - mn), w = precise::exp(d - mn);
        device const ushort* vr = vc + p * kcols + kh * hd + lane * per;
        for (int e = 0; e < per; e++) acc[e] = acc[e] * corr + w * b2f(vr[e]);
        l = l * corr + w;
        m = mn;
    }
    threadgroup float sm[ATT_SG], sl[ATT_SG];
    threadgroup float sacc[ATT_SG * 512];
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    for (int e = 0; e < per; e++) sacc[sg * 512 + lane * per + e] = acc[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float M = -INFINITY;
        for (int w = 0; w < ATT_SG; w++) M = max(M, sm[w]);
        float L = 0.0f;
        float o[MAX_PER];
        for (int e = 0; e < per; e++) o[e] = 0.0f;
        for (int w = 0; w < ATT_SG; w++) {
            if (sl[w] == 0.0f) continue;
            float f = precise::exp(sm[w] - M);
            L += sl[w] * f;
            for (int e = 0; e < per; e++) o[e] += sacc[w * 512 + lane * per + e] * f;
        }
        for (int e = 0; e < per; e++) out[i * qcols + h * hd + lane * per + e] = f2b(o[e] / L);
    }
}

// Prompts: one threadgroup (8 simdgroups) per (query, KV head) when 8 query
// heads share a KV head and head_dim is 256: each key/value row is read once
// for the 8 heads. The arithmetic is exactly that of `attention` (same
// per-lane partial dot products and simd_sum, the same 8 round-robin partial
// softmaxes updated key by key, the same merge), so results are identical;
// only the work is shared. Simdgroup r = head r for the scores; thread t =
// output dim t for all 8 heads. Keys in blocks of 16.
// I: heads, kv_heads, hd (256). F: scale
kernel void attention_gqa8(device ushort* out [[buffer(0)]], device const ushort* q [[buffer(1)]], device const ushort* kc [[buffer(2)]],
                           device const ushort* vc [[buffer(3)]], device const uint* keys [[buffer(4)]], device const uint* off [[buffer(5)]], IP, FP,
                           uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const int HD = 256, KB = 16;
    int heads = I[0], kv_heads = I[1];
    float scale = F[0];
    int i = tg / kv_heads, kh = tg % kv_heads;
    ulong qcols = (ulong)heads * HD, kcols = (ulong)kv_heads * HD;
    threadgroup ushort Ks[KB * HD], Vs[KB * HD];
    threadgroup float D[8 * KB], C[8 * KB], W[8 * KB];  // [head][key]: score, correction, weight
    threadgroup float Ms[8 * 8], Ls[8 * 8];              // [head][partial]
    // head sg, dims lane*8 .. lane*8+8 (as `attention` with per = 8)
    float qv[8];
    for (int e = 0; e < 8; e++) qv[e] = b2f(q[i * qcols + (ulong)(kh * 8 + sg) * HD + lane * 8 + e]);
    float acc[8][8];  // [head][partial] for output dim tid
    for (int r = 0; r < 8; r++)
        for (int w = 0; w < 8; w++) acc[r][w] = 0.0f;
    float m = -INFINITY, l = 0.0f;  // lanes 0..7 of simdgroup r: partial `lane` of head r
    uint a = off[i], b = off[i + 1];
    for (uint k0 = a; k0 < b; k0 += KB) {
        uint nk = min(uint(KB), b - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            int j = tid / 16, d0 = (tid % 16) * 16;
            if (uint(j) < nk) {
                ulong p = keys[k0 + j];
                device const ushort* kr = kc + p * kcols + kh * HD + d0;
                device const ushort* vr = vc + p * kcols + kh * HD + d0;
                for (int e = 0; e < 16; e++) { Ks[j * HD + d0 + e] = kr[e]; Vs[j * HD + d0 + e] = vr[e]; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // scores of head sg
        for (int j = 0; j < KB; j++) {
            if (uint(j) >= nk) break;
            float d = 0.0f;
            for (int e = 0; e < 8; e++) d += qv[e] * b2f(Ks[j * HD + lane * 8 + e]);
            d = simd_sum(d) * scale;
            if (lane == 0) D[sg * KB + j] = d;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // partial w = key index (from a) mod 8 takes its keys in order (k0 - a is a multiple of 16)
        if (lane < 8) {
            for (int j = int(lane); j < KB; j += 8) {
                if (uint(j) >= nk) break;
                float d = D[sg * KB + j];
                float mn = max(m, d);
                float corr = precise::exp(m - mn), wt = precise::exp(d - mn);
                l = l * corr + wt;
                m = mn;
                C[sg * KB + j] = corr;
                W[sg * KB + j] = wt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < KB; j++) {
            if (uint(j) >= nk) break;
            float v = b2f(Vs[j * HD + tid]);
            for (int r = 0; r < 8; r++) acc[r][j % 8] = acc[r][j % 8] * C[r * KB + j] + W[r * KB + j] * v;
        }
    }
    if (lane < 8) { Ms[sg * 8 + lane] = m; Ls[sg * 8 + lane] = l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < 8; r++) {
        float M = -INFINITY;
        for (int w = 0; w < 8; w++) M = max(M, Ms[r * 8 + w]);
        float L = 0.0f, o = 0.0f;
        for (int w = 0; w < 8; w++) {
            if (Ls[r * 8 + w] == 0.0f) continue;
            float f = precise::exp(Ms[r * 8 + w] - M);
            L += Ls[r * 8 + w] * f;
            o += acc[r][w] * f;
        }
        out[i * qcols + (ulong)(kh * 8 + r) * HD + tid] = f2b(o / L);
    }
}

// Split version for few queries (decoding): grid (n*heads, splits). Split s
// takes keys [a + s*chunk, a + (s+1)*chunk) of the query's list, chunk =
// max(256, ceil(len/32)) (empty splits are skipped by the merge), and writes
// its partial softmax (max, sum, sum of p·v) to `part`; attention_merge
// combines the splits. I: heads, kv_heads, hd, splits. F: scale
kernel void attention_part(device float* part [[buffer(0)]], device const ushort* q [[buffer(1)]], device const ushort* kc [[buffer(2)]],
                           device const ushort* vc [[buffer(3)]], device const uint* keys [[buffer(4)]], device const uint* off [[buffer(5)]], IP, FP,
                           uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    int heads = I[0], kv_heads = I[1], hd = I[2], splits = I[3];
    float scale = F[0];
    int i = tg.x / heads, h = tg.x % heads, sp = tg.y;
    int kh = h / (heads / kv_heads);
    int per = hd / 32;
    ulong qcols = (ulong)heads * hd, kcols = (ulong)kv_heads * hd;
    float qv[MAX_PER], acc[MAX_PER];
    for (int e = 0; e < per; e++) { qv[e] = b2f(q[i * qcols + h * hd + lane * per + e]); acc[e] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    uint a0 = off[i], b0 = off[i + 1];
    // the split depends only on this query's own key count (so a query gives
    // the same result whatever else is in the batch)
    uint chunk = max(256u, (b0 - a0 + 31u) / 32u);
    uint a = min(b0, a0 + sp * chunk), b = min(b0, a + chunk);
    for (uint kk = a + sg; kk < b; kk += ATT_SG) {
        ulong p = keys[kk];
        device const ushort* kr = kc + p * kcols + kh * hd + lane * per;
        float d = 0.0f;
        for (int e = 0; e < per; e++) d += qv[e] * b2f(kr[e]);
        d = simd_sum(d) * scale;
        float mn = max(m, d);
        float corr = precise::exp(m - mn), w = precise::exp(d - mn);
        device const ushort* vr = vc + p * kcols + kh * hd + lane * per;
        for (int e = 0; e < per; e++) acc[e] = acc[e] * corr + w * b2f(vr[e]);
        l = l * corr + w;
        m = mn;
    }
    threadgroup float sm[ATT_SG], sl[ATT_SG];
    threadgroup float sacc[ATT_SG * 512];
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    for (int e = 0; e < per; e++) sacc[sg * 512 + lane * per + e] = acc[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float M = -INFINITY;
        for (int w = 0; w < ATT_SG; w++) M = max(M, sm[w]);
        float L = 0.0f;
        float o[MAX_PER];
        for (int e = 0; e < per; e++) o[e] = 0.0f;
        for (int w = 0; w < ATT_SG; w++) {
            if (sl[w] == 0.0f) continue;
            float f = precise::exp(sm[w] - M);
            L += sl[w] * f;
            for (int e = 0; e < per; e++) o[e] += sacc[w * 512 + lane * per + e] * f;
        }
        device float* dst = part + ((ulong)tg.x * splits + sp) * (hd + 2);
        if (lane == 0) { dst[0] = M; dst[1] = L; }
        for (int e = 0; e < per; e++) dst[2 + lane * per + e] = o[e];
    }
}

// One simdgroup per (query, head): out = rb(sum_s o_s e^(m_s - M) / sum_s l_s e^(m_s - M)).
// I: heads, kv_heads, hd, splits
kernel void attention_merge(device ushort* out [[buffer(0)]], device const float* part [[buffer(1)]], IP,
                            uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    int hd = I[2], splits = I[3];
    device const float* src = part + (ulong)tg * splits * (hd + 2);
    float M = -INFINITY;
    for (int s = 0; s < splits; s++) if (src[s * (hd + 2) + 1] > 0.0f) M = max(M, src[s * (hd + 2)]);
    float L = 0.0f;
    for (int s = 0; s < splits; s++) {
        float l = src[s * (hd + 2) + 1];
        if (l > 0.0f) L += l * precise::exp(src[s * (hd + 2)] - M);
    }
    for (int e = lane; e < hd; e += 32) {
        float o = 0.0f;
        for (int s = 0; s < splits; s++) {
            float l = src[s * (hd + 2) + 1];
            if (l > 0.0f) o += src[s * (hd + 2) + 2 + e] * precise::exp(src[s * (hd + 2)] - M);
        }
        out[(ulong)tg * hd + e] = f2b(o / L);
    }
}

// Float -> uint in the order of f32::total_cmp.
inline uint total_key(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Block-wide exclusive prefix sum (1024 threads = 32 simdgroups); also
// returns the block total. `tmp` holds 33 uints.
inline uint block_prefix(uint x, uint tid, uint lane, uint sg, threadgroup uint* tmp, thread uint& total) {
    uint in_sg = simd_prefix_exclusive_sum(x);
    if (lane == 31) tmp[sg] = in_sg + x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint t = tmp[lane];
        uint ex = simd_prefix_exclusive_sum(t);
        tmp[lane] = ex;
        if (lane == 31) tmp[32] = ex + t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r = tmp[sg] + in_sg;
    total = tmp[32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// The groups each query chose, as bits: after index_select, for queries
// over the budget (cg > budget), bit g of row qi is set for each of its
// budget chosen groups (read back from its key list: group = key / G).
// Rows are `words` 32-bit words, cleared here first (rows of queries
// under the budget are left as they are: nothing reads them).
// qinfo as index_select's. I: words, budget, G
kernel void index_mask(device atomic_uint* mask [[buffer(0)]], device const uint* keys [[buffer(1)]], device const uint* qinfo [[buffer(2)]], IP,
                       uint qi [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint words = uint(I[0]), budget = uint(I[1]), G = uint(I[2]);
    const uint cg = qinfo[3 * qi + 1], o = qinfo[3 * qi + 2];
    if (cg <= budget) return;
    for (uint w = tid; w < words; w += 256) atomic_store_explicit(&mask[(ulong)qi * words + w], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    for (uint at = tid; at < budget; at += 256) {
        const uint g = keys[o + at * G] / G;
        if (g < words * 32) atomic_fetch_or_explicit(&mask[(ulong)qi * words + g / 32], 1u << (g % 32), memory_order_relaxed);
    }
}

// Sparse attention's group choice on the GPU, one threadgroup (1024 threads)
// per query: the `budget` highest scores among the query's cg complete
// groups (total order; equal scores: lower group first), as the host does
// it, found by an exact 4-pass radix select; then the key list in the host's
// order (chosen groups ascending, each expanded to its G positions, then the
// tail cg*G ..= pos). Queries with cg <= budget get 0 ..= pos.
// qinfo[3i..]: pos, cg, offset of its keys. I: score columns, budget, G
kernel void index_select(device uint* keys [[buffer(0)]], device const float* scores [[buffer(1)]], device const uint* qinfo [[buffer(2)]], IP,
                         uint qi [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint ncols = uint(I[0]), budget = uint(I[1]), G = uint(I[2]);
    uint pos = qinfo[3 * qi], cg = qinfo[3 * qi + 1], o = qinfo[3 * qi + 2];
    if (cg <= budget) {
        for (uint p = tid; p <= pos; p += 1024) keys[o + p] = p;
        return;
    }
    device const float* row = scores + (ulong)qi * ncols;
    threadgroup atomic_uint hist[256];
    threadgroup uint tmp[33];
    threadgroup uint shared_state[2];  // chosen prefix, remaining count
    uint prefix = 0, mask = 0, need = budget;
    for (int pass = 0; pass < 4; pass++) {
        uint shift = 24 - 8 * pass;
        if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = tid; g < cg; g += 1024) {
            uint u = total_key(row[g]);
            if ((u & mask) == prefix) atomic_fetch_add_explicit(&hist[(u >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint cum = 0;
            for (int bin = 255; bin >= 0; bin--) {
                uint h = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (cum + h >= need) {
                    shared_state[0] = prefix | (uint(bin) << shift);
                    shared_state[1] = need - cum;
                    break;
                }
                cum += h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = shared_state[0];
        need = shared_state[1];
        mask |= 255u << shift;
    }
    // prefix = the budget-th largest key; take every larger one and the
    // first `need` equal ones in group order
    uint base_eq = 0, base_sel = 0;
    for (uint c0 = 0; c0 < cg; c0 += 1024) {
        uint g = c0 + tid;
        uint u = g < cg ? total_key(row[g]) : 0u;
        uint eq = (g < cg && u == prefix) ? 1u : 0u;
        uint teq, tsel;
        uint eq_rank = base_eq + block_prefix(eq, tid, lane, sg, tmp, teq);
        uint sel = (g < cg && (u > prefix || (eq && eq_rank < need))) ? 1u : 0u;
        uint at = base_sel + block_prefix(sel, tid, lane, sg, tmp, tsel);
        if (sel)
            for (uint e = 0; e < G; e++) keys[o + at * G + e] = g * G + e;
        base_eq += teq;
        base_sel += tsel;
    }
    for (uint p = cg * G + tid; p <= pos; p += 1024) keys[o + budget * G + (p - cg * G)] = p;
}

// s[i, g] = sum_h relu(q_ih . k_g) / sqrt(d). One simdgroup per (i, g). I: n, groups, heads, d
kernel void index_scores(device float* out [[buffer(0)]], device const ushort* q [[buffer(1)]], device const ushort* keys [[buffer(2)]], IP,
                         uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    int n = I[0], groups = I[1], heads = I[2], d = I[3];
    uint w = gid / 32;
    if (w >= uint(n * groups)) return;
    int i = w / groups, g = w % groups;
    float total = 0.0f;
    for (int h = 0; h < heads; h++) {
        float dot = 0.0f;
        for (int e = lane; e < d; e += 32) dot += b2f(q[(ulong)i * heads * d + h * d + e]) * b2f(keys[(ulong)g * d + e]);
        dot = simd_sum(dot);
        total += max(dot, 0.0f);
    }
    if (lane == 0) out[(ulong)i * groups + g] = total * precise::rsqrt(float(d));
}

// ---------------------------------------------------------------- PLE gate

// One threadgroup per (row, stream): dd = rb(rb(sum rb(k*q)) / sqrt(D));
// a = rb(sqrt(max(|dd|, 1e-6))) * sign; y = rb(rb(sigmoid(a)) * value). I: streams, d
kernel void ple_gate(device ushort* out [[buffer(0)]], device const ushort* k [[buffer(1)]], device const ushort* q [[buffer(2)]],
                     device const ushort* value [[buffer(3)]], IP,
                     uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int streams = I[0], d = I[1];
    int row = tg / streams, s = tg % streams;
    ulong base = (ulong)row * streams * d + s * d;
    float acc = 0.0f;
    for (int i = tid; i < d; i += nt) acc += rb(b2f(k[base + i]) * b2f(q[base + i]));
    acc = tg_sum(acc, sh, lane, sg, nsg);
    float dd = rb(rb(acc) / precise::sqrt(float(d)));
    float mag = fabs(dd) > 1e-6f ? fabs(dd) : rb(1e-6f);
    float sign = dd > 0.0f ? 1.0f : (dd < 0.0f ? -1.0f : 0.0f);
    float a = rb(precise::sqrt(mag)) * sign;
    float sgm = rb(sigmoid_f(a));
    for (int i = tid; i < d; i += nt) out[base + i] = f2b(sgm * b2f(value[(ulong)row * d + i]));
}

