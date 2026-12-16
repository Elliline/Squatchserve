
// ---------------------------------------------------------------- tensor units (Metal 4)
// Prompt-reading GEMM on the GPU's matrix units through Apple's public
// MetalPerformancePrimitives `matmul2d` (M5 and later). Same contract as
// gemm_affine: y[n, m] = rb(x[n, k] · W[m, k]ᵀ), W dequantized to bf16
// exactly as WAffine::load8 does, products exact (bf16 x bf16), sums in
// float32 (in the units' own order, so not bit-identical to gemm_affine;
// prompts are never compared bitwise with decoding).
// Tile: 64 rows of x x 64 outputs, k in steps of 32, 4 simdgroups.
// I: n, m, k, bits, group. Needs k % 32 == 0 and WAffine::load8's rules.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

#define NX_M 64
#define NX_N 64
#define NX_K 32
// One 64 x 64 output tile. Rows of x may come through a map (MoE: the
// tokens routed to one expert); output rows are row0.. of y.
inline void nax_tile(WAffine wl, device const ushort* x, device const uint* xmap, bool use_xmap, int row0, int nrows, int col0, int m,
                     int k, device ushort* y, threadgroup bfloat* xs, threadgroup bfloat* ws, uint tid) {
    constexpr auto desc = matmul2d_descriptor(NX_M, NX_N, NX_K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    // extents are (inner, outer): A is rows x k (k contiguous), B is
    // outputs x k (k contiguous, so transposed)
    auto tA = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(xs, dextents<int32_t, 2>(NX_K, NX_M));
    auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(ws, dextents<int32_t, 2>(NX_K, NX_N));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    // this thread's row (of x and of W) and 16 of the 32 columns
    const int lr = int(tid) / 2, lc = (int(tid) % 2) * 16;
    // xmap (when used) starts at this tile's first row
    const int xr = lr < nrows ? (use_xmap ? int(xmap[lr]) : row0 + lr) : -1;
    const int wo = col0 + lr;
    for (int k0 = 0; k0 < k; k0 += NX_K) {
        float v[8];
        for (int h = 0; h < 2; h++) {
            const int c = k0 + lc + 8 * h;
            if (xr >= 0) {
                device const ushort* xp = x + (ulong)xr * k + c;
                for (int i = 0; i < 8; i++) xs[lr * NX_K + lc + 8 * h + i] = as_type<bfloat>(xp[i]);
            } else {
                for (int i = 0; i < 8; i++) xs[lr * NX_K + lc + 8 * h + i] = bfloat(0.0f);
            }
            if (wo < m) wl.load8(wo, c, v);
            else for (int i = 0; i < 8; i++) v[i] = 0.0f;
            for (int i = 0; i < 8; i++) ws[lr * NX_K + lc + 8 * h + i] = bfloat(v[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);  // (output, row) within the tile
        const int o = col0 + int(idx[0]), r = int(idx[1]);
        if (r < nrows && o < m) y[(ulong)(row0 + r) * m + o] = f2b(cT[i]);
    }
}

// Dense: x read by the matrix units straight from device memory; only the
// weight tile is dequantized into threadgroup memory.
inline void nax_tile_dense(WAffine wl, device const ushort* x, int row0, int nrows, int col0, int m, int k, device ushort* y,
                           threadgroup bfloat* ws, uint tid) {
    constexpr auto desc = matmul2d_descriptor(NX_M, NX_N, NX_K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)(x + (ulong)row0 * k), dextents<int32_t, 2>(NX_K, nrows), array<int32_t, 2>{1, k});
    auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(ws, dextents<int32_t, 2>(NX_K, NX_N));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    const int lr = int(tid) / 2, lc = (int(tid) % 2) * 16;
    const int wo = col0 + lr;
    for (int k0 = 0; k0 < k; k0 += NX_K) {
        float v[8];
        for (int h = 0; h < 2; h++) {
            const int c = k0 + lc + 8 * h;
            if (wo < m) wl.load8(wo, c, v);
            else for (int i = 0; i < 8; i++) v[i] = 0.0f;
            for (int i = 0; i < 8; i++) ws[lr * NX_K + lc + 8 * h + i] = bfloat(v[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)(x + (ulong)row0 * k + k0), dextents<int32_t, 2>(NX_K, nrows), array<int32_t, 2>{1, k});
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        const int o = col0 + int(idx[0]), r = int(idx[1]);
        if (r < nrows && o < m) y[(ulong)(row0 + r) * m + o] = f2b(cT[i]);
    }
}

kernel void gemm_affine_nax(device ushort* y [[buffer(0)]], device const ushort* x [[buffer(1)]], device const uint* w [[buffer(2)]],
                            device const ushort* s [[buffer(3)]], device const ushort* bz [[buffer(4)]], IP,
                            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat ws[NX_N * NX_K];  // [output][k]
    const int n = I[0], m = I[1], k = I[2];
    WAffine wl = {w, s, bz, k, I[3], I[4]};
    const int row0 = int(tg.y) * NX_M;
    nax_tile_dense(wl, x, row0, min(NX_M, n - row0), int(tg.x) * NX_N, m, k, y, ws, tid);
}

// The prompt-time MoE grouped GEMM (moe_gemm) for MLX affine experts on
// the matrix units. Same inputs: routes sorted by expert, tiles[t] =
// (expert, first sorted route, count <= 64); which: 0 gate, 1 up (x rows
// through rtok), 2 down (x rows are the sorted routes). Output row = sorted
// route. Grid (tiles, ceil(m/64)), 128 threads.
// I: inter, hidden, b0, b1, bits_gu, bits_d, gs, kind (1), which
struct ExpertAffine {
    device const uint* gw; device const ushort* gs; device const ushort* gb;
    device const uint* uw; device const ushort* us; device const ushort* ub;
    device const uint* dw; device const ushort* ds; device const ushort* db;
};
kernel void moe_gemm_aff_nax(device ushort* y [[buffer(0)]], device const ushort* x [[buffer(1)]], device const uint* rtok [[buffer(2)]],
                             device const int* tiles [[buffer(3)]], device const ExpertAffine* ea [[buffer(4)]], IP,
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat xs[NX_M * NX_K];
    threadgroup bfloat ws[NX_N * NX_K];
    const int inter = I[0], hidden = I[1], which = I[8];
    const int e = tiles[tg.x * 3], start = tiles[tg.x * 3 + 1], cnt = tiles[tg.x * 3 + 2];
    const int m = which == 2 ? hidden : inter, k = which == 2 ? inter : hidden;
    device const ExpertAffine& ex = ea[e];
    WAffine wl = which == 0 ? WAffine{ex.gw, ex.gs, ex.gb, hidden, I[4], I[6]}
               : which == 1 ? WAffine{ex.uw, ex.us, ex.ub, hidden, I[4], I[6]}
                            : WAffine{ex.dw, ex.ds, ex.db, inter, I[5], I[6]};
    // output rows are the sorted routes start..start+cnt
    nax_tile(wl, x, rtok + start, which != 2, start, cnt, int(tg.y) * NX_N, m, k, y, xs, ws, tid);
}

// Prompt attention on the matrix units (flash-attention style, our own
// design). Grid (ceil(n/32), heads), 128 threads: 32 queries of one head.
// Needs head_dim 256 and, for each query, keys that are one run of cache
// rows kstart[i] .. kstart[i] + klen[i] with the same kstart for all 32
// queries of a block (a causal prompt: each query takes a prefix of the
// same run); the host checks this and otherwise uses attention_gqa8.
// Per 32-key block: S = Q·Kᵀ (bf16 x bf16, float32 sums), scaled and
// masked; an online softmax per query row in float32; O = O·corr + P·V with
// P in float32. Result rounded to bf16 once at the end.
// I: n, heads, kv_heads. F: scale
#define AQ 32  // = ATTN_NAX_BLOCK in metal.rs
#define AK 32
#define AHD 256
kernel void attention_nax(device ushort* out [[buffer(0)]], device const ushort* q [[buffer(1)]], device const ushort* kc [[buffer(2)]],
                          device const ushort* vc [[buffer(3)]], device const uint* kstart [[buffer(4)]], device const uint* klen [[buffer(5)]], IP, FP,
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ss[AQ * AK];  // scores, then weights P [query][key]
    threadgroup float Cs[AQ], Ls[AQ];
    const int n = I[0], heads = I[1], kv_heads = I[2];
    const float scale = F[0];
    const int i0 = int(tg.x) * AQ, nq = min(AQ, n - i0), h = int(tg.y), kh = h / (heads / kv_heads);
    const int qcols = heads * AHD, kcols = kv_heads * AHD;
    const ulong p0 = kstart[i0];
    int lmax = 0;
    for (int j = 0; j < nq; j++) lmax = max(lmax, int(klen[i0 + j]));
    // this thread's row for the softmax: 4 threads per query row
    const int sr = int(tid) / 4, sp = int(tid) % 4;
    const int slen = sr < nq ? int(klen[i0 + sr]) : 0;
    float m = -INFINITY, l = 0.0f;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)(q + (ulong)i0 * qcols + (ulong)h * AHD),
                                                                        dextents<int32_t, 2>(AHD, nq), array<int32_t, 2>{1, qcols});
    constexpr auto dS = matmul2d_descriptor(AQ, AK, AHD, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dS, execution_simdgroups<4>> opS;
    constexpr auto dO = matmul2d_descriptor(AQ, AHD, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dO, execution_simdgroups<4>> opO;
    auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)kc, dextents<int32_t, 2>(AHD, AK), array<int32_t, 2>{1, kcols});
    auto tV0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)vc, dextents<int32_t, 2>(AHD, AK), array<int32_t, 2>{1, kcols});
    auto tP0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Ss, dextents<int32_t, 2>(AK, AQ), array<int32_t, 2>{1, AK});
    auto cS = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
    auto cO = opO.template get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    #pragma unroll
    for (uint16_t e = 0; e < cO.get_capacity(); ++e)
        if (cO.is_valid_element(e)) cO[e] = 0.0f;

    for (int kb = 0; kb < lmax; kb += AK) {
        const int nk = min(AK, lmax - kb);
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)(kc + (p0 + kb) * kcols + (ulong)kh * AHD),
                                                                            dextents<int32_t, 2>(AHD, nk), array<int32_t, 2>{1, kcols});
        opS.run(tQ, tK, cS);
        #pragma unroll
        for (uint16_t e = 0; e < cS.get_capacity(); ++e) {
            if (!cS.is_valid_element(e)) continue;
            auto ix = cS.get_multidimensional_index(e);  // (key, query)
            Ss[int(ix[1]) * AK + int(ix[0])] = cS[e] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // online softmax: row sr, keys sp*8 .. sp*8+8 of this block
        float s[8], bm = -INFINITY;
        for (int j = 0; j < 8; j++) {
            const int c = sp * 8 + j;
            s[j] = (c < nk && kb + c < slen) ? Ss[sr * AK + c] : -INFINITY;
            bm = max(bm, s[j]);
        }
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 2));
        const float mn = max(m, bm);
        const float corr = mn == -INFINITY ? 1.0f : precise::exp(m - mn);
        float ps = 0.0f;
        for (int j = 0; j < 8; j++) {
            const float p = s[j] == -INFINITY ? 0.0f : precise::exp(s[j] - mn);
            ps += p;
            Ss[sr * AK + sp * 8 + j] = p;
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 2);
        l = l * corr + ps;
        m = mn;
        if (sp == 0) Cs[sr] = corr;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t e = 0; e < cO.get_capacity(); ++e) {
            if (!cO.is_valid_element(e)) continue;
            auto ix = cO.get_multidimensional_index(e);  // (dim, query)
            cO[e] *= Cs[int(ix[1])];
        }
        auto tP = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Ss, dextents<int32_t, 2>(nk, AQ), array<int32_t, 2>{1, AK});
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)(vc + (p0 + kb) * kcols + (ulong)kh * AHD),
                                                                            dextents<int32_t, 2>(AHD, nk), array<int32_t, 2>{1, kcols});
        opO.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sp == 0) Ls[sr] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t e = 0; e < cO.get_capacity(); ++e) {
        if (!cO.is_valid_element(e)) continue;
        auto ix = cO.get_multidimensional_index(e);
        const int d = int(ix[0]), r = int(ix[1]);
        if (r < nq && d < AHD) out[(ulong)(i0 + r) * qcols + (ulong)h * AHD + d] = f2b(cO[e] / Ls[r]);
    }
}

// attention_nax over each query's causal keys 0 ..= pos (klen = pos + 1),
// masked to its sparse choice (mask bits from index_mask), skipping key tiles
// no query of the block chose. Prompts only (the sums run in a different
// order from attention_gqa8's).
kernel void attention_nax_masked(device ushort* out [[buffer(0)]], device const ushort* q [[buffer(1)]], device const ushort* kc [[buffer(2)]],
                          device const ushort* vc [[buffer(3)]], device const uint* klen [[buffer(4)]], device const uint* mask [[buffer(5)]], IP, FP,
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ss[AQ * AK];  // scores, then weights P [query][key]
    threadgroup float Cs[AQ], Ls[AQ];
    const int n = I[0], heads = I[1], kv_heads = I[2];
    const float scale = F[0];
    const int i0 = int(tg.x) * AQ, nq = min(AQ, n - i0), h = int(tg.y), kh = h / (heads / kv_heads);
    const int qcols = heads * AHD, kcols = kv_heads * AHD;
    const ulong p0 = 0;
    // I[3..6): mask words per query, budget (groups), G (tokens per group)
    const int words = I[3], budget = I[4], G = I[5];
    int lmax = 0;
    for (int j = 0; j < nq; j++) lmax = max(lmax, int(klen[i0 + j]));
    // this thread's row for the softmax: 4 threads per query row
    const int sr = int(tid) / 4, sp = int(tid) % 4;
    const int slen = sr < nq ? int(klen[i0 + sr]) : 0;
    // this row's choice: every finished group (cg <= budget), or its chosen
    // groups (mask bits) and the unfinished group's keys cg*G ..= pos
    const int cg = slen / G;
    const bool every = cg <= budget;
    device const uint* mrow = mask + (ulong)(i0 + min(sr, nq - 1)) * words;
    auto allowed = [&](int key) -> bool {
        if (key >= slen) return false;
        if (every || key >= cg * G) return true;
        const int g = key / G;
        return (mrow[g / 32] >> (g % 32)) & 1u;
    };
    threadgroup int any_tg;
    float m = -INFINITY, l = 0.0f;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)(q + (ulong)i0 * qcols + (ulong)h * AHD),
                                                                        dextents<int32_t, 2>(AHD, nq), array<int32_t, 2>{1, qcols});
    constexpr auto dS = matmul2d_descriptor(AQ, AK, AHD, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dS, execution_simdgroups<4>> opS;
    constexpr auto dO = matmul2d_descriptor(AQ, AHD, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dO, execution_simdgroups<4>> opO;
    auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)kc, dextents<int32_t, 2>(AHD, AK), array<int32_t, 2>{1, kcols});
    auto tV0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)vc, dextents<int32_t, 2>(AHD, AK), array<int32_t, 2>{1, kcols});
    auto tP0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Ss, dextents<int32_t, 2>(AK, AQ), array<int32_t, 2>{1, AK});
    auto cS = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
    auto cO = opO.template get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    #pragma unroll
    for (uint16_t e = 0; e < cO.get_capacity(); ++e)
        if (cO.is_valid_element(e)) cO[e] = 0.0f;

    for (int kb = 0; kb < lmax; kb += AK) {
        const int nk = min(AK, lmax - kb);
        // skip a tile no query of the block chose a key of (the same for
        // every thread: decided through threadgroup memory)
        if (tid == 0) any_tg = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sr < nq) {
            // every key of the tile: this row's 4 threads take 8 each
            bool a = false;
            for (int j = 0; j < 8 && !a; j++) a = sp * 8 + j < nk && allowed(kb + sp * 8 + j);
            if (a) any_tg = 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (any_tg == 0) continue;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)(kc + (p0 + kb) * kcols + (ulong)kh * AHD),
                                                                            dextents<int32_t, 2>(AHD, nk), array<int32_t, 2>{1, kcols});
        opS.run(tQ, tK, cS);
        #pragma unroll
        for (uint16_t e = 0; e < cS.get_capacity(); ++e) {
            if (!cS.is_valid_element(e)) continue;
            auto ix = cS.get_multidimensional_index(e);  // (key, query)
            Ss[int(ix[1]) * AK + int(ix[0])] = cS[e] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // online softmax: row sr, keys sp*8 .. sp*8+8 of this block
        float s[8], bm = -INFINITY;
        for (int j = 0; j < 8; j++) {
            const int c = sp * 8 + j;
            s[j] = (c < nk && allowed(kb + c)) ? Ss[sr * AK + c] : -INFINITY;
            bm = max(bm, s[j]);
        }
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 2));
        const float mn = max(m, bm);
        const float corr = mn == -INFINITY ? 1.0f : precise::exp(m - mn);
        float ps = 0.0f;
        for (int j = 0; j < 8; j++) {
            const float p = s[j] == -INFINITY ? 0.0f : precise::exp(s[j] - mn);
            ps += p;
            Ss[sr * AK + sp * 8 + j] = p;
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 2);
        l = l * corr + ps;
        m = mn;
        if (sp == 0) Cs[sr] = corr;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t e = 0; e < cO.get_capacity(); ++e) {
            if (!cO.is_valid_element(e)) continue;
            auto ix = cO.get_multidimensional_index(e);  // (dim, query)
            cO[e] *= Cs[int(ix[1])];
        }
        auto tP = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Ss, dextents<int32_t, 2>(nk, AQ), array<int32_t, 2>{1, AK});
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)(vc + (p0 + kb) * kcols + (ulong)kh * AHD),
                                                                            dextents<int32_t, 2>(AHD, nk), array<int32_t, 2>{1, kcols});
        opO.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sp == 0) Ls[sr] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t e = 0; e < cO.get_capacity(); ++e) {
        if (!cO.is_valid_element(e)) continue;
        auto ix = cO.get_multidimensional_index(e);
        const int d = int(ix[0]), r = int(ix[1]);
        if (r < nq && d < AHD) out[(ulong)(i0 + r) * qcols + (ulong)h * AHD + d] = f2b(cO[e] / Ls[r]);
    }
}
