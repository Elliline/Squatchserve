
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

