// Fused MoE decode step for Qwen4-style experts (one token), for AMD gfx1151
// (wave32). Two launches per layer:
//
//   1. route_gate_up: every block redoes the router's softmax + top-k from
//      the router logits (num_experts values; cheaper than another launch),
//      then each warp computes one (gate, up) row pair of one chosen expert
//      straight from the expert weights, applies silu(gate) * up.
//   2. down_sum: each warp computes one output element: for each chosen
//      expert in ascending expert order, dot(down row, h), times the routing
//      weight, added in bf16, matching transformers' plain loop
//      (index_add_ into a zeroed bf16 tensor, experts in ascending order).
//
// Rounding follows the PyTorch bf16 ops it replaces: linear outputs, silu,
// the product, the weighted contribution and each running sum are rounded
// to bf16; dot products accumulate in fp32.
//
// Written for SquatchServe. Ideas only (no code) from llama.cpp's MoE
// matrix-vector path (MIT): one warp per output row, reading the chosen
// experts' rows in place instead of copying them.
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int WARP = 32;            // gfx1151 runs wave32
constexpr int WARPS_PER_BLOCK = 8;  // 256 threads
constexpr int THREADS = WARP * WARPS_PER_BLOCK;
constexpr int MAX_EXPERTS = 1024;
constexpr int MAX_TOPK = 32;

__device__ __forceinline__ float bf2f(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

// Round to nearest even, as PyTorch's float -> bfloat16 conversion does.
__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) {
    return static_cast<uint16_t>((u >> 16) | 0x40u);  // quiet NaN
  }
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float round_bf(float f) { return bf2f(f2bf(f)); }

// Ranking for top-k, as torch.topk: NaN counts as the largest value; equal
// values (and NaN vs NaN) go to the lower expert id.
__device__ __forceinline__ bool ranks_higher(float v, int i, float best, int besti) {
  const bool vn = isnan(v), bn = isnan(best);
  if (vn != bn) return vn;
  if (vn) return i < besti;
  return v > best || (v == best && i < besti);
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = WARP / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, WARP);
  return v;
}

// Dot product of a bf16 row (global, 16-byte aligned) with a float vector in
// shared memory, n % (WARP * 8) == 0. Each lane reads 8 bf16 at a time.
__device__ __forceinline__ float warp_dot(const uint16_t* __restrict__ row,
                                          const float* __restrict__ vec, int n, int lane) {
  float acc = 0.f;
  for (int base = lane * 8; base < n; base += WARP * 8) {
    uint4 pk = *reinterpret_cast<const uint4*>(row + base);
    const uint16_t* e = reinterpret_cast<const uint16_t*>(&pk);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc += bf2f(e[j]) * vec[base + j];
  }
  return warp_sum(acc);
}

// Router: softmax over num_experts logits (fp32, like
// softmax(dtype=float)), top-k (ties -> lower expert id), optional
// renormalisation, then the chosen experts sorted ascending. Results in
// shared memory, valid for every thread after the final barrier.
#define s_taken(i) ((s_taken_bits[(i) >> 5] >> ((i) & 31)) & 1u)
#define s_taken_mark(i) (s_taken_bits[(i) >> 5] |= (1u << ((i) & 31)))

__device__ void route(const uint16_t* __restrict__ logits, int n_exp, int top_k, bool norm_topk,
                      float* s_prob, float* s_red, int* s_redi, int* s_idx, float* s_w,
                      unsigned* s_taken_bits) {
  const int tid = threadIdx.x;
  for (int i = tid; i < MAX_EXPERTS / 32; i += THREADS) s_taken_bits[i] = 0u;
  float m = -INFINITY;
  for (int i = tid; i < n_exp; i += THREADS) {
    float v = bf2f(logits[i]);
    s_prob[i] = v;
    m = fmaxf(m, v);
  }
  s_red[tid] = m;
  __syncthreads();
  for (int s = THREADS / 2; s > 0; s >>= 1) {
    if (tid < s) s_red[tid] = fmaxf(s_red[tid], s_red[tid + s]);
    __syncthreads();
  }
  m = s_red[0];
  __syncthreads();
  float sum = 0.f;
  for (int i = tid; i < n_exp; i += THREADS) {
    float e = expf(s_prob[i] - m);
    s_prob[i] = e;
    sum += e;
  }
  s_red[tid] = sum;
  __syncthreads();
  for (int s = THREADS / 2; s > 0; s >>= 1) {
    if (tid < s) s_red[tid] += s_red[tid + s];
    __syncthreads();
  }
  const float total = s_red[0];
  __syncthreads();
  for (int i = tid; i < n_exp; i += THREADS) s_prob[i] = s_prob[i] / total;
  __syncthreads();

  for (int k = 0; k < top_k; ++k) {
    float best = -INFINITY;
    int besti = n_exp;  // "none yet"; any real candidate ranks higher
    for (int i = tid; i < n_exp; i += THREADS) {
      if (s_taken(i)) continue;
      float v = s_prob[i];
      if (ranks_higher(v, i, best, besti)) { best = v; besti = i; }
    }
    s_red[tid] = best;
    s_redi[tid] = besti;
    __syncthreads();
    for (int s = THREADS / 2; s > 0; s >>= 1) {
      if (tid < s) {
        float ov = s_red[tid + s];
        int oi = s_redi[tid + s];
        if (ranks_higher(ov, oi, s_red[tid], s_redi[tid])) {
          s_red[tid] = ov;
          s_redi[tid] = oi;
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      int pick = s_redi[0];
      if (pick < 0 || pick >= n_exp) pick = 0;  // never happens (top_k <= n_exp); never index out of range
      s_idx[k] = pick;
      s_w[k] = s_red[0];
      s_taken_mark(pick);
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (norm_topk) {
      float t = 0.f;
      for (int k = 0; k < top_k; ++k) t += s_w[k];
      for (int k = 0; k < top_k; ++k) s_w[k] /= t;
    }
    // weights become bf16 (router_top_value.to(router_logits.dtype))
    for (int k = 0; k < top_k; ++k) s_w[k] = round_bf(s_w[k]);
    // ascending expert order (insertion sort; top_k is small)
    for (int a = 1; a < top_k; ++a) {
      int ia = s_idx[a];
      float wa = s_w[a];
      int b = a - 1;
      while (b >= 0 && s_idx[b] > ia) {
        s_idx[b + 1] = s_idx[b];
        s_w[b + 1] = s_w[b];
        --b;
      }
      s_idx[b + 1] = ia;
      s_w[b + 1] = wa;
    }
  }
  __syncthreads();
}

// grid: top_k * (inter / WARPS_PER_BLOCK) blocks; dynamic shared: hidden floats
__global__ void __launch_bounds__(THREADS)
route_gate_up(const uint16_t* __restrict__ x, const uint16_t* __restrict__ logits,
              const uint16_t* __restrict__ gate_up,  // [E, 2I, H]
              uint16_t* __restrict__ h_out,          // [K, I]
              int* __restrict__ idx_out, float* __restrict__ w_out,
              int hidden, int inter, int n_exp, int top_k, int norm_topk) {
  extern __shared__ float s_x[];
  __shared__ float s_prob[MAX_EXPERTS];
  __shared__ float s_red[THREADS];
  __shared__ int s_redi[THREADS];
  __shared__ int s_idx[MAX_TOPK];
  __shared__ float s_w[MAX_TOPK];
  __shared__ unsigned s_taken_bits[MAX_EXPERTS / 32];

  for (int i = threadIdx.x; i < hidden; i += THREADS) s_x[i] = bf2f(x[i]);
  route(logits, n_exp, top_k, norm_topk != 0, s_prob, s_red, s_redi, s_idx, s_w, s_taken_bits);

  const int blocks_per_expert = inter / WARPS_PER_BLOCK;
  const int slot = blockIdx.x / blocks_per_expert;
  if (blockIdx.x == 0 && threadIdx.x < top_k) {
    idx_out[threadIdx.x] = s_idx[threadIdx.x];
    w_out[threadIdx.x] = s_w[threadIdx.x];
  }
  const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
  const int row = (blockIdx.x % blocks_per_expert) * WARPS_PER_BLOCK + warp;  // 0..inter-1
  const size_t expert = static_cast<size_t>(min(max(s_idx[slot], 0), n_exp - 1));
  const uint16_t* w_gate = gate_up + (expert * 2 * inter + row) * hidden;
  const uint16_t* w_up = gate_up + (expert * 2 * inter + inter + row) * hidden;
  float g = warp_dot(w_gate, s_x, hidden, lane);
  float u = warp_dot(w_up, s_x, hidden, lane);
  if (lane == 0) {
    g = round_bf(g);
    u = round_bf(u);
    float a = round_bf(g / (1.f + expf(-g)));  // silu
    h_out[slot * inter + row] = f2bf(a * u);
  }
}

// grid: hidden / WARPS_PER_BLOCK blocks; dynamic shared: top_k * inter floats
__global__ void __launch_bounds__(THREADS)
down_sum(const uint16_t* __restrict__ h, const uint16_t* __restrict__ down,  // [E, H, I]
         const int* __restrict__ idx, const float* __restrict__ w,
         uint16_t* __restrict__ out, int hidden, int inter, int top_k, int n_exp) {
  extern __shared__ float s_h[];
  for (int i = threadIdx.x; i < top_k * inter; i += THREADS) s_h[i] = bf2f(h[i]);
  __syncthreads();
  const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
  const int r = blockIdx.x * WARPS_PER_BLOCK + warp;
  float acc = 0.f;
  for (int s = 0; s < top_k; ++s) {
    const size_t e = static_cast<size_t>(min(max(idx[s], 0), n_exp - 1));  // never out of range
    const uint16_t* row = down + (e * hidden + r) * inter;
    float d = warp_dot(row, s_h + s * inter, inter, lane);
    float c = round_bf(round_bf(d) * w[s]);
    acc = round_bf(acc + c);
  }
  if (lane == 0) out[r] = f2bf(acc);
}

}  // namespace

// x [1, H] bf16, router_logits [1, E] bf16, gate_up [E, 2I, H], down [E, H, I]
torch::Tensor moe_decode(torch::Tensor x, torch::Tensor router_logits, torch::Tensor gate_up,
                         torch::Tensor down, int64_t top_k, bool norm_topk) {
  TORCH_CHECK(x.is_cuda() && router_logits.is_cuda() && gate_up.is_cuda() && down.is_cuda(),
              "moe_decode: GPU tensors only");
  for (auto* t : {&x, &router_logits, &gate_up, &down}) {
    TORCH_CHECK(t->scalar_type() == at::kBFloat16, "moe_decode: bfloat16 only");
    TORCH_CHECK(t->is_contiguous(), "moe_decode: contiguous tensors only");
    TORCH_CHECK(t->device() == x.device(), "moe_decode: all tensors on one device");
  }
  TORCH_CHECK(gate_up.dim() == 3 && down.dim() == 3, "moe_decode: 3-D expert weights");
  const int64_t n_exp = gate_up.size(0), inter = gate_up.size(1) / 2, hidden = gate_up.size(2);
  TORCH_CHECK(gate_up.size(1) == 2 * inter, "moe_decode: gate_up rows must be even");
  TORCH_CHECK(down.size(0) == n_exp && down.size(1) == hidden && down.size(2) == inter,
              "moe_decode: down_proj shape must be [E, H, I]");
  TORCH_CHECK(x.numel() == hidden && router_logits.numel() == n_exp,
              "moe_decode: one token: x [1, H], router_logits [1, E]");
  TORCH_CHECK(n_exp >= 1 && n_exp <= MAX_EXPERTS, "moe_decode: at most 1024 experts");
  TORCH_CHECK(top_k >= 1 && top_k <= MAX_TOPK && top_k <= n_exp, "moe_decode: 1 <= top_k <= 32");
  TORCH_CHECK(hidden > 0 && inter > 0, "moe_decode: empty expert weights");
  TORCH_CHECK(hidden % (WARP * 8) == 0 && inter % (WARP * 8) == 0,
              "moe_decode: hidden and intermediate sizes must be multiples of 256");
  TORCH_CHECK(top_k * inter * sizeof(float) <= 48 * 1024 && hidden * sizeof(float) <= 48 * 1024,
              "moe_decode: shared memory limit");
  // 16-byte vector loads from the expert weights
  TORCH_CHECK(reinterpret_cast<uintptr_t>(gate_up.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(down.data_ptr()) % 16 == 0,
              "moe_decode: expert weights must be 16-byte aligned");
  const c10::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(x.device());

  auto opts = x.options();
  auto h = torch::empty({top_k, inter}, opts);
  auto idx = torch::empty({top_k}, opts.dtype(at::kInt));
  auto w = torch::empty({top_k}, opts.dtype(at::kFloat));
  auto out = torch::empty({1, hidden}, opts);
  auto stream = at::hip::getCurrentHIPStream();

  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* lp = reinterpret_cast<const uint16_t*>(router_logits.data_ptr());
  const auto* gup = reinterpret_cast<const uint16_t*>(gate_up.data_ptr());
  const auto* dp = reinterpret_cast<const uint16_t*>(down.data_ptr());
  auto* hp = reinterpret_cast<uint16_t*>(h.data_ptr());
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());

  hipLaunchKernelGGL(route_gate_up, dim3(top_k * (inter / WARPS_PER_BLOCK)), dim3(THREADS),
                     hidden * sizeof(float), stream, xp, lp, gup, hp, idx.data_ptr<int>(),
                     w.data_ptr<float>(), static_cast<int>(hidden), static_cast<int>(inter),
                     static_cast<int>(n_exp), static_cast<int>(top_k), norm_topk ? 1 : 0);
  C10_HIP_KERNEL_LAUNCH_CHECK();
  hipLaunchKernelGGL(down_sum, dim3(hidden / WARPS_PER_BLOCK), dim3(THREADS),
                     top_k * inter * sizeof(float), stream, hp, dp, idx.data_ptr<int>(),
                     w.data_ptr<float>(), op, static_cast<int>(hidden), static_cast<int>(inter),
                     static_cast<int>(top_k), static_cast<int>(n_exp));
  C10_HIP_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_decode", &moe_decode, "Fused Qwen4 MoE decode step (one token)");
}
