// Checks a GPU exp against the host expf over every float32 x <= 0 (about
// 1.1 billion inputs, ~1 minute). Run: swiftc -O exp_check.swift -o exp_check && ./exp_check
// The kernel source below is a copy of exp_exact from src/kernels.metal.

import Metal
import Foundation
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)
constant float EXP_LH = 0.0108184814453125f, EXP_LM = 1.1943250683543738e-05f, EXP_LL = 2.5310171168115014e-13f;
constant float EXP_T[128] = {0x1.0000000000000p+0f, 0x0.0p+0f, 0x1.02c9a40000000p+0f, -0x1.887fa00000000p-28f, 0x1.059b0e0000000p+0f, -0x1.9d4f520000000p-25f, 0x1.0874520000000p+0f, -0x1.e2990e0000000p-26f, 0x1.0b55860000000p+0f, 0x1.9f31220000000p-25f, 0x1.0e3ec40000000p+0f, -0x1.a585cc0000000p-25f, 0x1.11301e0000000p+0f, -0x1.fdb4960000000p-25f, 0x1.1429aa0000000p+0f, 0x1.d525bc0000000p-25f, 0x1.172b840000000p+0f, -0x1.c157420000000p-27f, 0x1.1a35be0000000p+0f, 0x1.6df96e0000000p-25f, 0x1.1d48740000000p+0f, -0x1.d2e8ca0000000p-25f, 0x1.2063b80000000p+0f, 0x1.0c519a0000000p-25f, 0x1.2387a60000000p+0f, 0x1.ceac480000000p-25f, 0x1.26b4560000000p+0f, 0x1.789f380000000p-26f, 0x1.29e9e00000000p+0f, -0x1.5c04240000000p-25f, 0x1.2d285a0000000p+0f, 0x1.b900c20000000p-26f, 0x1.306fe00000000p+0f, 0x1.4636e20000000p-25f, 0x1.33c08c0000000p+0f, -0x1.b37d200000000p-25f, 0x1.371a740000000p+0f, -0x1.18aac60000000p-25f, 0x1.3a7db40000000p+0f, -0x1.634c020000000p-25f, 0x1.3dea640000000p+0f, 0x1.8246840000000p-25f, 0x1.4160a20000000p+0f, 0x1.f72e2a0000000p-28f, 0x1.44e0860000000p+0f, 0x1.8624b40000000p-30f, 0x1.486a2c0000000p+0f, -0x1.47d8660000000p-25f, 0x1.4bfdae0000000p+0f, -0x1.593abc0000000p-25f, 0x1.4f9b280000000p+0f, -0x1.2c5a6c0000000p-25f, 0x1.5342b60000000p+0f, -0x1.2c56100000000p-25f, 0x1.56f4740000000p+0f, -0x1.295b040000000p-25f, 0x1.5ab07e0000000p+0f, -0x1.5bd5ec0000000p-27f, 0x1.5e76f20000000p+0f, -0x1.4a5bd60000000p-25f, 0x1.6247ec0000000p+0f, -0x1.f8b5500000000p-25f, 0x1.6623880000000p+0f, 0x1.2a91120000000p-27f, 0x1.6a09e60000000p+0f, 0x1.9fcef40000000p-26f, 0x1.6dfb240000000p+0f, -0x1.cd72e80000000p-27f, 0x1.71f75e0000000p+0f, 0x1.1d8bee0000000p-25f, 0x1.75feb60000000p+0f, -0x1.37b3060000000p-25f, 0x1.7a11480000000p+0f, -0x1.829fd00000000p-25f, 0x1.7e2f340000000p+0f, -0x1.2616340000000p-25f, 0x1.82589a0000000p+0f, -0x1.accc7c0000000p-26f, 0x1.868d9a0000000p+0f, -0x1.2edb440000000p-26f, 0x1.8ace540000000p+0f, 0x1.15506e0000000p-27f, 0x1.8f1aea0000000p+0f, -0x1.baa2320000000p-26f, 0x1.93737c0000000p+0f, -0x1.e647440000000p-25f, 0x1.97d82a0000000p+0f, -0x1.0d8d840000000p-31f, 0x1.9c49180000000p+0f, 0x1.51f8480000000p-27f, 0x1.a0c6680000000p+0f, -0x1.2886a60000000p-26f, 0x1.a5503c0000000p+0f, -0x1.b83b540000000p-25f, 0x1.a9e6b60000000p+0f, -0x1.50c0480000000p-25f, 0x1.ae89fa0000000p+0f, -0x1.a94b140000000p-26f, 0x1.b33a2c0000000p+0f, -0x1.ec3a820000000p-26f, 0x1.b7f7700000000p+0f, -0x1.a094380000000p-25f, 0x1.bcc1ea0000000p+0f, -0x1.f687c60000000p-25f, 0x1.c199be0000000p+0f, -0x1.3d56b20000000p-27f, 0x1.c67f120000000p+0f, 0x1.cafa2a0000000p-25f, 0x1.cb720e0000000p+0f, -0x1.8837cc0000000p-27f, 0x1.d072d40000000p+0f, 0x1.40f1300000000p-25f, 0x1.d5818e0000000p+0f, -0x1.822dbc0000000p-27f, 0x1.da9e600000000p+0f, 0x1.ed99420000000p-27f, 0x1.dfc9740000000p+0f, -0x1.908c940000000p-25f, 0x1.e502ee0000000p+0f, 0x1.e2cffe0000000p-26f, 0x1.ea4afa0000000p+0f, 0x1.52486c0000000p-27f, 0x1.efa1be0000000p+0f, 0x1.cc2b440000000p-25f, 0x1.f507660000000p+0f, -0x1.246eb00000000p-26f, 0x1.fa7c180000000p+0f, 0x1.9e90d80000000p-28f};

// exp(x) as the host's expf gives it (x <= 0): float-float evaluation, one
// final rounding. x = (64m + j)·ln2/64 + r, exp(x) = 2^m · 2^(j/64) · e^r.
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
kernel void e(device float* out [[buffer(0)]], constant uint& base [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    float x = as_type<float>(base + gid);
    out[gid] = exp_exact(x);
}
kernel void d(device float* out [[buffer(0)]], device const float* a [[buffer(1)]], device const float* b [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    out[gid] = a[gid] / b[gid];
}
"""
let opts = MTLCompileOptions(); opts.fastMathEnabled = false
let lib = try! dev.makeLibrary(source: src, options: opts)
let pe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "e")!)
let pd = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "d")!)
let q = dev.makeCommandQueue()!
let chunk = 1 << 24
let out = dev.makeBuffer(length: chunk * 4, options: .storageModeShared)!
// x from -1e-6 (bits 0xB586_37BD) down to -104 (0xC2D0_0000)
var base: UInt32 = 0x8000_0000
let end: UInt32 = 0xC2E0_0000
var bad = 0, n = 0, shown = 0
var tiny = 0, mid = 0, low = 0
while base < end {
    let cnt = Int(min(UInt32(chunk), end - base))
    let cb = q.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pe); enc.setBuffer(out, offset: 0, index: 0)
    var b = base; enc.setBytes(&b, length: 4, index: 1)
    enc.dispatchThreads(MTLSize(width: cnt, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    let p = out.contents().bindMemory(to: Float.self, capacity: cnt)
    for i in 0..<cnt {
        let x = Float(bitPattern: base + UInt32(i))
        let h = Foundation.exp(x)
        if h.bitPattern != p[i].bitPattern { bad += 1; if x > -1e-6 { tiny += 1 } else if x > -87.33 { mid += 1 } else { low += 1 }; if x <= -1e-6 && x > -87.33 && shown < 8 { shown += 1; print("exp x=\(x) host=\(h) gpu=\(p[i])") } }
    }
    n += cnt; base += UInt32(cnt)
}
print("exp: \(n) inputs, \(bad) differ: |x|<1e-6 \(tiny), normal \(mid), x<-87.33 \(low)")
// division: random pairs
let m = 1 << 22
let a = dev.makeBuffer(length: m * 4, options: .storageModeShared)!, bb = dev.makeBuffer(length: m * 4, options: .storageModeShared)!
let pa = a.contents().bindMemory(to: Float.self, capacity: m), pb = bb.contents().bindMemory(to: Float.self, capacity: m)
for i in 0..<m { pa[i] = Float.random(in: 0...1) * Float.random(in: 0...1); pb[i] = Float.random(in: 1...256) }
let cb = q.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
enc.setComputePipelineState(pd); enc.setBuffer(out, offset: 0, index: 0); enc.setBuffer(a, offset: 0, index: 1); enc.setBuffer(bb, offset: 0, index: 2)
enc.dispatchThreads(MTLSize(width: m, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
let p = out.contents().bindMemory(to: Float.self, capacity: m)
var dbad = 0
for i in 0..<m { if (pa[i] / pb[i]).bitPattern != p[i].bitPattern { dbad += 1 } }
print("divide: \(m) pairs, \(dbad) differ")
