// Measures this GPU's real memory bandwidth (not the spec sheet).
//
//   swiftc -O tools/bandwidth.swift -o /tmp/bandwidth && /tmp/bandwidth
//
// Two tests over buffers much bigger than the caches:
//   copy: read N bytes and write N bytes (counted as 2N moved)
//   read: read N bytes and sum them (only a tiny result is written), which is
//         what decoding's matrix-vector kernels do with the weights
import Metal
import Foundation

let src = """
#include <metal_stdlib>
using namespace metal;
kernel void copy4(device const uint4* a [[buffer(0)]], device uint4* b [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) { b[i] = a[i]; }
kernel void read4(device const uint4* a [[buffer(0)]], device uint* out [[buffer(1)]],
                  constant uint& n [[buffer(2)]],
                  uint i [[thread_position_in_grid]], uint g [[threads_per_grid]]) {
    uint4 s = 0;
    for (uint j = i; j < n; j += g) s ^= a[j];
    if ((s.x ^ s.y ^ s.z ^ s.w) == 0x9e3779b9u) out[0] = 1;  // keeps the loads
}
"""

let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(source: src, options: nil)
let q = dev.makeCommandQueue()!
func pipe(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
let copy = pipe("copy4"), read = pipe("read4")

let bytes = 4 << 30  // 4 GiB
let a = dev.makeBuffer(length: bytes, options: .storageModeShared)!
let b = dev.makeBuffer(length: bytes, options: .storageModeShared)!
memset(a.contents(), 1, bytes); memset(b.contents(), 2, bytes)
let out = dev.makeBuffer(length: 16, options: .storageModeShared)!
let n = UInt32(bytes / 16)

func time(_ body: (MTLComputeCommandEncoder) -> Void) -> Double {
    let cb = q.makeCommandBuffer()!
    let e = cb.makeComputeCommandEncoder()!
    body(e); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return cb.gpuEndTime - cb.gpuStartTime
}

print("device: \(dev.name)")
var best = (0.0, 0.0)
for _ in 0..<8 {
    let tc = time { e in
        e.setComputePipelineState(copy); e.setBuffer(a, offset: 0, index: 0); e.setBuffer(b, offset: 0, index: 1)
        e.dispatchThreads(MTLSize(width: Int(n), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    var nn = n
    let tr = time { e in
        e.setComputePipelineState(read); e.setBuffer(a, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 1)
        e.setBytes(&nn, length: 4, index: 2)
        e.dispatchThreads(MTLSize(width: 40 * 1024 * 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
    }
    best.0 = max(best.0, 2.0 * Double(bytes) / tc / 1e9)
    best.1 = max(best.1, Double(bytes) / tr / 1e9)
}
print(String(format: "copy: %.0f GB/s (read + write)", best.0))
print(String(format: "read: %.0f GB/s", best.1))
