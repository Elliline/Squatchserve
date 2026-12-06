#!/bin/sh
# Rebuild the checked-in SPIR-V modules from kernels.comp (needs glslc).
# Run from anywhere; keep the kernel list in step with build.rs.
set -e
cd "$(dirname "$0")"
mkdir -p prebuilt
for k in $(sed -n '/^pub const KERNELS/,/^];/p' ../build.rs | grep -o '"[a-z0-9_]*"' | tr -d '"'); do
    glslc -fshader-stage=compute --target-env=vulkan1.3 -O "-DKERNEL_$k" -o "prebuilt/$k.spv" kernels.comp
done
echo "refreshed $(ls prebuilt | wc -l) modules"
