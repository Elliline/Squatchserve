#!/bin/sh
# Rebuild the checked-in code object(s) used when hipcc isn't installed.
#   kernels/refresh-prebuilt.sh [arch ...]     (default: gfx1151)
set -e
cd "$(dirname "$0")"
mkdir -p prebuilt
for arch in ${@:-gfx1151}; do
    hipcc --genco -O3 --offload-arch="$arch" -o "prebuilt/kernels.$arch.hsaco" kernels.hip
    echo "prebuilt/kernels.$arch.hsaco"
done
