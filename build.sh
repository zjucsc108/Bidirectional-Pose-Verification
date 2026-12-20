#!/usr/bin/env bash
# Build the CPU solver locally from the pinned headers. No network access.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
eigen="${EIGEN3_INCLUDE_DIR:-/usr/include/eigen3}"
if [[ ! -f "$eigen/Eigen/Dense" || ! -f "$eigen/unsupported/Eigen/MatrixFunctions" ]]; then
    echo "Set EIGEN3_INCLUDE_DIR to an Eigen 3.4 directory with Eigen/ and unsupported/." >&2
    exit 1
fi
upstream="$root/third_party/fricp"
mkdir -p "$root/build"
work="$(mktemp -d "$root/build/compile.XXXXXXXX")"
trap 'rm -rf -- "$work"' EXIT

# Upstream mixes <eigen/Eigen/...> and <Eigen/...> in different headers.
ln -s "$(cd "$eigen" && pwd)" "$work/eigen"
"${PYTHON:-python3}" -B "$root/cpp/spatial_gate.py" "$upstream/FRICP.h" "$work/BPV.h"
"${CXX:-g++}" -O3 -DNDEBUG -std=c++14 -fopenmp -fPIC -shared \
    -I"$work" -I"$upstream" -I"$upstream/include" -I"$eigen" \
    "$root/cpp/registration.cpp" -o "$work/fast.so"
mv -f "$work/fast.so" "$root/build/fast.so"
echo "Built build/fast.so"
