#!/bin/bash
# Rebuild the pinned NVIDIA sources locally. No PyTorch wrapper or model files.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
src="${1:-$root/build/kimodo}"
shim="${2:-$root/build/sse2neon}"
py="${PYTHON:-$root/.venv/bin/python}"
mkdir -p "$root/build"
checkout() {
    if [ ! -e "$1" ]; then
        git clone --filter=blob:none --no-checkout "https://github.com/$2.git" "$1"
        git -C "$1" checkout --detach "$3"
    fi
    test "$(git -C "$1" rev-parse HEAD)" = "$3"
    git -C "$1" diff --exit-code HEAD >/dev/null
}
checkout "$src" nv-tlabs/kimodo e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954
checkout "$shim" DLTcollab/sse2neon 3cf69760cc6fdc45a5d70f0d42a8f079489f9867
tmp="$(mktemp -d "$root/build/arm.XXXXXX")"
cp -R "$src/MotionCorrection/src/cpp" "$tmp/"
cd "$tmp/cpp"
sed -i '' 's|<immintrin.h>|<sse2neon.h>|' Math/SIMD.h
cat > compat.h <<'CPP'
#include <cstdlib>
#include <sse2neon.h>
// AVX permute selects a lane using the low two bits of each index.
inline __m128 _mm_permutevar_ps(__m128 v, __m128i idx) {
    float a[4]; int32_t i[4];
    vst1q_f32(a, v);
    vst1q_s32(i, vreinterpretq_s32_s64(idx));
    return _mm_setr_ps(a[i[0]&3], a[i[1]&3], a[i[2]&3], a[i[3]&3]);
}
CPP
eigen="${EIGEN_INCLUDE:-/opt/homebrew/include/eigen3}"
test -f "$eigen/Eigen/Core" || { echo "Set EIGEN_INCLUDE to Eigen headers"; exit 1; }
suffix="$("$py" -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')"
clang++ -O3 -std=c++17 -DNDEBUG -DFORCE_INLINE=inline -include compat.h -DEIGEN_MPL2_ONLY -fvisibility=hidden -bundle -undefined dynamic_lookup \
    -I. -I"$shim" -I"$eigen" $("$py" -m pybind11 --includes) Math/*.cpp AnimProcessing/*.cpp BindingsPython.cpp \
    -o "$root/kimodo_mlx/_motion_correction$suffix"
