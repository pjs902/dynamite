#!/usr/bin/env bash
# Build native C++20/OpenMP/MKL NNLS engines (`libmf_nnls.so` and `libqp_gram.so`)
# beside `dynamite/_mf_nnls.py` and `dynamite/_qp_gram.py`.
#
# Recommended runtime environment on shared AMD EPYC Zen 4 nodes:
#   unset OMP_PROC_BIND OMP_PLACES KMP_AFFINITY
#   export GOMP_SPINCOUNT=0
#   export MKL_THREADING_LAYER=GNU
#   export MKL_ENABLE_INSTRUCTIONS=AVX512_E4
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DYN="$ROOT/dynamite"
CXX="${CXX:-g++}"
MKL_INC="${MKL_INC:-/opt/intel/oneapi/mkl/latest/include}"
MKL_LIB="${MKL_LIB:-}"

if [ -z "$MKL_LIB" ]; then
    PY_BIN="$(command -v python3 || command -v python || true)"
    if [ -n "$PY_BIN" ]; then
        CAND="$(dirname "$(dirname "$PY_BIN")")/lib"
        if [ -f "$CAND/libmkl_rt.so" ] || [ -f "$CAND/libmkl_rt.dylib" ]; then
            MKL_LIB="$CAND"
        fi
    fi
fi

ARCH_FLAGS=()
if [ "$(uname -s)" = "Linux" ] && grep -q avx512f /proc/cpuinfo 2>/dev/null; then
    ARCH_FLAGS=(-march=x86-64-v4 -mavx512f -mavx512dq -mavx512vl -mavx512bw -mfma)
elif [ "$(uname -s)" = "Linux" ]; then
    ARCH_FLAGS=(-march=native)
fi

OMP_FLAGS=(-fopenmp)
if [ "$(uname -s)" = "Darwin" ]; then
    OMP_FLAGS=()
fi

MKL_FLAGS=()
if [ -n "$MKL_LIB" ] && [ -d "$MKL_INC" ]; then
    MKL_FLAGS=(-DUSE_MKL -I"$MKL_INC" -L"$MKL_LIB" -Wl,-rpath,"$MKL_LIB" -lmkl_rt)
    echo "Building with Intel MKL ($MKL_INC, $MKL_LIB)"
else
    echo "Building portable fallback (no MKL headers/lib detected)"
fi

for name in mf_nnls qp_gram; do
    echo "Compiling $DYN/lib${name}.so ..."
    "$CXX" -O3 -std=c++20 -shared -fPIC \
        ${ARCH_FLAGS[@]+"${ARCH_FLAGS[@]}"} \
        ${OMP_FLAGS[@]+"${OMP_FLAGS[@]}"} \
        "$DYN/_${name}.cpp" \
        ${MKL_FLAGS[@]+"${MKL_FLAGS[@]}"} -lm \
        -o "$DYN/lib${name}.so"
done
echo "Done: $DYN/libmf_nnls.so and $DYN/libqp_gram.so"
