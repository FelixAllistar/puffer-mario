#!/bin/bash
# Build the Mario trainer: ./build.sh [OUT=puffer] [--cu] [--debug]
#   default   CPU simulator (OpenMP), CUDA trainer. This is what every reported run used.
#   --cu      CUDA simulator instead (no start-state archive; experimental)
# Needs ./setup.sh first (it generates the recompiled game from your ROM).
set -euo pipefail
cd "$(dirname "$0")"
OUT=puffer
USE_GPU_ENV=0
DEBUG=0
for arg in "$@"; do
    case $arg in
        --cu) USE_GPU_ENV=1 ;;
        --debug) DEBUG=1 ;;
        -*) echo "build.sh: unknown argument '$arg'" >&2; exit 1 ;;
        *) OUT=$arg ;;
    esac
done
[ -f build/mario_sim/runtime/sources.mk ] || { echo "build.sh: run ./setup.sh first" >&2; exit 1; }

RAYLIB=raylib-5.5_linux_amd64
if [ ! -d $RAYLIB ]; then
    echo "Downloading $RAYLIB..."
    curl -sL "https://github.com/raysan5/raylib/releases/download/5.5/$RAYLIB.tar.gz" | tar xz
fi

if [ "$USE_GPU_ENV" = 1 ]; then
    make -f ocean/mario_sim/runtime.mk -j"$(nproc)" cpu gpu
    ENV_HEADER=ocean/mario_sim/mario_sim.cu
else
    make -f ocean/mario_sim/runtime.mk -j"$(nproc)" cpu
    ENV_HEADER=ocean/mario_sim/mario_sim.h
fi

CUDA_HOME=${CUDA_HOME:-${CUDA_PATH:-}}
if [ -z "$CUDA_HOME" ]; then
    if command -v nvcc >/dev/null; then CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
    elif [ -x /usr/local/cuda/bin/nvcc ]; then CUDA_HOME=/usr/local/cuda
    else echo "build.sh: CUDA toolkit not found; set CUDA_HOME" >&2; exit 1
    fi
fi
# NCCL from the system or from the nvidia-nccl wheel in the active Python environment.
NCCL_IFLAG=""; NCCL_LFLAG=""
for d in /usr/include "$CUDA_HOME/include" "${VIRTUAL_ENV:-/nonexistent}"/lib/python*/site-packages/nvidia/nccl/include \
    /usr/local/lib/python3*/dist-packages/nvidia/nccl/include "$HOME"/.local/lib/python3*/site-packages/nvidia/nccl/include; do
    [ -f "$d/nccl.h" ] && { NCCL_IFLAG="-I$d"; break; }
done
for d in /usr/lib/x86_64-linux-gnu "$CUDA_HOME/lib64" "${VIRTUAL_ENV:-/nonexistent}"/lib/python*/site-packages/nvidia/nccl/lib \
    /usr/local/lib/python3*/dist-packages/nvidia/nccl/lib "$HOME"/.local/lib/python3*/site-packages/nvidia/nccl/lib; do
    if [ -f "$d/libnccl.so" ]; then NCCL_LFLAG="-L$d -Xlinker=-rpath=$d"; break; fi
    if [ -f "$d/libnccl.so.2" ]; then   # the pip wheel ships only libnccl.so.2: link it through a symlink in build/
        mkdir -p build/nccl && ln -sf "$d/libnccl.so.2" build/nccl/libnccl.so
        NCCL_LFLAG="-Lbuild/nccl -Xlinker=-rpath=$d"; break
    fi
done
[ -n "$NCCL_IFLAG" ] || { echo "build.sh: nccl.h not found (install libnccl-dev or pip install nvidia-nccl-cu12)" >&2; exit 1; }

NVCC="$CUDA_HOME/bin/nvcc"
command -v ccache >/dev/null && NVCC="ccache $NVCC"
if [ "$DEBUG" = 1 ]; then NVCC_OPT=(-O0 -g); else NVCC_OPT=(-O2 --threads 0); fi
ARCH=${NVCC_ARCH:-native}

OMP_LIB="-lomp5"
if ! ldconfig -p 2>/dev/null | grep -q "libomp5\.so"; then
    OMP_SO=$(ldconfig -p 2>/dev/null | awk '/libomp\.so\.5/{print $NF; exit}')
    if [ -n "$OMP_SO" ]; then OMP_LIB="-Xlinker=$OMP_SO"; else OMP_LIB="-lgomp"; fi
fi

echo "Compiling $ENV_HEADER -> $OUT..."
$NVCC "${NVCC_OPT[@]}" -arch="$ARCH" -std=c++17 \
    -I. -Isrc -Iocean/mario_sim -I$RAYLIB/include \
    -I"$CUDA_HOME/include" -I"$CUDA_HOME/include/cccl" $NCCL_IFLAG \
    -DENV_HEADER=\"$ENV_HEADER\" -DENV_NAME=mario_sim -DPUFFER_ENV_NAME=\"mario_sim\" -DPUFFER_MARIO_SIM \
    -DPUFFERLIB_BUILD_MAIN -Xcompiler=-DPLATFORM_DESKTOP -Xcompiler=-fopenmp \
    -Xcompiler=-Wno-narrowing -Xcompiler=-Wno-unreachable-code \
    --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128 \
    src/pufferl.cu \
    $RAYLIB/lib/libraylib.a build/mario_sim/runtime/logic_cpu.a \
    -L"$CUDA_HOME/lib64" $NCCL_LFLAG -L"$CUDA_HOME/lib64/stubs" -lcuda \
    -lcudart -lnccl -lnvidia-ml -lcublas -lcusolver -lcurand \
    -lm -Xlinker=-lpthread $OMP_LIB -Xlinker=--allow-shlib-undefined -lGL \
    -o "$OUT"
echo "Built: ./$OUT"
