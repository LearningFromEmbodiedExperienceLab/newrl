#!/bin/sh
# Linux x86-64. Keep the CUDA 12 compiler and its kernel cache local to this run.
set -eu
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-${XDG_CACHE_HOME:-$HOME/.cache}/warp}/cu12"
exec uv run --inexact --extra optix --with 'https://github.com/NVIDIA/warp/releases/download/v1.19.0/warp_lang-1.19.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl' python "$@"
