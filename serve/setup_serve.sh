#!/usr/bin/env bash
# Serving environment for SGLang >= 1.0.0 beam search, separate from the training venv. Lives in /tmp, so rerun it on
# every new pod. Needs a driver >= 580 (RTX PRO 6000 pods). Usage: bash serve/setup_serve.sh
set -euo pipefail
cd "$(dirname "$0")/.."
V=/tmp/rlgr-serve/venv
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
[ "${drv%%.*}" -ge 580 ] || { echo "driver $drv < 580: this pod cannot run the CUDA 13 build"; exit 1; }
export UV_CACHE_DIR=/tmp/uv-cache
[ -x $V/bin/python ] || uv venv $V -p 3.12
source $V/bin/activate
# FlashInfer compiles its attention kernels at first start and needs nvcc >= 12.9; the image's nvcc is older, so a
# CUDA 13.0 toolchain matching torch's cu130 build is installed from wheels.
uv pip install "sglang==1.0.0.*" pandas \
  "nvidia-cuda-nvcc==13.0.*" "nvidia-cuda-crt==13.0.*" "nvidia-nvvm==13.0.*" "nvidia-cuda-runtime==13.0.*"
CU=$(python -c "import nvidia, os; print(os.path.join(nvidia.__path__[0], 'cu13'))")
[ -e $CU/lib64 ] || ln -s lib $CU/lib64
ln -sf libcudart.so.13 $CU/lib/libcudart.so  # the wheel ships only the versioned library; the linker needs this name
source serve/env_serve.sh
printf '__global__ void k(float* x){ x[threadIdx.x] *= 2; }\nint main(){ float* d; cudaMalloc(&d, 128); k<<<1,32>>>(d); return cudaDeviceSynchronize(); }\n' > /tmp/rlgr-serve/t.cu
nvcc -arch=sm_120a /tmp/rlgr-serve/t.cu -o /tmp/rlgr-serve/t -L$CU/lib && /tmp/rlgr-serve/t && echo "nvcc OK"
python -c "import sglang, torch; print('sglang', sglang.__version__, 'torch', torch.__version__, torch.cuda.get_device_name())"
mkdir -p results/serve
{ pip list 2>/dev/null | grep -iE "^(sglang|torch|flashinfer|nvidia-cuda-nvcc) "; nvidia-smi -L; echo "driver $drv"; } > results/serve/serve_env.txt
