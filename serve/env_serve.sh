# Source in every new shell before serving: source serve/env_serve.sh
source /tmp/rlgr-serve/venv/bin/activate
export UV_CACHE_DIR=/tmp/uv-cache
export CU=$(python -c "import nvidia, os; print(os.path.join(nvidia.__path__[0], 'cu13'))")
export CUDA_HOME=$CU PATH=$CU/bin:$PATH
# DeepGEMM is only used for FP8 GEMMs; its JIT setup also requires nvcc >= 12.9 and the bf16 model does not need it
export SGLANG_DEEPGEMM_PDL=0 SGLANG_ENABLE_JIT_DEEPGEMM=0
