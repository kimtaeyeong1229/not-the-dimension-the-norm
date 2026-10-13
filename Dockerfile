# Subspace container, based on the official vLLM image.
#
# The base image already provides mutually consistent versions of CUDA + PyTorch + vLLM (0.8.5) + Ray,
# so torch/vllm/ray/numpy/transformers are not reinstalled.
# (This avoids the version conflicts that came with installing them via pip directly.)
#
# Why vLLM 0.8.5 is pinned: the worker extension relies on worker_extension_cls
# (vLLM 0.8.3+) and on the internal structure of self.model_runner.model. The V1 engine
# refactor in 0.9-0.11 changes this structure, so 0.8.x is used.
# Runs on RTX 3090 (CUDA 12.x driver).
FROM vllm/vllm-openai:v0.8.5

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    VLLM_NO_USAGE_STATS=1 \
    PYTHONPATH=/workspace

WORKDIR /workspace

# Install only app-specific deps missing from the base image (excluding torch/vllm/ray/numpy/transformers).
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# The code assumes the V0 engine structure (self.model_runner.model). vLLM 0.8.5 defaults to
# the V1 engine, so V0 is forced. (This also avoids the V1 find_unimplemented_methods bug.)
ENV VLLM_USE_V1=0

# Code/data are mounted at run time with `-v $(pwd):/workspace` (no COPY, to allow live editing).
# Clear the official image's ENTRYPOINT (OpenAI API server) to use it as a general runtime.
ENTRYPOINT []
CMD ["/bin/bash"]
