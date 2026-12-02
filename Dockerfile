# Ternary-Bonsai-2.5-27B-GGUF / GPUWorks NVIDIA runner
# Builds a callable-engine image around the PrismML llama.cpp fork (CUDA).
#
# Default: CUDA 12.8 runtime, needed for Blackwell (B200 / RTX PRO 6000 / RTX 5090).
# Older drivers: build with --build-arg CUDA_BASE=12.4.1-runtime-ubuntu22.04 --build-arg CUDA_ASSET=12.4

ARG CUDA_BASE=12.8.1-runtime-ubuntu22.04
FROM nvidia/cuda:${CUDA_BASE}

ARG LLAMA_RELEASE=prism-b12220-41c86f7
ARG CUDA_ASSET=12.8

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Prebuilt fork binary: contains PTQ1_0 / PQ2_0 kernels and the MTP draft head.
# CUDA libs come from the base image; only ggml/llama .so files live in the archive.
RUN mkdir -p /opt/llama/bin \
 && curl -fsSL "https://github.com/PrismML-Eng/llama.cpp/releases/download/${LLAMA_RELEASE}/llama-${LLAMA_RELEASE}-bin-linux-cuda-${CUDA_ASSET}-x64.tar.gz" \
    | tar -xz -C /opt/llama/bin --strip-components=1 \
 && chmod +x /opt/llama/bin/llama-server

ENV PATH="/opt/llama/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/llama/bin:${LD_LIBRARY_PATH}"

# Optional helper for local smoke tests. GPUWorks uses its own manual_command,
# so no ENTRYPOINT is set here.
COPY start-bonsai.sh /usr/local/bin/start-bonsai.sh
RUN chmod +x /usr/local/bin/start-bonsai.sh

WORKDIR /model
