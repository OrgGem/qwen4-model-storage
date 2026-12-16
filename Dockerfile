# syntax=docker/dockerfile:1.7

ARG CUDA_VERSION=12.6.3
ARG UBUNTU_VERSION=22.04
ARG LLAMA_CPP_REPO=https://github.com/ggml-org/llama.cpp.git
ARG LLAMA_CPP_REF=88405c1af
# Default 2 parallel jobs so building on g4dn.xlarge (4 vCPU / 16 GiB RAM) does not OOM.
# Override with --build-arg BUILD_JOBS=8 when building on a larger CI/build host.
ARG BUILD_JOBS=2

# ==============================================================================
# Stage 1: Build llama-server for AWS g4dn.xlarge (NVIDIA T4 sm_75 + Xeon AVX-512)
# ==============================================================================
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG LLAMA_CPP_REPO
ARG LLAMA_CPP_REF
ARG BUILD_JOBS
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git ca-certificates libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git init llama.cpp \
    && cd llama.cpp \
    && git remote add origin "${LLAMA_CPP_REPO}" \
    && git fetch --depth 1 origin "${LLAMA_CPP_REF}" \
    && git checkout --detach FETCH_HEAD

# Link against CUDA driver stubs during Docker build (host driver is injected at runtime)
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && cmake -S /src/llama.cpp -B /src/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=75 \
        -DGGML_CUDA_FA_ALL_QUANTS=ON \
        -DGGML_BACKEND_DL=ON \
        -DGGML_CPU_ALL_VARIANTS=ON \
        -DGGML_NATIVE=OFF \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=ON \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
        -DCMAKE_SHARED_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs" \
    && LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
       cmake --build /src/build --target llama-server llama-fit-params -j"${BUILD_JOBS}"

RUN mkdir -p /out/bin \
    && cp /src/build/bin/llama-server /src/build/bin/llama-fit-params /out/bin/ \
    && cp -a /src/build/bin/*.so* /out/bin/

# ==============================================================================
# Stage 2: Minimal CUDA runtime + Python 3 stdlib (Jev Decision Studio)
# ==============================================================================
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/app/bin:${PATH}" \
    LD_LIBRARY_PATH="/app/bin:${LD_LIBRARY_PATH}" \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libcurl4 ca-certificates curl python3 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 -s /bin/bash appuser

WORKDIR /app
COPY --from=builder /out/bin /app/bin
COPY jev_client.py jev_ui.py jev_ui.html red_button_test.html /app/jev/
COPY entrypoint.sh /app/entrypoint.sh

RUN sed -i 's/\r$//' /app/entrypoint.sh \
    && chmod +x /app/entrypoint.sh \
    && mkdir -p /models \
    && chown -R appuser:appuser /app

# Defaults tuned for AWS g4dn.xlarge (1x T4 16 GiB VRAM, 4 vCPU, 16 GiB RAM)
ENV MODEL_PATH="/models/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf" \
    MMPROJ_PATH="/models/mmproj-F16.gguf" \
    LAZY_MODE="off" \
    CTX_SIZE="49152" \
    PARALLEL="1" \
    BATCH_SIZE="2048" \
    UBATCH_SIZE="512" \
    IMAGE_MAX_TOKENS="4096" \
    CACHE_TYPE_K="q8_0" \
    CACHE_TYPE_V="q8_0" \
    THREADS="" \
    THREADS_BATCH="" \
    TEMP="0.1" \
    TOP_P="0.8" \
    MIN_P="0.05" \
    LLAMA_HOST="0.0.0.0" \
    LLAMA_PORT="8080" \
    ENABLE_JEV_UI="1" \
    JEV_UI_PORT="8081" \
    LLAMA_API_KEY="" \
    EXTRA_ARGS=""

USER appuser
EXPOSE 8080 8081

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${LLAMA_PORT}/health" || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
