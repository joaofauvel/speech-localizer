# syntax=docker/dockerfile:1.7

ARG CUDA_IMAGE=nvidia/cuda:13.3.1-devel-ubuntu24.04
FROM ${CUDA_IMAGE} AS llama-builder

ARG LLAMA_CPP_REF=b10331
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install --no-install-recommends -y build-essential ca-certificates cmake git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --depth 1 --branch "${LLAMA_CPP_REF}" \
    https://github.com/ggml-org/llama.cpp.git /src/llama.cpp
RUN CUDA_STUB_DIR=/usr/local/cuda/targets/x86_64-linux/lib/stubs \
    && ln -sf libcuda.so "$CUDA_STUB_DIR/libcuda.so.1" \
    && cmake -S /src/llama.cpp -B /src/llama.cpp/build \
        -DGGML_CUDA=ON \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$CUDA_STUB_DIR" \
    && cmake --build /src/llama.cpp/build \
        --config Release --target llama-server -j"$(nproc)"

FROM nvidia/cuda:13.3.1-runtime-ubuntu24.04

COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /uvx /usr/local/bin/
COPY --from=llama-builder /src/llama.cpp/build/bin /opt/llama.cpp/bin

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/app/.venv/bin:/opt/llama.cpp/bin:$PATH \
    LD_LIBRARY_PATH=/opt/llama.cpp/bin:$LD_LIBRARY_PATH \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

RUN apt-get update \
    && apt-get install --no-install-recommends -y ca-certificates ffmpeg python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY scripts ./scripts

RUN uv sync --frozen --no-dev

ENTRYPOINT ["/app/.venv/bin/python", "scripts/submit_podcast.py"]
