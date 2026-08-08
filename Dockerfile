FROM runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404

COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /uvx /usr/local/bin/

ENV HF_HOME=/workspace/huggingface \
    PATH=/app/.venv/bin:$PATH \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y ffmpeg openssh-server \
    && rm -rf /var/lib/apt/lists/*

COPY docker/entrypoint.sh /usr/local/bin/speech-localizer-entrypoint
RUN chmod 755 /usr/local/bin/speech-localizer-entrypoint

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv sync --frozen --no-dev --extra worker

ENTRYPOINT ["/usr/local/bin/speech-localizer-entrypoint"]
CMD ["sleep", "infinity"]
