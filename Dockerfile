# Query-time embedding service (SEC-22).
#
# At the repository root, not under service/, because HuggingFace Spaces builds from
# the repo root and expects the Dockerfile there. The same image runs locally:
#
#     docker build -t sentinelai-embedder .
#     docker run --rm -p 7860:7860 sentinelai-embedder
#
# CPU-only on purpose. A free Space has no GPU, and query embedding is a handful of
# short strings - the GPU mattered for embedding 32,432 chunks at ingest, not for
# embedding one sentence at a time.

FROM python:3.11-slim

# git: FlagEmbedding pulls models through huggingface_hub, which wants it present.
# libgomp1: torch's CPU kernels need it and the slim image does not carry it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces runs as uid 1000 and the container is otherwise read-only. Everything the
# model downloads has to land somewhere this user can write, or the first load dies
# with a permission error that reads like a network failure.
RUN useradd -m -u 1000 app
ENV HOME=/home/app \
    HF_HOME=/home/app/.cache/huggingface \
    PYTHONUNBUFFERED=1

WORKDIR /app

# The CPU wheel, explicitly. The default torch wheel carries the CUDA runtime -
# roughly 2GB of it - which a CPU Space will never use and which pushes the image
# past what a free tier will build.
RUN pip install --no-cache-dir \
        torch --index-url https://download.pytorch.org/whl/cpu

# Dependencies before source, so editing app.py does not re-download torch.
COPY pyproject.toml README.md ./
COPY service/requirements.txt service/requirements.txt
RUN pip install --no-cache-dir -r service/requirements.txt FlagEmbedding

COPY sentinelai_knowledge/ sentinelai_knowledge/
COPY config/ config/
COPY service/ service/

RUN pip install --no-cache-dir --no-deps -e .

# Bake the weights into the image rather than downloading them on first request.
# A free Space that has slept wakes with an empty disk; without this, the first
# query after every wake pays a 2.2GB download on top of the model load, which is
# long enough that callers time out and read it as the service being down.
#
# Comment this out for a faster local build - the model then downloads on first use.
ARG PRELOAD_MODEL=true
RUN if [ "$PRELOAD_MODEL" = "true" ]; then \
        python -c "from huggingface_hub import snapshot_download; \
snapshot_download('BAAI/bge-m3', revision='5617a9f61b028005a4858fdac845db406aefb181')"; \
    fi

# Create the HF cache directory explicitly, THEN chown it.
#
# It does not otherwise exist until the first download creates it, and a bind- or
# volume-mount at a path the image does not contain is created by Docker owned by
# root -- after which uid 1000 cannot write and the first load fails with
# "PermissionError at /home/app/.cache/huggingface/hub", which reads like a network
# fault and sends you looking in entirely the wrong place. Mounting over a directory
# that DOES exist inherits its ownership instead.
#
# compose.knowledge.yaml in sentinelai-backend mounts exactly this path so the weights
# survive a rebuild.
RUN mkdir -p /home/app/.cache/huggingface     && chown -R app:app /app /home/app
USER app

# 7860 is what Spaces expects; harmless anywhere else.
EXPOSE 7860

# One worker. Each would load its own 2.2GB copy of the model, and the box has 16GB.
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
