FROM nvcr.io/nvidia/pytorch:25.01-py3

WORKDIR /app

# Install uv
RUN pip install uv

# Copy dependency files first (cache-friendly layer)
COPY pyproject.toml uv.lock ./

# Copy source and data
COPY cs336_alignment/ ./cs336_alignment/
COPY scripts/ ./scripts/
COPY data/ ./data/

# Step 1: install everything except flash-attn (flash-attn requires a two-step
# install per the README, and vllm requires a GPU environment to build from source)
RUN uv sync --no-dev --frozen --no-install-package flash-attn --no-install-package vllm

# Step 2: install flash-attn (two-step process per README: "flash-attn is weird")
RUN uv sync --no-dev --frozen --no-install-package vllm

# Step 3: install vllm from pre-built wheel (its setup.py probes GPU at build time)
RUN uv pip install vllm==0.7.2

ENV PATH="/app/.venv/bin:$PATH"