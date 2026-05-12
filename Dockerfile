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

# Install project + all dependencies into a venv
RUN uv sync --no-dev --frozen

ENV PATH="/app/.venv/bin:$PATH"