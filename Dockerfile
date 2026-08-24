FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

WORKDIR /workspace

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency spec first for layer caching
COPY pyproject.toml requirements-lock.txt ./

RUN pip install --no-cache-dir -r requirements-lock.txt

# Copy source
COPY . .
RUN pip install --no-cache-dir -e . --no-deps

ENV PYTHONPATH=/workspace
ENV PYTHONUNBUFFERED=1

CMD ["bash"]
