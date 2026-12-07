# SpatialLM env for hosts without a CUDA toolkit (torchsparse / flash-attn need nvcc).
# Built by scripts/setup_envs.sh; used through scripts/spatiallm_docker.sh, which
# mounts the project and /data/innoconnect at the same paths and runs with --network none.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ARG TORCH_CUDA_ARCH_LIST=9.0
ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=16 \
    CONDA_DIR=/opt/conda \
    PATH=/opt/conda/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        git wget ca-certificates build-essential libsparsehash-dev && \
    rm -rf /var/lib/apt/lists/*

RUN wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/m.sh && \
    bash /tmp/m.sh -b -p $CONDA_DIR && rm /tmp/m.sh && \
    conda install -y python=3.11 && conda clean -afy

# official README install steps, run in a copy of the repo
COPY third_party/SpatialLM /opt/SpatialLM
WORKDIR /opt/SpatialLM
RUN pip install poetry && poetry config virtualenvs.create false --local && \
    poetry install && \
    poe install-torchsparse && \
    poe install-sonata && \
    pip install pyyaml && \
    pip cache purge

# the project is mounted at runtime; it puts third_party/SpatialLM on sys.path itself
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
WORKDIR /workspace
