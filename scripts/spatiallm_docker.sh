#!/usr/bin/env bash
# "python" of the dockerised spatiallm env:  bash scripts/spatiallm_docker.sh -m pipeline.layout_spatiallm infer ...
# - only the GPU in CUDA_VISIBLE_DEVICES is exposed (it appears as cuda:0 inside)
# - --network none: the container cannot reach the internet
# - project folder and MODEL_ROOT are mounted at the same absolute paths
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_ROOT="${MODEL_ROOT:-$(dirname "${HF_HOME:-/data/innoconnect/hf}")}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
TTY=""; [ -t 1 ] && TTY="-t"
exec docker run --rm $TTY --gpus "\"device=${GPU}\"" --network none --ipc host \
  --user "$(id -u):$(id -g)" \
  -v "$ROOT:$ROOT" -v "$MODEL_ROOT:$MODEL_ROOT" -w "$ROOT" \
  -e HOME=/tmp \
  -e HF_HOME="$MODEL_ROOT/hf" -e HF_HUB_CACHE="$MODEL_ROOT/hf/hub" -e TORCH_HOME="$MODEL_ROOT/torch" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONPATH="$ROOT" -e PYTHONUNBUFFERED=1 \
  innoconnect-spatiallm:latest python "$@"
