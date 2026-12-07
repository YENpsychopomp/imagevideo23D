#!/usr/bin/env bash
# Build the three environments (target: Linux + NVIDIA GPU) and write config.local.yaml.
#
#   bash scripts/setup_envs.sh                 # all envs
#   bash scripts/setup_envs.sh app             # only one: app | mapanything | spatiallm
#   SPATIALLM_MODE=docker bash scripts/setup_envs.sh spatiallm   # force the container build
#   FRESH=1 bash scripts/setup_envs.sh mapanything               # delete + rebuild an existing env
# Re-running after a network error resumes: existing envs are reused, downloads are cached.
#
# Envs (conda):
#   innoconnect-app          python 3.11, no torch       -> stage 1/3/5 + web
#   innoconnect-mapanything  python 3.12, torch cu124    -> stage 2
#   innoconnect-spatiallm    python 3.11, torch 2.4.1 + CUDA 12.4, torchsparse, sonata deps -> stage 4
# torchsparse / flash-attn need nvcc. If the host has no CUDA toolkit (no nvcc), the
# spatiallm env is built inside nvidia/cuda:12.4.1-devel (docker/spatiallm.Dockerfile)
# and stage 4 runs through scripts/spatiallm_docker.sh.
#
# Network is needed here (pip / conda / git). It is NOT needed at runtime.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
WHAT="${1:-all}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
SPATIALLM_MODE="${SPATIALLM_MODE:-auto}"   # auto | conda | docker
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"   # H100/H200 = sm_90
export MAX_JOBS="${MAX_JOBS:-16}"
# the CUDA 12.4 toolkit is ~3.5 GB from conda.anaconda.org: retry instead of failing on a dropped connection
export CONDA_REMOTE_READ_TIMEOUT_SECS="${CONDA_REMOTE_READ_TIMEOUT_SECS:-600}"
export CONDA_REMOTE_CONNECT_TIMEOUT_SECS="${CONDA_REMOTE_CONNECT_TIMEOUT_SECS:-60}"
export CONDA_REMOTE_MAX_RETRIES="${CONDA_REMOTE_MAX_RETRIES:-10}"
export CONDA_FETCH_THREADS="${CONDA_FETCH_THREADS:-2}"
# PyPI downloads (pip, and poetry for SpatialLM): long timeouts, retries, few parallel downloads
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-300}"
export PIP_RETRIES="${PIP_RETRIES:-10}"
export POETRY_REQUESTS_TIMEOUT="${POETRY_REQUESTS_TIMEOUT:-300}"
export POETRY_REQUESTS_MAX_RETRIES="${POETRY_REQUESTS_MAX_RETRIES:-10}"
export POETRY_INSTALLER_MAX_WORKERS="${POETRY_INSTALLER_MAX_WORKERS:-2}"
FRESH="${FRESH:-0}"   # 1 = delete and recreate an env that already exists

command -v conda >/dev/null || { echo "conda not found (install Miniforge first)"; exit 1; }
CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
envpy() { echo "$CONDA_BASE/envs/$1/bin/python"; }
# create an env unless it exists (re-running resumes instead of starting over); FRESH=1 recreates
make_env() {  # name python_version
  if [ -x "$(envpy "$1")" ] && [ "$FRESH" != 1 ]; then
    echo "env $1 exists, reusing it (FRESH=1 to recreate)"
  else
    conda create -y -n "$1" python="$2"
  fi
}
retry() {  # retry <n> <cmd...>: downloads are cached, so each attempt gets further
  local n=$1; shift
  for i in $(seq 1 "$n"); do
    "$@" && return 0
    echo "attempt $i/$n failed: $*"; sleep 10
  done
  return 1
}

# ---------------------------------------------------------------- repos ----
MAPANYTHING_COMMIT=3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9
SPATIALLM_COMMIT=8913c44d84a450c53e9340b13317f8cf7144a738
clone() {  # url dir commit
  if [ ! -d "third_party/$2/.git" ]; then
    git clone https://github.com/$1.git "third_party/$2"
    git -C "third_party/$2" checkout -q "$3" || echo "(commit $3 not found, staying on default branch)"
  fi
}
mkdir -p third_party
clone facebookresearch/map-anything map-anything "$MAPANYTHING_COMMIT"
clone manycore-research/SpatialLM SpatialLM "$SPATIALLM_COMMIT"

# ------------------------------------------------------------------ app ----
setup_app() {
  make_env innoconnect-app 3.11
  conda activate innoconnect-app
  pip install -r requirements-app.txt
  conda deactivate
  # three.js for the page (copied into app/static/vendor, served locally)
  if command -v npm >/dev/null; then bash scripts/vendor_three.sh; else echo "npm not found: app/static/vendor/three must already exist"; fi
}

# ---------------------------------------------------------- mapanything ----
setup_mapanything() {
  make_env innoconnect-mapanything 3.12
  conda activate innoconnect-mapanything
  # torchaudio too: uniception requires it, and a torchaudio from PyPI would drag
  # torch up to the newest (CUDA 13) build. Pin all three for the editable install.
  pip install torch torchvision torchaudio --index-url "$TORCH_INDEX"
  pip freeze | grep -E '^(torch|torchvision|torchaudio)==' > /tmp/innoconnect-torch-pin.txt
  pip install -e third_party/map-anything -c /tmp/innoconnect-torch-pin.txt   # official README: pip install -e .
  python -c "import torch; print('mapanything env torch', torch.__version__, 'cuda', torch.version.cuda)"
  conda deactivate
}

# ------------------------------------------------------------ spatiallm ----
setup_spatiallm_conda() {
  make_env innoconnect-spatiallm 3.11
  conda activate innoconnect-spatiallm
  # official README steps (third_party/SpatialLM/README.md "Installation")
  conda install -y -c nvidia/label/cuda-12.4.0 cuda-toolkit conda-forge::sparsehash
  # CUDA extensions build against the conda toolkit (nvcc) and the env's sparsehash headers
  export CUDA_HOME="$CONDA_PREFIX"
  export CPATH="$CONDA_PREFIX/include${CPATH:+:$CPATH}"
  pushd third_party/SpatialLM >/dev/null
  pip install poetry && poetry config virtualenvs.create false --local
  retry 5 poetry install
  pip install ninja wheel
  # = `poe install-torchsparse` (SpatialLM1.0 dep, spec: torchsparse), but with
  # --no-build-isolation: its setup.py imports torch, which an isolated build env lacks
  python -c "import torchsparse" 2>/dev/null && echo "torchsparse already installed" || \
    retry 3 pip install --no-build-isolation git+https://github.com/mit-han-lab/torchsparse.git
  # SpatialLM1.1 deps (Sonata encoder): flash-attn, torch-scatter, spconv
  python -c "import flash_attn, torch_scatter, spconv" 2>/dev/null && echo "sonata deps already installed" || \
    retry 3 poe install-sonata
  python -c "import torch, torchsparse, flash_attn, torch_scatter, spconv; print('spatiallm env torch', torch.__version__, 'cuda', torch.version.cuda, 'ok')"
  popd >/dev/null
  pip install pyyaml
  conda deactivate
}

setup_spatiallm_docker() {
  command -v docker >/dev/null || { echo "docker not found and no nvcc on the host"; exit 1; }
  docker build -f docker/spatiallm.Dockerfile -t innoconnect-spatiallm:latest \
    --build-arg TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" .
}

SPATIALLM_PY=""
setup_spatiallm() {
  local mode="$SPATIALLM_MODE"
  if [ "$mode" = auto ]; then
    if command -v nvcc >/dev/null; then mode=conda; else mode=docker; fi
    echo "spatiallm env: host nvcc $(command -v nvcc >/dev/null && echo found || echo missing) -> $mode"
  fi
  if [ "$mode" = conda ]; then
    setup_spatiallm_conda
    SPATIALLM_PY="$(envpy innoconnect-spatiallm)"
  else
    setup_spatiallm_docker
    SPATIALLM_PY="bash scripts/spatiallm_docker.sh"
  fi
}

case "$WHAT" in
  app) setup_app ;;
  mapanything) setup_mapanything ;;
  spatiallm) setup_spatiallm ;;
  all) setup_app; setup_mapanything; setup_spatiallm ;;
  *) echo "unknown target $WHAT"; exit 2 ;;
esac

# -------------------------------------------------------- config.local ----
LOCAL=config.local.yaml
touch "$LOCAL"
setkey() {  # key value
  grep -v "^$1:" "$LOCAL" > "$LOCAL.tmp" || true
  echo "$1: \"$2\"" >> "$LOCAL.tmp"
  mv "$LOCAL.tmp" "$LOCAL"
}
[ -x "$(envpy innoconnect-mapanything)" ] && setkey mapanything_python "$(envpy innoconnect-mapanything)"
if [ -n "$SPATIALLM_PY" ]; then setkey spatiallm_python "$SPATIALLM_PY";
elif [ -x "$(envpy innoconnect-spatiallm)" ]; then setkey spatiallm_python "$(envpy innoconnect-spatiallm)"; fi
echo "---- $LOCAL ----"; cat "$LOCAL"
echo "next: $(envpy innoconnect-app) scripts/download_models.py"
