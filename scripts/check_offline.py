#!/usr/bin/env python
"""M0 acceptance check: both models load with HF_HUB_OFFLINE=1 and NO network.

    python scripts/check_offline.py            # app env

For each model env a subprocess is started with the runtime environment
(HF_HOME / TORCH_HOME under MODEL_ROOT, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1) and
  * inside a network namespace without interfaces (`unshare -rn`) when available, and
  * with a socket guard that raises on any non-loopback connect(),
then the model is loaded (onto the configured GPU when present). Pass = both load.
The dockerised SpatialLM env already runs with `--network none`.
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.config import load_config, model_dir, offline_env  # noqa: E402
from pipeline.gpu import check_gpu  # noqa: E402

GUARD = r"""
import socket
_orig_connect, _orig_connect_ex = socket.socket.connect, socket.socket.connect_ex
def _ok(self, addr):
    if self.family == getattr(socket, "AF_UNIX", -1):
        return True
    host = addr[0] if isinstance(addr, tuple) else str(addr)
    return host in ("127.0.0.1", "::1", "localhost")
def _connect(self, addr):
    if not _ok(self, addr):
        raise OSError(f"[check_offline] blocked network connection to {addr}")
    return _orig_connect(self, addr)
def _connect_ex(self, addr):
    if not _ok(self, addr):
        raise OSError(f"[check_offline] blocked network connection to {addr}")
    return _orig_connect_ex(self, addr)
socket.socket.connect, socket.socket.connect_ex = _connect, _connect_ex
"""

LOAD_MAPANYTHING = GUARD + r"""
import sys, time, torch
from pipeline.offline_hub import force_local_torch_hub
force_local_torch_hub()
from mapanything.models import MapAnything
t = time.time()
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = MapAnything.from_pretrained(sys.argv[1]).to(dev).eval()
print(f"OK mapanything: {sum(p.numel() for p in m.parameters())/1e6:.0f}M params on {dev} in {time.time()-t:.1f}s")
"""

LOAD_SPATIALLM = GUARD + r"""
import sys, time, torch
sys.path.insert(0, sys.argv[2])
import spatiallm  # registers the SpatialLM model classes with transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
t = time.time()
tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(sys.argv[1], torch_dtype=torch.bfloat16, local_files_only=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m.to(dev); m.set_point_backbone_dtype(torch.float32); m.eval()
print(f"OK spatiallm: {sum(p.numel() for p in m.parameters())/1e6:.0f}M params on {dev} in {time.time()-t:.1f}s, num_bins={m.config.point_config['num_bins']}")
"""


def netns_prefix() -> list[str]:
    """`unshare -rn` = new user+network namespace with only a down loopback: no network at all."""
    if sys.platform.startswith("linux") and shutil.which("unshare"):
        if subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0:
            return ["unshare", "-rn"]
    return []


def run(name: str, cmd: list[str], env: dict) -> bool:
    print(f"\n=== {name} ===\n$ {' '.join(shlex.quote(c) for c in cmd[:3])} ...", flush=True)
    r = subprocess.run(cmd, env=env, cwd=str(ROOT))
    ok = r.returncode == 0
    print(f"--> {name}: {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    no_netns = "--no-netns" in sys.argv  # if unshare breaks GPU access on some hosts
    cfg = load_config()
    env = offline_env(cfg)
    root = Path(cfg["model_root"])
    print(f"MODEL_ROOT={root}  HF_HOME={env['HF_HOME']}  TORCH_HOME={env['TORCH_HOME']}  "
          f"HF_HUB_OFFLINE={env['HF_HUB_OFFLINE']}  CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}")
    results = {}

    ma_dir = model_dir(cfg, cfg["mapanything_model"])
    sl_dir = model_dir(cfg, cfg["spatiallm_model"])
    for d in (ma_dir, sl_dir):
        print(f"{'found  ' if Path(d).is_dir() else 'MISSING'} {d}")
    hub = root / "torch" / "hub"
    dino = [p.name for p in hub.glob("facebookresearch_dinov2*")] if hub.exists() else []
    print(f"torch.hub dinov2 cache: {dino or 'MISSING (run download_models.py)'}")

    ok, msg = check_gpu(cfg)
    print(msg)
    if not ok:
        print("\nnot loading models on a busy GPU; rerun with e.g. GPU_ID=<free index>")
        return 2

    ns = [] if no_netns else netns_prefix()
    print("network isolation:", "unshare -rn (no network namespace)" if ns else "socket guard only")

    ma_py = shlex.split(cfg["mapanything_python"])
    results["mapanything"] = run("MapAnything (offline)", ns + ma_py + ["-c", LOAD_MAPANYTHING, ma_dir], env)

    sl_py = shlex.split(cfg["spatiallm_python"])
    docker = "spatiallm_docker.sh" in cfg["spatiallm_python"]
    sl_ns = [] if docker else ns  # docker itself runs --network none
    results["spatiallm"] = run("SpatialLM (offline)",
                               sl_ns + sl_py + ["-c", LOAD_SPATIALLM, sl_dir, str(ROOT / "third_party" / "SpatialLM")], env)

    leaked = [p for p in (Path.home() / ".cache" / "huggingface" / "hub").glob("models--*")
              if any(k in p.name.lower() for k in ("map-anything", "spatiallm"))] \
        if (Path.home() / ".cache" / "huggingface" / "hub").exists() else []
    if leaked:
        print(f"\nWARNING: model caches found under ~/.cache: {[str(p) for p in leaked]}")
    print("\nsummary:", results)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
