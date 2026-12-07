"""Keep torch.hub from touching the network at runtime.

MapAnything's encoder (uniception) calls torch.hub.load("facebookresearch/dinov2", ...).
Without an explicit ref, torch.hub first requests https://github.com/<repo>/tree/main/
to pick main vs master, and only falls back to the cache when that request fails. So
on a machine with internet every run would contact GitHub. force_local_torch_hub()
redirects github-source loads to the copy cached in TORCH_HOME/hub (filled once by
scripts/download_models.py) with source="local".
"""
from __future__ import annotations

import os


def force_local_torch_hub() -> None:
    import torch

    if getattr(torch.hub.load, "_innoconnect_local", False):
        return
    orig = torch.hub.load

    def load(repo_or_dir, model, *args, source="github", **kwargs):
        if source == "github" and not os.path.isdir(repo_or_dir):
            repo = repo_or_dir.split(":")[0]
            owner, name = repo.split("/")
            hub = torch.hub.get_dir()
            for ref in ("main", "master"):
                d = os.path.join(hub, f"{owner}_{name}_{ref}")
                if os.path.isdir(d):
                    for k in ("force_reload", "trust_repo", "skip_validation"):
                        kwargs.pop(k, None)
                    return orig(d, model, *args, source="local", **kwargs)
            raise RuntimeError(f"torch.hub repo {repo} is not cached in {hub}; "
                               "run scripts/download_models.py once (with network)")
        return orig(repo_or_dir, model, *args, source=source, **kwargs)

    load._innoconnect_local = True
    torch.hub.load = load
