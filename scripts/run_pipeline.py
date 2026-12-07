#!/usr/bin/env python
"""CLI:  python scripts/run_pipeline.py --inputs a.mp4 b.jpg --out runs/demo [--from-stage N] [--to-stage N]

Stages: 1 frames, 2 recon (MapAnything), 3 align, 4 layout (SpatialLM), 5 scene.
Without --from-stage, stages whose output already exists are skipped.
With --from-stage N, stage N and later are recomputed even if their output exists.
Run with the `app` env's python.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.config import load_config  # noqa: E402
from pipeline.runner import JobRunner, copy_inputs, list_inputs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="*", default=[], help="photos and/or videos, in order")
    ap.add_argument("--out", required=True, help="job folder, e.g. runs/my_flat")
    ap.add_argument("--from-stage", type=int, default=None, help="recompute from this stage (1-5)")
    ap.add_argument("--to-stage", type=int, default=5)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    job = Path(args.out)
    for f in args.inputs:
        if not Path(f).is_file():
            print(f"input not found: {f}", file=sys.stderr)
            return 2
    inputs = copy_inputs(args.inputs, job) if args.inputs else list_inputs(job)
    start = args.from_stage or 1
    st = JobRunner(job, cfg).run(inputs, from_stage=start, to_stage=args.to_stage,
                                 force_from=args.from_stage)
    if st["warnings"]:
        print("\nwarnings:")
        for w in st["warnings"]:
            print(f"  - [{w['stage']}] {w['message']}")
    if st["state"] != "done":
        print(f"\nFAILED: {st['error']}", file=sys.stderr)
        return 1
    last = {1: "frames", 2: "recon", 3: "aligned", 4: "layout", 5: "scene/scene.glb"}[min(args.to_stage, 5)]
    print(f"\nOK -> {job / last}   timings: {st['timings']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
