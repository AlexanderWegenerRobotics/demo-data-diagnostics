"""Episode time limit for B2/C3: 1.5 x median human episode duration on a training split.

Duration = first to last engaged frame (state 4, either arm) of episode_policy.hdf5, i.e. the
span the policy is trained on. The limit uses episodes with outcome "success" (all four parcels
sorted); success+partial is reported alongside.

  python -m envs.time_limit --root C:/Users/ceti/Documents/05_data/teleop-sorting_v2/avatar \\
      --split ../teleop-policy/data/splits_v3/train.txt --out results/b2_time_limit.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np

from envs.parse_episodes import git_sha


def episode_span(path: Path, arms=("arm_left", "arm_right"), engaged_state: int = 4) -> dict:
    with h5py.File(path, "r") as f:
        t = f["observations/timestamp_ns"][()].astype(np.int64)
        eng = np.zeros(len(t), bool)
        for arm in arms:
            eng |= f[f"observations/{arm}/state"][()] == engaged_state
        outcome = f.attrs.get("success")
    if isinstance(outcome, bytes):
        outcome = outcome.decode()
    idx = np.flatnonzero(eng)
    return {"engaged_s": float((t[idx[-1]] - t[idx[0]]) * 1e-9) if len(idx) else 0.0,
            "recorded_s": float((t[-1] - t[0]) * 1e-9), "outcome": str(outcome)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--factor", type=float, default=1.5)
    ap.add_argument("--episode-file", default="episode_policy.hdf5")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    ids = [ln.strip() for ln in Path(args.split).read_text().splitlines() if ln.strip()]
    per = []
    for eid in ids:
        p = Path(args.root) / eid / args.episode_file
        if p.exists():
            per.append({"episode_id": eid, **episode_span(p)})
    succ = [r["engaged_s"] for r in per if r["outcome"] == "success"]
    sp = [r["engaged_s"] for r in per if r["outcome"] in ("success", "partial")]
    med = float(np.median(succ))
    limit = round(args.factor * med, 1)
    metrics = {"n_episodes": len(per), "n_success": len(succ), "median_engaged_s_success": round(med, 2),
               "median_engaged_s_success_partial": round(float(np.median(sp)), 2) if sp else None,
               "p90_engaged_s_success": round(float(np.percentile(succ, 90)), 2),
               "max_engaged_s_success": round(float(np.max(succ)), 2),
               "median_recorded_s_success": round(float(np.median([r["recorded_s"] for r in per if r["outcome"] == "success"])), 2),
               "time_limit_s": limit}
    print(json.dumps(metrics, indent=1))
    if args.out:
        doc = {"experiment": "b2_time_limit", "date": time.strftime("%Y-%m-%d"),
               "git": git_sha(Path(__file__).resolve().parents[1]),
               "config": {"root": args.root, "split": args.split, "factor": args.factor,
                          "duration": "first to last engaged frame (state 4, either arm)",
                          "limit_from": "outcome == success"},
               "metrics": metrics, "per_item": per, "notes": ""}
        Path(args.out).write_text(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
