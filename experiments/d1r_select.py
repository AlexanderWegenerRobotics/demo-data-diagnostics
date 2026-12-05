"""D1R: choose 50 demos from the C3R pool, targeted by spawn density vs. random, and write them as masks.

targeted_density: greedy; repeatedly add the pool demo whose initial can pose has the lowest
kNN spawn density under the current training set (gap_train + picks so far).
random: uniform draw from the pool, one per seed.
Writes mask/d1r_<name> (= c3r_gap_train + picks) into the HDF5, configs/subsets/d1r_<name>.txt
(picks only) and results/d1r_selection.json (pick order, density at pick time, gap side).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagnostics import coverage as cov


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def greedy_low_density(train: np.ndarray, pool: np.ndarray, budget: int, k: int, scale: np.ndarray, periods: np.ndarray) -> tuple[list[int], list[float]]:
    """Indices into `pool` in pick order and the density each had when picked."""
    current = train.copy()
    left = list(range(len(pool)))
    picks, dens = [], []
    for _ in range(min(budget, len(pool))):
        d = cov.knn_density(current, pool[left], k, scale, periods)
        j = int(np.argmin(d))
        picks.append(left[j])
        dens.append(float(d[j]))
        current = np.vstack([current, pool[left[j]]])
        left.pop(j)
    return picks, dens


def main() -> None:
    ap = argparse.ArgumentParser(description="D1R: targeted vs random selection from the C3R pool")
    ap.add_argument("hdf5", type=Path)
    ap.add_argument("--spec", type=Path, default=ROOT / "configs" / "can_spec.yaml")
    ap.add_argument("--spawns", type=Path, default=ROOT / "results" / "c3r_spawns.json")
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--subsets-dir", type=Path, default=ROOT / "configs" / "subsets")
    ap.add_argument("--out", type=Path, default=None, help="default results/d1r_selection{tag}.json")
    ap.add_argument("--tag", default="", help="suffix for mask, id-list and output names, e.g. _b10 for a budget sweep")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--stratified", action="store_true", help="random picks split half/half between the covered and gap halves of the pool")
    ap.add_argument("--base-covered", type=int, default=None,
                    help="option (b): base = this many random covered-side demos; the rest of the covered side joins the pool")
    args = ap.parse_args()
    if args.out is None:
        args.out = ROOT / "results" / f"d1r_selection{args.tag}.json"

    spec = cov.load_spec(args.spec)
    scale, periods = cov.spawn_metric(spec)
    sp = json.loads(args.spawns.read_text())
    ax = {"x": 0, "y": 1}[sp["config"]["axis"]]
    median = sp["metrics"]["median"]
    high_is_train = sp["config"]["train_side"] == "high"
    items = sp["per_item"]
    train_items = [p for p in items if p["set"] == "gap_train"]
    pool_items = [p for p in items if p["set"] == "pool"]
    if args.base_covered is not None:
        rng = np.random.default_rng([518, 2000])
        keep = set(rng.choice(len(train_items), args.base_covered, replace=False).tolist())
        pool_items = [p for i, p in enumerate(train_items) if i not in keep] + pool_items
        train_items = [p for i, p in enumerate(train_items) if i in keep]
    train = np.array([[p["x"], p["y"], 0.0] for p in train_items])
    pool = np.array([[p["x"], p["y"], 0.0] for p in pool_items])
    pool_ids = [p["episode_id"] for p in pool_items]
    in_gap = lambda pt: bool(pt[ax] <= median) if high_is_train else bool(pt[ax] > median)

    selections = {}
    picks, dens = greedy_low_density(train, pool, args.budget, args.k, scale, periods)
    selections["targeted"] = {"strategy": "greedy lowest kNN spawn density under gap_train + picks so far", "picks": picks, "density_at_pick": dens}
    gap_idx = np.array([i for i in range(len(pool)) if in_gap(pool[i])])
    cov_idx = np.array([i for i in range(len(pool)) if not in_gap(pool[i])])
    for s in args.random_seeds:
        rng = np.random.default_rng([518, 1000, s])
        if args.stratified and len(cov_idx):
            half = args.budget // 2
            picks = np.concatenate([rng.choice(cov_idx, half, replace=False), rng.choice(gap_idx, args.budget - half, replace=False)])
            strategy = f"stratified uniform over the spec: {half} from the covered half, {args.budget - half} from the gap half of the pool, seed {s}"
        else:
            picks = rng.choice(len(pool), args.budget, replace=False)
            strategy = f"uniform from pool, seed {s}"
        selections[f"random_s{s}"] = {"strategy": strategy, "picks": sorted(int(i) for i in picks), "density_at_pick": None}

    base_d = cov.knn_density(train, pool, args.k, scale, periods)
    train_ids = [p["episode_id"] for p in train_items]
    masks, summary = {}, {}
    if args.base_covered is not None:
        masks["d1r_base"] = list(train_ids)
        (args.subsets_dir / "d1r_base.txt").parent.mkdir(parents=True, exist_ok=True)
        (args.subsets_dir / "d1r_base.txt").write_text("\n".join(train_ids) + "\n")
    args.subsets_dir.mkdir(parents=True, exist_ok=True)
    for name, sel in selections.items():
        ids = [pool_ids[i] for i in sel["picks"]]
        masks[f"d1r_{name}{args.tag}"] = train_ids + ids
        (args.subsets_dir / f"d1r_{name}{args.tag}.txt").write_text("\n".join(ids) + "\n")
        gap_frac = float(np.mean([in_gap(pool[i]) for i in sel["picks"]]))
        after = np.vstack([train, pool[sel["picks"]]])
        summary[name] = {"n_picks": len(ids), "n_train_total": len(train_ids) + len(ids), "fraction_in_gap": gap_frac,
                         "mean_base_density_of_picks": float(base_d[sel["picks"]].mean()),
                         "pool_density_after_p10": float(np.percentile(cov.knn_density(after, pool, args.k, scale, periods), 10))}
        sel["episode_ids"] = ids
        sel["picks_xy"] = pool[sel["picks"], :2].tolist()

    with h5py.File(args.hdf5, "a") as f:
        grp = f.require_group("mask")
        for key, demos in masks.items():
            if key in grp:
                if not args.overwrite:
                    sys.exit(f"mask/{key} exists; rerun with --overwrite")
                del grp[key]
            grp.create_dataset(key, data=np.array(demos, dtype="S"))

    result = {
        "experiment": "d1r_selection",
        "date": _dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {"hdf5": args.hdf5.name, "budget": args.budget, "k": args.k, "spec": args.spec.name, "base": "c3r_gap_train" if args.base_covered is None else f"{args.base_covered} random covered-side demos (mask d1r_base)",
                   "pool": "c3r_pool" if args.base_covered is None else "rest of the covered side + c3r_pool", "density": "C1 kNN spawn density on (x, y) scaled by spec widths", "random_seeds": args.random_seeds, "random_stratified": bool(args.stratified), "tag": args.tag},
        "metrics": {"n_pool": len(pool), "n_pool_in_gap": int(sum(in_gap(p) for p in pool)), "per_selection": summary},
        "selections": selections,
        "per_item": [{"episode_id": pid, "x": float(p[0]), "y": float(p[1]), "in_gap": in_gap(p), "base_density": float(d),
                      **{f"picked_{n}": (i in sel["picks"]) for n, sel in selections.items()}}
                     for i, (pid, p, d) in enumerate(zip(pool_ids, pool, base_d))],
        "notes": "",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(f"base {len(train)}  pool {len(pool)} ({result['metrics']['n_pool_in_gap']} in gap)")
    for n, s in summary.items():
        print(f"d1r_{n:10s} picks {s['n_picks']}  train total {s['n_train_total']}  in gap {s['fraction_in_gap']:.2f}  "
              f"mean base density {s['mean_base_density_of_picks']:.2f}  pool p10 density after {s['pool_density_after_p10']:.2f}")
    print(f"wrote masks {', '.join(masks)} into {args.hdf5}; {args.out}")


if __name__ == "__main__":
    main()
