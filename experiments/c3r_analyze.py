"""C3R analysis: success per grid cell vs. spawn density of the policy's training set.

Merges <root>/grid_eval/*.json, computes the C1 spawn density (kNN, k=5, (x, y) scaled by the spec
widths; yaw ignored for the can) of each cell w.r.t. the training spawns of each condition,
and writes results/c3r_planted_gap.json.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagnostics import coverage as cov
from envs.robosuite_eval import wilson

TRAIN_SET = {"gap_train": {"gap_train"}, "full200": {"gap_train", "pool"}}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def calibrated_threshold(density: np.ndarray, success: np.ndarray, fail_below: float = 0.5) -> dict:
    """Density threshold that best separates cells with success < fail_below (balanced accuracy)."""
    fail = success < fail_below
    if fail.all() or (~fail).all():
        return {"threshold": None, "balanced_accuracy": None, "n_fail_cells": int(fail.sum())}
    cands = np.unique(density)
    cands = np.concatenate([cands, [cands[-1] + 1e-9]])
    best = (-1.0, None)
    for t in cands:
        pred = density < t
        ba = 0.5 * (pred[fail].mean() + (~pred[~fail]).mean())
        if ba > best[0]:
            best = (float(ba), float(t))
    return {"threshold": best[1], "balanced_accuracy": best[0], "n_fail_cells": int(fail.sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description="C3R: success vs. density on the grid")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--spec", type=Path, default=ROOT / "configs" / "can_spec.yaml")
    ap.add_argument("--spawns", type=Path, default=ROOT / "results" / "c3r_spawns.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "c3r_planted_gap.json")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--percentile", type=float, default=10.0)
    args = ap.parse_args()

    spec = cov.load_spec(args.spec)
    scale, periods = cov.spawn_metric(spec)
    sp = json.loads(args.spawns.read_text())
    axis, side, median = sp["config"]["axis"], sp["config"]["train_side"], sp["metrics"]["median"]
    ax = {"x": 0, "y": 1}[axis]
    items = sp["per_item"]
    evals = [json.loads(p.read_text()) for p in sorted((args.root / "grid_eval").glob("*.json"))]
    if not evals:
        sys.exit("no grid_eval results")
    cells0 = evals[0]["cells"]
    grid = np.array([[c["x"], c["y"], 0.0] for c in cells0])
    in_gap = (grid[:, ax] <= median) if side == "high" else (grid[:, ax] > median)

    density, thresholds = {}, {}
    for cond, sets in TRAIN_SET.items():
        pts = np.array([[p["x"], p["y"], 0.0] for p in items if p["set"] in sets])
        ids = np.arange(len(pts))
        loo = cov.knn_density(pts, pts, args.k, scale, periods, ids, ids)
        density[cond] = cov.knn_density(pts, grid, args.k, scale, periods)
        thresholds[cond] = cov.uncovered_threshold(loo, args.percentile)

    per_item, by_cond = [], {}
    for e in evals:
        cond = e["condition"]
        succ = np.array([c["success"] for c in e["cells"]])
        by_cond.setdefault(cond, []).append(e)
        for i, c in enumerate(e["cells"]):
            per_item.append({"run": e["run"], "condition": cond, "seed": e["seed"], "grid_index": c["grid_index"], "x": c["x"], "y": c["y"],
                             "in_gap": bool(in_gap[i]), "n": c["n"], "n_success": c["n_success"], "success": c["success"],
                             "wilson95": c["wilson95"], "density_train": float(density[cond][i]), "max_place_error_m": c["max_place_error_m"]})

    metrics = {"axis": axis, "train_side": side, "median": median, "n_cells": len(grid), "n_in_gap_cells": int(in_gap.sum()), "per_condition": {}}
    for cond, es in by_cond.items():
        k = np.array([[c["n_success"] for c in e["cells"]] for e in es])
        n = np.array([[c["n"] for c in e["cells"]] for e in es])
        cell_succ = k.sum(0) / n.sum(0)
        d = density[cond]
        region = {}
        for name, m in (("in_gap", in_gap), ("out_of_gap", ~in_gap)):
            kk, nn = int(k[:, m].sum()), int(n[:, m].sum())
            per_seed = (k[:, m].sum(1) / n[:, m].sum(1)).tolist()
            region[name] = {"success": kk / nn, "wilson95": wilson(kk, nn), "n_rollouts": nn, "per_seed": per_seed}
        rho = spearmanr(d, cell_succ)
        calib = calibrated_threshold(d, cell_succ)
        metrics["per_condition"][cond] = {
            "n_seeds": len(es), "region": region,
            "spearman_density_vs_success": {"rho": float(rho.statistic), "p": float(rho.pvalue), "n_cells": len(d)},
            "relative_threshold_p10": thresholds[cond],
            "calibrated_threshold": calib,
            "calibrated_over_relative": (calib["threshold"] / thresholds[cond]) if calib["threshold"] else None,
            "cells_below_relative_threshold": int((d < thresholds[cond]).sum()),
            "max_place_error_m": float(max(c["max_place_error_m"] for e in es for c in e["cells"])),
        }

    result = {
        "experiment": "c3r_planted_gap",
        "date": _dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {"spec": args.spec.name, "k": args.k, "percentile": args.percentile, "density": "C1 kNN spawn density, (x, y) scaled by spec widths, yaw ignored",
                   "train_sets": {c: sorted(s) for c, s in TRAIN_SET.items()}, "runs": [e["run"] for e in evals],
                   "checkpoints": {e["run"]: e["checkpoint"] for e in evals}, "n_per_cell": evals[0]["n_per_cell"],
                   "seeds": "1000 * grid_index + repeat, shared across runs", "fail_below": 0.5},
        "metrics": metrics,
        "per_item": per_item,
        "notes": "",
    }
    args.out.write_text(json.dumps(result, indent=1))
    for cond, m in metrics["per_condition"].items():
        r = m["region"]
        print(f"{cond:10s} seeds={m['n_seeds']}  in-gap {r['in_gap']['success']:.3f} {np.round(r['in_gap']['wilson95'], 3).tolist()}  "
              f"out-of-gap {r['out_of_gap']['success']:.3f} {np.round(r['out_of_gap']['wilson95'], 3).tolist()}  "
              f"rho={m['spearman_density_vs_success']['rho']:+.2f} (p={m['spearman_density_vs_success']['p']:.2g})  "
              f"thr p10={m['relative_threshold_p10']:.2f} calibrated={m['calibrated_threshold']['threshold']} "
              f"(BA {m['calibrated_threshold']['balanced_accuracy']})  place err max {m['max_place_error_m'] * 1000:.1f} mm")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
