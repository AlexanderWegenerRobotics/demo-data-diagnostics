"""D1R analysis: grid success of base / targeted / random policies, and spawn density before and after selection.

Grid results come from <root>/grid_eval/*.json (c3r_eval_grid.py run against the D1R run root).
If D1R used the C3R base (c3r_gap_train), the C3R gap_train grid results serve as the base row.
Writes results/d1r_pool_selection.json.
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
from experiments.c3r_analyze import calibrated_threshold


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_evals(folder: Path, conditions: set[str] | None = None, rename: str | None = None) -> list[dict]:
    out = []
    for p in sorted(folder.glob("*.json")):
        e = json.loads(p.read_text())
        if conditions is None or e["condition"] in conditions:
            if rename:
                e["condition"] = rename
            out.append(e)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="D1R: targeted vs random selection, grid success")
    ap.add_argument("--root", type=Path, required=True, help="D1R run root ($A2_ROOT/d1r)")
    ap.add_argument("--c3r-root", type=Path, default=None, help="C3R run root, used for the base row when D1R reuses c3r_gap_train")
    ap.add_argument("--spec", type=Path, default=ROOT / "configs" / "can_spec.yaml")
    ap.add_argument("--spawns", type=Path, default=ROOT / "results" / "c3r_spawns.json")
    ap.add_argument("--selection", type=Path, default=ROOT / "results" / "d1r_selection.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "d1r_pool_selection.json")
    ap.add_argument("--c3r-json", type=Path, default=ROOT / "results" / "c3r_planted_gap.json", help="source of the in-sample calibrated/relative ratio")
    ap.add_argument("--percentile", type=float, default=10.0)
    args = ap.parse_args()

    spec = cov.load_spec(args.spec)
    scale, periods = cov.spawn_metric(spec)
    sp = json.loads(args.spawns.read_text())
    sel = json.loads(args.selection.read_text())
    k = sel["config"]["k"]
    ax = {"x": 0, "y": 1}[sp["config"]["axis"]]
    median = sp["metrics"]["median"]
    high_is_train = sp["config"]["train_side"] == "high"

    evals = load_evals(args.root / "grid_eval")
    if sel["config"]["base"] == "c3r_gap_train" and args.c3r_root is not None:
        evals = load_evals(args.c3r_root / "grid_eval", {"gap_train"}, rename="base") + evals
    if not evals:
        sys.exit("no grid_eval results")
    cells = evals[0]["cells"]
    grid = np.array([[c["x"], c["y"], 0.0] for c in cells])
    in_gap = (grid[:, ax] <= median) if high_is_train else (grid[:, ax] > median)

    xy = {p["episode_id"]: [p["x"], p["y"], 0.0] for p in sp["per_item"]}
    base_ids = [l for l in (ROOT / "configs" / "subsets" / "d1r_base.txt").read_text().split()] if sel["config"]["base"] != "c3r_gap_train" \
        else [p["episode_id"] for p in sp["per_item"] if p["set"] == "gap_train"]
    base = np.array([xy[i] for i in base_ids])
    train_sets = {"base": base}
    for name, s in sel["selections"].items():
        train_sets[name] = np.vstack([base, np.array([xy[i] for i in s["episode_ids"]])])
    density = {name: cov.knn_density(pts, grid, k, scale, periods) for name, pts in train_sets.items()}
    relative = {}
    for name, pts in train_sets.items():
        ids = np.arange(len(pts))
        relative[name] = cov.uncovered_threshold(cov.knn_density(pts, pts, k, scale, periods, ids, ids), args.percentile)
    c3r_ratio = None
    if args.c3r_json.exists():
        c3r_ratio = json.loads(args.c3r_json.read_text())["metrics"]["per_condition"]["gap_train"].get("calibrated_over_relative")

    def mask_name(e: dict) -> str:
        return "base" if e["condition"] == "base" else e["mask"].removeprefix("d1r_")

    per_condition, per_item = {}, []
    for cond in dict.fromkeys(e["condition"] for e in evals):
        es = [e for e in evals if e["condition"] == cond]
        kk = np.array([[c["n_success"] for c in e["cells"]] for e in es])
        nn = np.array([[c["n"] for c in e["cells"]] for e in es])
        regions = {}
        for rname, m in (("overall", np.ones(len(grid), bool)), ("in_gap", in_gap), ("out_of_gap", ~in_gap)):
            per_seed = kk[:, m].sum(1) / nn[:, m].sum(1)
            pooled_k, pooled_n = int(kk[:, m].sum()), int(nn[:, m].sum())
            regions[rname] = {"mean": float(per_seed.mean()), "std": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else None,
                              "per_seed": per_seed.tolist(), "pooled": pooled_k / pooled_n, "wilson95_pooled": wilson(pooled_k, pooled_n)}
        names = sorted({mask_name(e) for e in es})
        thr = {}
        if len(names) == 1:
            nm = names[0]
            cell_succ = kk.sum(0) / nn.sum(0)
            d = density[nm]
            calib = calibrated_threshold(d, cell_succ)
            fail = cell_succ < 0.5
            def ba(t):
                pred = d < t
                if fail.all() or (~fail).all():
                    return None
                return float(0.5 * (pred[fail].mean() + (~pred[~fail]).mean()))
            pred_t = c3r_ratio * relative[nm] if c3r_ratio else None
            thr = {"relative_threshold_p10": relative[nm], "calibrated_threshold": calib,
                   "calibrated_over_relative": (calib["threshold"] / relative[nm]) if calib["threshold"] else None,
                   "c3r_ratio": c3r_ratio, "c3r_rule_threshold": pred_t,
                   "c3r_rule_balanced_accuracy": ba(pred_t) if pred_t else None,
                   "relative_balanced_accuracy": ba(relative[nm]),
                   "cells_below_relative": int((d < relative[nm]).sum()), "n_fail_cells": int(fail.sum())}
            rho = spearmanr(d, cell_succ)
            thr["spearman_density_vs_success"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
        per_condition[cond] = {"runs": [e["run"] for e in es], "n_seeds": len(es), "region": regions, "threshold_check": thr}
        for e in es:
            d = density[mask_name(e)]
            for i, c in enumerate(e["cells"]):
                per_item.append({"run": e["run"], "condition": cond, "grid_index": c["grid_index"], "x": c["x"], "y": c["y"], "in_gap": bool(in_gap[i]),
                                 "n": c["n"], "n_success": c["n_success"], "success": c["success"], "density_train": float(d[i])})

    def diff(a: str, b: str, region: str) -> float | None:
        if a not in per_condition or b not in per_condition:
            return None
        return per_condition[a]["region"][region]["mean"] - per_condition[b]["region"][region]["mean"]

    comparisons = {f"{a}_minus_{b}": {r: diff(a, b, r) for r in ("overall", "in_gap", "out_of_gap")}
                   for a, b in (("targeted", "random"), ("targeted", "base"), ("random", "base"))}
    result = {
        "experiment": "d1r_pool_selection",
        "date": _dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {"selection": sel["config"], "n_per_cell": evals[0]["n_per_cell"], "checkpoints": {e["run"]: e["checkpoint"] for e in evals},
                   "std": "sample std over training seeds of per-seed region success"},
        "metrics": {"per_condition": per_condition, "comparisons": comparisons, "selection_summary": sel["metrics"]["per_selection"],
                    "grid_density": {n: d.tolist() for n, d in density.items()}, "grid_in_gap": in_gap.tolist(),
                    "grid_xy": grid[:, :2].tolist()},
        "per_item": per_item,
        "notes": "",
    }
    args.out.write_text(json.dumps(result, indent=1))
    for cond, m in per_condition.items():
        r = m["region"]
        f = lambda d: f"{d['mean']:.3f}" + (f" ± {d['std']:.3f}" if d["std"] is not None else "")
        print(f"{cond:10s} seeds={m['n_seeds']}  overall {f(r['overall'])}  in-gap {f(r['in_gap'])}  out-of-gap {f(r['out_of_gap'])}")
        t = m["threshold_check"]
        if t:
            print(f"           rho={t['spearman_density_vs_success']['rho']:+.2f}  p10={t['relative_threshold_p10']:.2f} (BA {t['relative_balanced_accuracy']})  "
                  f"calibrated={t['calibrated_threshold']['threshold']} (ratio {t['calibrated_over_relative']})  "
                  f"C3R rule {t['c3r_rule_threshold']} (BA {t['c3r_rule_balanced_accuracy']})  fail cells {t['n_fail_cells']}")
    for kname, v in comparisons.items():
        print(f"{kname:22s} " + "  ".join(f"{r} {v[r]:+.3f}" for r in v if v[r] is not None))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
