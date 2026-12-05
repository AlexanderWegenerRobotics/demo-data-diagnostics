"""D1R budget sweep: success in the former gap vs. number of extra demos, targeted vs. random.

Combines the sweep runs (budgets 10, 20; evaluated on the gap half + one covered column) with the
base (budget 0) and budget-30 runs of D1R, restricted to the same cells and seeds so all points are
paired. Writes results/d1r_budget_sweep.json and .png, and a `budget_sweep` block into
results/d1r_pool_selection.json.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

INK = "#333333"
COLORS = {"random": "#9ec5f0", "targeted": "#1d4f91"}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load(root: Path, default_budget: dict[str, int]) -> list[dict]:
    budgets = {}
    rj = root / "runs.json"
    if rj.exists():
        for r in json.loads(rj.read_text()):
            budgets[r["run"]] = r.get("budget", default_budget.get(r["condition"]))
    out = []
    for p in sorted((root / "grid_eval").glob("*.json")):
        e = json.loads(p.read_text())
        e["budget"] = budgets.get(e["run"], default_budget.get(e["condition"]))
        out.append(e)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="D1R budget sweep analysis")
    ap.add_argument("--sweep-root", type=Path, required=True)
    ap.add_argument("--d1r-root", type=Path, required=True)
    ap.add_argument("--grid", type=Path, default=ROOT / "configs" / "grids" / "can_6x6_gap_plus1.yaml")
    ap.add_argument("--spawns", type=Path, default=ROOT / "results" / "c3r_spawns.json")
    ap.add_argument("--selections", type=Path, nargs="*", default=[ROOT / "results" / f"d1r_selection{t}.json" for t in ("_b10", "_b20", "")])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "d1r_budget_sweep.json")
    ap.add_argument("--main-json", type=Path, default=ROOT / "results" / "d1r_pool_selection.json")
    args = ap.parse_args()

    sp = json.loads(args.spawns.read_text())
    median = sp["metrics"]["median"]
    cells = {e["grid_index"]: e for e in yaml.safe_load(args.grid.read_text())["entries"]}
    gap_idx = {i for i, e in cells.items() if e["position"][1] <= median}
    cov_idx = set(cells) - gap_idx

    evals = load(args.d1r_root, {"base": 0, "targeted": 30, "random": 30}) + load(args.sweep_root, {})
    rows = []
    for e in evals:
        by = {c["grid_index"]: c for c in e["cells"]}
        missing = set(cells) - set(by)
        if missing:
            sys.exit(f"{e['run']} lacks cells {sorted(missing)}")
        def rate(idx):
            k = sum(by[i]["n_success"] for i in idx)
            n = sum(by[i]["n"] for i in idx)
            return k / n
        strategies = ("targeted", "random") if e["condition"] == "base" else (e["condition"],)
        for strat in strategies:
            rows.append({"run": e["run"], "strategy": strat, "budget": int(e["budget"]), "seed": e.get("seed"),
                         "gap": rate(gap_idx), "covered_column": rate(cov_idx), "all_cells": rate(set(cells))})

    curve = {}
    for strat in ("targeted", "random"):
        curve[strat] = []
        for b in sorted({r["budget"] for r in rows if r["strategy"] == strat}):
            rs = [r for r in rows if r["strategy"] == strat and r["budget"] == b]
            pt = {"budget": b, "n_seeds": len(rs)}
            for key in ("gap", "covered_column", "all_cells"):
                v = np.array([r[key] for r in rs])
                pt[key] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else None, "per_seed": v.tolist()}
            curve[strat].append(pt)

    picks = {}
    for sel_path in args.selections:
        if sel_path.exists():
            s = json.loads(sel_path.read_text())
            b = int(s["config"]["budget"])
            picks[b] = {n: v["fraction_in_gap"] for n, v in s["metrics"]["per_selection"].items()}

    diffs = []
    t = {p["budget"]: p for p in curve["targeted"]}
    r = {p["budget"]: p for p in curve["random"]}
    for b in sorted(set(t) & set(r)):
        diffs.append({"budget": b, "gap_targeted_minus_random": t[b]["gap"]["mean"] - r[b]["gap"]["mean"],
                      "covered_targeted_minus_random": t[b]["covered_column"]["mean"] - r[b]["covered_column"]["mean"]})

    result = {
        "experiment": "d1r_budget_sweep",
        "date": _dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {"grid": args.grid.name, "n_cells": len(cells), "gap_cells": sorted(gap_idx), "covered_cells": sorted(cov_idx),
                   "median_y": median, "budgets": sorted({x["budget"] for x in rows}),
                   "note": "budget 0 = base policy (shared by both strategies); budget-30 and base runs restricted to the same cells and seeds"},
        "metrics": {"curve": curve, "targeted_minus_random": diffs, "fraction_of_picks_in_gap": picks},
        "per_item": rows,
        "notes": "",
    }
    args.out.write_text(json.dumps(result, indent=1))
    if args.main_json.exists():
        m = json.loads(args.main_json.read_text())
        m["metrics"]["budget_sweep"] = {"source": args.out.name, "curve": curve, "targeted_minus_random": diffs, "fraction_of_picks_in_gap": picks}
        args.main_json.write_text(json.dumps(m, indent=1))

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, key, title in ((axes[0], "gap", f"former gap ({len(gap_idx)} cells)"), (axes[1], "covered_column", f"covered column ({len(cov_idx)} cells)")):
        for k, strat in enumerate(("random", "targeted")):
            pts = curve[strat]
            b = np.array([p["budget"] for p in pts], float) + (k - 0.5) * 0.6
            mean = np.array([p[key]["mean"] for p in pts])
            std = np.array([p[key]["std"] or 0.0 for p in pts])
            ax.plot(b, mean, color=COLORS[strat], linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5,
                    label=f"+ {strat}", zorder=3)
            ax.errorbar(b, mean, yerr=std, fmt="none", ecolor=COLORS[strat], capsize=3, linewidth=1)
            for bb, p in zip(b, pts):
                ax.scatter(np.full(len(p[key]["per_seed"]), bb), p[key]["per_seed"], s=9, color=INK, zorder=4, linewidths=0)
        ax.set_xticks(sorted({p["budget"] for p in curve["targeted"]}))
        ax.set_xlabel("extra demos (budget)", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.grid(color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("success rate", fontsize=8)
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Can-PH, BC-RNN: base of 60 covered demos + extra demos chosen by density vs. stratified random (mean ± std over 2 seeds)", fontsize=9)
    fig.tight_layout()
    png = args.out.with_suffix(".png")
    fig.savefig(png, dpi=160)

    for strat in ("targeted", "random"):
        print(strat.ljust(9), "  ".join(f"b{p['budget']}: gap {p['gap']['mean']:.3f}" + (f"±{p['gap']['std']:.3f}" if p['gap']['std'] is not None else "") +
                                         f" cov {p['covered_column']['mean']:.2f}" for p in curve[strat]))
    for d in diffs:
        print(f"budget {d['budget']:2d}: targeted - random in gap {d['gap_targeted_minus_random']:+.3f}, covered column {d['covered_targeted_minus_random']:+.3f}")
    print("fraction of picks in gap:", picks)
    print(f"wrote {args.out}, {png}" + (f", budget_sweep block in {args.main_json.name}" if args.main_json.exists() else ""))


if __name__ == "__main__":
    main()
