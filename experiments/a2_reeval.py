"""A2 re-evaluation: best and last checkpoint of every A2 run, 200 rollouts each on the same 200 seeds.

`run` mode evaluates one run (array task id = line of runs.json) and writes
`<root>/reeval/<run>.json`. `collect` mode merges them into results/a2_reeval_square.json in the
same per_item layout as a2_filtering_square.json, so plot_a2.py can plot it.
Seeds are shared across runs and checkpoints, so comparisons are paired on initial states.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BEST = re.compile(r"model_epoch_(\d+)_.*success_([0-9.]+)\.pth$")


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def checkpoints(run_dir: Path) -> dict[str, Path]:
    """best = latest best-success checkpoint robomimic saved; last = last.pth of the newest timestamp dir."""
    stamp = sorted(d for d in run_dir.iterdir() if d.is_dir())[-1]
    best = sorted(((int(m.group(1)), p) for p in (stamp / "models").glob("*.pth") if (m := BEST.search(p.name))), key=lambda t: t[0])
    out = {"last": stamp / "last.pth"}
    if best:
        out["best"] = best[-1][1]
    return out


def run_one(root: Path, task_id: int, n: int, seed0: int) -> None:
    from envs.robosuite_eval import load, rollout, wilson

    runs = json.loads((root / "runs.json").read_text())
    r = runs[task_id - 1]
    ckpts = checkpoints(root / "trained_models" / r["run"])
    out = {"run": r["run"], "condition": r["condition"], "seed": r["seed"], "mask": r["mask"], "n_rollouts": n, "seeds": [seed0, seed0 + n - 1], "checkpoints": {}}
    for which, path in ckpts.items():
        t0 = time.time()
        m = load(path)
        eps = [rollout(m, seed0 + i) for i in range(n)]
        k = sum(e["success"] for e in eps)
        out["checkpoints"][which] = {"path": str(path), "success": k / n, "n_success": k, "wilson95": wilson(k, n),
                                     "per_seed": [int(e["success"]) for e in eps], "seconds": time.time() - t0}
        print(f"{r['run']} {which}: {k}/{n} = {k / n:.3f}  ({path.name}, {time.time() - t0:.0f}s)", flush=True)
    dest = root / "reeval" / f"{r['run']}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out))


def collect(root: Path, masks: Path, out: Path) -> None:
    runs = json.loads((root / "runs.json").read_text())
    side = json.loads(masks.read_text())
    mask_n = {side["config"]["mask_prefix"] + k: v["n"] for k, v in side["metrics"]["mask_summary"].items()}
    per_item, per_seed = [], {}
    for r in runs:
        f = root / "reeval" / f"{r['run']}.json"
        d = json.loads(f.read_text()) if f.exists() else {"checkpoints": {}}
        c = d["checkpoints"]
        rec = {"run": r["run"], "condition": r["condition"], "seed": r["seed"], "mask": r["mask"], "n_demos": mask_n.get(r["mask"]),
               "complete": "last" in c and "best" in c,
               "best_success": c.get("best", {}).get("success"), "last_success": c.get("last", {}).get("success"),
               "best_ckpt": Path(c["best"]["path"]).name if "best" in c else None,
               "n_rollouts": d.get("n_rollouts")}
        per_item.append(rec)
        for which in ("best", "last"):
            if which in c:
                per_seed[(r["run"], which)] = np.array(c[which]["per_seed"])
        print(f"{r['run']:34s} best={rec['best_success']} last={rec['last_success']}")

    def stats(cond: str, key: str) -> dict:
        v = np.array([p[key] for p in per_item if p["condition"] == cond and p["complete"]], float)
        return {"mean": float(v.mean()) if len(v) else None, "std": float(v.std(ddof=1)) if len(v) > 1 else None, "n_seeds": int(len(v))}

    def paired(a: str, b: str, which: str) -> dict | None:
        ra = [p["run"] for p in per_item if p["condition"] == a and p["complete"]]
        rb = [p["run"] for p in per_item if p["condition"] == b and p["complete"]]
        if not ra or not rb:
            return None
        xa = np.mean([per_seed[(x, which)] for x in ra], axis=0)
        xb = np.mean([per_seed[(x, which)] for x in rb], axis=0)
        diff = xa - xb
        rng = np.random.default_rng(0)
        boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)])
        return {"diff": float(diff.mean()), "ci95_bootstrap_over_initial_states": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                "note": "seed-averaged success per initial state, paired over the shared seeds; CI ignores training-seed variance"}

    conds = list(dict.fromkeys(r["condition"] for r in runs))
    per_condition = {c: {"n_demos": sorted({p["n_demos"] for p in per_item if p["condition"] == c}),
                         "best_success": stats(c, "best_success"), "last_success": stats(c, "last_success")} for c in conds}
    pairs = (("score_top200", "random200"), ("score_top200", "tier_oracle200"), ("score_top200", "all"), ("score_top200", "score_bottom200"),
             ("tier_oracle200", "random200"), ("random200", "score_bottom200"))
    comparisons = {f"{a}_minus_{b}": {w: paired(a, b, w) for w in ("best", "last")} for a, b in pairs}
    n = next((p["n_rollouts"] for p in per_item if p["n_rollouts"]), None)
    result = {
        "experiment": "a2_reeval_square",
        "date": _dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {"source_runs": str(root / "runs.json"), "rollout": {"n": n}, "seeds": "shared across all runs and checkpoints",
                   "best": "the last best-success checkpoint robomimic saved during training (selected on 50-rollout evals), re-evaluated on fresh seeds",
                   "last": "last.pth (epoch 2000)", "std": "sample std over training seeds (ddof=1)"},
        "metrics": {"n_runs_complete": sum(p["complete"] for p in per_item), "incomplete_runs": [p["run"] for p in per_item if not p["complete"]],
                    "per_condition": per_condition, "comparisons": comparisons,
                    "filter_order": ["all", "score_top200", "random200", "tier_oracle200", "score_bottom200"],
                    "scale_order": ["scale_10", "scale_25", "scale_50", "all"]},
        "per_item": per_item,
        "notes": "",
    }
    out.write_text(json.dumps(result, indent=1))
    print(f"\n{result['metrics']['n_runs_complete']}/{len(runs)} runs re-evaluated (n={n})")
    for c, m in per_condition.items():
        f = lambda d: "n/a" if d["mean"] is None else (f"{d['mean']:.3f} ± {d['std']:.3f}" if d["std"] is not None else f"{d['mean']:.3f}")
        print(f"{c:16s} n_demos={m['n_demos']}  best {f(m['best_success'])}  last {f(m['last_success'])}  (seeds {m['best_success']['n_seeds']})")
    for k, v in comparisons.items():
        if v["last"]:
            print(f"{k:34s} last diff {v['last']['diff']:+.3f} CI {v['last']['ci95_bootstrap_over_initial_states']}")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="A2: re-evaluate best/last checkpoints with many rollouts")
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("run")
    a.add_argument("--root", type=Path, required=True)
    a.add_argument("--task-id", type=int, required=True)
    a.add_argument("--n", type=int, default=200)
    a.add_argument("--seed0", type=int, default=100000)
    b = sub.add_parser("collect")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--masks", type=Path, default=ROOT / "results" / "a2_masks_square.json")
    b.add_argument("--out", type=Path, default=ROOT / "results" / "a2_reeval_square.json")
    args = ap.parse_args()
    if args.mode == "run":
        run_one(args.root, args.task_id, args.n, args.seed0)
    else:
        collect(args.root, args.masks, args.out)


if __name__ == "__main__":
    main()
