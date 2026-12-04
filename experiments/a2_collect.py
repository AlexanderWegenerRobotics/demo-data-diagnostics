"""A2: collect robomimic rollout success from the SCC run directories into results/a2_filtering_square.json.

Reads `<root>/runs.json` (written by a2_make_configs.py) and, per run, the newest
`<root>/trained_models/<run>/<timestamp>/logs/log.txt`. Success per evaluation epoch is parsed
from the JSON block robomimic prints after "Epoch N Rollouts took ...". Needs only the stdlib + numpy.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import subprocess
from pathlib import Path

import numpy as np

ROLLOUT_HEADER = re.compile(r"^Epoch (\d+) Rollouts took")
FILTER_ORDER = ("all", "score_top200", "random200", "tier_oracle200", "score_bottom200")
SCALE_ORDER = ("scale_10", "scale_25", "scale_50", "all")


def git_sha(cwd: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_log(path: Path) -> dict[int, dict]:
    """Epoch -> rollout stats dict. Later occurrences of an epoch (after a resume) win."""
    lines = path.read_text(errors="replace").splitlines()
    out: dict[int, dict] = {}
    i = 0
    while i < len(lines):
        m = ROLLOUT_HEADER.match(lines[i].strip())
        if not m:
            i += 1
            continue
        epoch = int(m.group(1))
        j = i + 1
        while j < len(lines) and not lines[j].startswith("{"):
            j += 1
        k = j
        while k < len(lines) and not lines[k].startswith("}"):
            k += 1
        try:
            out[epoch] = json.loads("\n".join(lines[j:k + 1]))
        except json.JSONDecodeError:
            pass
        i = k + 1
    return out


def find_log(run_dir: Path) -> Path | None:
    logs = sorted(run_dir.glob("*/logs/log.txt"))
    return logs[-1] if logs else None


def mean_std(x: list[float]) -> dict:
    a = np.asarray(x, dtype=float)
    return {"mean": float(a.mean()) if len(a) else None, "std": float(a.std(ddof=1)) if len(a) > 1 else None, "n_seeds": int(len(a))}


def main() -> None:
    root_repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="A2: collect rollout success into results JSON")
    ap.add_argument("--root", type=Path, required=True, help="A2 run root on SCC ($A2_ROOT)")
    ap.add_argument("--masks", type=Path, default=root_repo / "results" / "a2_masks_square.json")
    ap.add_argument("--out", type=Path, default=root_repo / "results" / "a2_filtering_square.json")
    ap.add_argument("--last-k", type=int, default=5, help="number of final evaluations averaged for the last-k metric")
    args = ap.parse_args()

    runs = json.loads((args.root / "runs.json").read_text())
    masks = json.loads(args.masks.read_text())
    mask_n = {masks["config"]["mask_prefix"] + k: v["n"] for k, v in masks["metrics"]["mask_summary"].items()}
    first_cfg = json.loads(Path(runs[0]["config"]).read_text())
    planned_epochs = first_cfg["train"]["num_epochs"]

    per_item = []
    for r in runs:
        log = find_log(args.root / "trained_models" / r["run"])
        stats = parse_log(log) if log else {}
        epochs = sorted(stats)
        succ = [float(stats[e]["Success_Rate"]) for e in epochs]
        rec = {
            "run": r["run"], "condition": r["condition"], "seed": r["seed"], "mask": r["mask"],
            "n_demos": mask_n.get(r["mask"]),
            "n_rollouts": first_cfg["experiment"]["rollout"]["n"],
            "epochs_planned": planned_epochs,
            "last_eval_epoch": epochs[-1] if epochs else None,
            "complete": bool(epochs) and epochs[-1] >= planned_epochs,
            "best_success": max(succ) if succ else None,
            "best_epoch": epochs[int(np.argmax(succ))] if succ else None,
            "last_success": succ[-1] if succ else None,
            f"last{args.last_k}_mean_success": float(np.mean(succ[-args.last_k:])) if succ else None,
            "curve": [{"epoch": e, "success": s} for e, s in zip(epochs, succ)],
            "log": str(log) if log else None,
        }
        per_item.append(rec)
        state = "complete" if rec["complete"] else ("missing" if not succ else f"partial@{epochs[-1]}")
        print(f"{r['run']:34s} {state:13s} best={rec['best_success']} last={rec['last_success']}")

    done = [p for p in per_item if p["complete"]]
    keys = ("best_success", "last_success", f"last{args.last_k}_mean_success")
    per_condition = {}
    for cond in dict.fromkeys(r["condition"] for r in runs):
        items = [p for p in done if p["condition"] == cond]
        per_condition[cond] = {"n_demos": sorted({p["n_demos"] for p in items}), **{k: mean_std([p[k] for p in items]) for k in keys}}

    def diff(a: str, b: str, key: str) -> float | None:
        ma, mb = per_condition.get(a, {}).get(key, {}).get("mean"), per_condition.get(b, {}).get(key, {}).get("mean")
        return None if ma is None or mb is None else ma - mb

    comparisons = {
        f"{a}_minus_{b}": {k: diff(a, b, k) for k in keys}
        for a, b in (("score_top200", "random200"), ("score_top200", "tier_oracle200"), ("score_top200", "all"),
                     ("random200", "score_bottom200"), ("tier_oracle200", "random200"))
    }

    result = {
        "experiment": "a2_filtering_square",
        "date": _dt.date.today().isoformat(),
        "git": git_sha(root_repo),
        "config": {
            "dataset": "robomimic square mh low_dim v1.5",
            "policy": "robomimic BC-RNN, paper low-dim MH settings (generate_paper_configs: rnn 400, GMM 5 modes, seq 10, lr 1e-4, batch 100)",
            "robomimic_commit": git_sha(args.root / "robomimic"),
            "epochs": planned_epochs,
            "steps_per_epoch": first_cfg["experiment"]["epoch_every_n_steps"],
            "rollout": first_cfg["experiment"]["rollout"],
            "validate": first_cfg["experiment"]["validate"],
            "best_success": "max success over all evaluations of a run (robomimic/paper protocol, optimistic)",
            "last_success": f"success at the final evaluation (epoch {planned_epochs})",
            f"last{args.last_k}_mean_success": f"mean success over the last {args.last_k} evaluations",
            "std": "sample std over seeds (ddof=1)",
            "masks": str(args.masks.name),
            "runs": [{k: r[k] for k in ("task_id", "run", "condition", "mask", "seed")} for r in runs],
        },
        "metrics": {
            "n_runs_planned": len(runs),
            "n_runs_complete": len(done),
            "incomplete_runs": [p["run"] for p in per_item if not p["complete"]],
            "per_condition": per_condition,
            "comparisons": comparisons,
            "filter_order": list(FILTER_ORDER),
            "scale_order": list(SCALE_ORDER),
        },
        "per_item": per_item,
        "notes": "",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(f"\n{len(done)}/{len(runs)} runs complete")
    for cond, m in per_condition.items():
        b, l, k = (m[x] for x in keys)
        fmt = lambda d: "n/a" if d["mean"] is None else f"{d['mean']:.3f} ± {d['std']:.3f}" if d["std"] is not None else f"{d['mean']:.3f}"
        print(f"{cond:16s} n_demos={m['n_demos']}  best {fmt(b)}  last {fmt(l)}  last{args.last_k} {fmt(k)}  (seeds {b['n_seeds']})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
