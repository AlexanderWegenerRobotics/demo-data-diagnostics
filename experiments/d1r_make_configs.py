"""D1R: robomimic configs + run list for base (if any), targeted and random selections. Same settings as C3R.

Several selection files (e.g. the budget sweep, tags _b10 and _b20) can go into one run list; --skip-base
leaves out the base runs when they were trained already.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a2_make_configs import make_config


def runs(selection: dict, skip_base: bool = False) -> list[tuple[str, str, int, int]]:
    tag = selection["config"].get("tag", "")
    budget = int(selection["config"]["budget"])
    names = list(selection["selections"])
    out = []
    if selection["config"]["base"] != "c3r_gap_train" and not skip_base:
        out += [("base", "d1r_base", s, 0) for s in (0, 1)]
    out += [("targeted", f"d1r_targeted{tag}", s, budget) for s in (0, 1)]
    out += [("random", f"d1r_{n}{tag}", int(n.split("_s")[1]), budget) for n in names if n.startswith("random_s")]
    return out


def run_name(cond: str, mask: str, seed: int) -> str:
    rest = mask.removeprefix("d1r_")
    if cond == "base":
        return f"d1r_can_base_seed{seed}"
    if cond == "random" and rest.startswith("random_s") and "_b" not in rest:
        return f"d1r_can_random_{rest}_seed{seed}"
    return f"d1r_can_{rest}_seed{seed}"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="D1R: robomimic configs + run list")
    ap.add_argument("hdf5", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="run root on SCC")
    ap.add_argument("--selection", type=Path, nargs="+", default=[root / "results" / "d1r_selection.json"])
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--rollout-n", type=int, default=20)
    ap.add_argument("--rollout-rate", type=int, default=100)
    args = ap.parse_args()

    cfg_dir = args.out / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    plan = [r for sel in args.selection for r in runs(json.loads(sel.read_text()), args.skip_base)]
    lines, index = [], []
    for i, (cond, mask, seed, budget) in enumerate(plan, start=1):
        name = run_name(cond, mask, seed)
        config = make_config(args.hdf5, mask, seed, name, args.out / "trained_models", "can", "ph", args.epochs, False, args.save_every)
        with config.values_unlocked():
            config.experiment.rollout.n = args.rollout_n
            config.experiment.rollout.rate = args.rollout_rate
        path = cfg_dir / f"{name}.json"
        config.dump(filename=str(path))
        lines.append(f"{name} {path.resolve()}")
        index.append({"task_id": i, "run": name, "condition": cond, "mask": mask, "seed": seed, "budget": budget, "config": str(path.resolve())})
    (args.out / "runs.txt").write_text("\n".join(lines) + "\n")
    (args.out / "runs.json").write_text(json.dumps(index, indent=1))
    for r in index:
        print(f"{r['task_id']:2d} {r['run']:36s} mask={r['mask']}  budget={r['budget']}")
    print(f"{len(lines)} runs -> {args.out / 'runs.txt'}")


if __name__ == "__main__":
    main()
