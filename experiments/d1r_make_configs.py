"""D1R: robomimic configs + run list for base (if any), targeted and random selections. Same settings as C3R."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a2_make_configs import make_config


def runs(selection: dict) -> list[tuple[str, str, int]]:
    names = list(selection["selections"])
    out = []
    if selection["config"]["base"] != "c3r_gap_train":
        out += [("base", "d1r_base", s) for s in (0, 1)]
    out += [("targeted", "d1r_targeted", s) for s in (0, 1)]
    out += [("random", f"d1r_{n}", int(n.split("_s")[1])) for n in names if n.startswith("random_s")]
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="D1R: robomimic configs + run list")
    ap.add_argument("hdf5", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="D1R run root on SCC")
    ap.add_argument("--selection", type=Path, default=root / "results" / "d1r_selection.json")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--rollout-n", type=int, default=20)
    ap.add_argument("--rollout-rate", type=int, default=100)
    args = ap.parse_args()

    sel = json.loads(args.selection.read_text())
    cfg_dir = args.out / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    lines, index = [], []
    for i, (cond, mask, seed) in enumerate(runs(sel), start=1):
        name = f"d1r_can_{cond}_{mask.removeprefix('d1r_')}_seed{seed}" if cond == "random" else f"d1r_can_{cond}_seed{seed}"
        config = make_config(args.hdf5, mask, seed, name, args.out / "trained_models", "can", "ph", args.epochs, False, args.save_every)
        with config.values_unlocked():
            config.experiment.rollout.n = args.rollout_n
            config.experiment.rollout.rate = args.rollout_rate
        path = cfg_dir / f"{name}.json"
        config.dump(filename=str(path))
        lines.append(f"{name} {path.resolve()}")
        index.append({"task_id": i, "run": name, "condition": cond, "mask": mask, "seed": seed, "config": str(path.resolve())})
    (args.out / "runs.txt").write_text("\n".join(lines) + "\n")
    (args.out / "runs.json").write_text(json.dumps(index, indent=1))
    for r in index:
        print(f"{r['task_id']:2d} {r['run']:36s} mask={r['mask']}")
    print(f"{len(lines)} runs -> {args.out / 'runs.txt'}")


if __name__ == "__main__":
    main()
