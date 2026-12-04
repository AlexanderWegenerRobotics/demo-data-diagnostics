"""C3R: robomimic BC-RNN configs for the planted-gap runs on Can-PH and the run list for the SCC array job.

Same trainer settings as A2 (robomimic paper low-dim BC-RNN), 1000 epochs. Training-time rollouts
are monitoring only (they sample the full spawn range, gap included), so the policy under test is
the last checkpoint; periodic checkpoints are kept every `--save-every` epochs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a2_make_configs import make_config

RUNS = (("gap_train", "c3r_gap_train", 0), ("gap_train", "c3r_gap_train", 1), ("full200", "c3r_full200", 0), ("full200", "c3r_full200", 1))


def main() -> None:
    ap = argparse.ArgumentParser(description="C3R: robomimic configs + run list")
    ap.add_argument("hdf5", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="C3R run root on SCC (configs/, runs.txt, trained_models/)")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--rollout-n", type=int, default=20)
    ap.add_argument("--rollout-rate", type=int, default=100)
    args = ap.parse_args()

    cfg_dir = args.out / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    lines, index = [], []
    for i, (cond, mask, seed) in enumerate(RUNS, start=1):
        name = f"c3r_can_{cond}_seed{seed}"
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
    c = json.loads(Path(index[0]["config"]).read_text())
    print(f"{len(lines)} runs -> {args.out / 'runs.txt'}")
    print(f"epochs={c['train']['num_epochs']} save_every={c['experiment']['save']['every_n_epochs']} rnn={c['algo']['rnn']['hidden_dim']} "
          f"gmm={c['algo']['gmm']['enabled']} rollouts n={c['experiment']['rollout']['n']} every={c['experiment']['rollout']['rate']} "
          f"horizon={c['experiment']['rollout']['horizon']}")


if __name__ == "__main__":
    main()
