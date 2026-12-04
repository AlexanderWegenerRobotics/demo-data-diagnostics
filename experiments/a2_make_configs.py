"""A2: generate one robomimic BC-RNN config per (condition, seed) and the run list for the SCC job array.

Uses robomimic's own paper-config functions (low-dim defaults + BC-RNN for MH datasets),
then sets the dataset mask, seed, output dir and rollout horizon. Needs robomimic installed.
Writes `<out>/configs/<run>.json` and `<out>/runs.txt` (line i = array task i: run name, config path).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from robomimic import DATASET_REGISTRY
from robomimic.config import config_factory
from robomimic.scripts.generate_paper_configs import modify_bc_rnn_config_for_dataset, modify_config_for_default_low_dim_exp

FILTER_CONDITIONS = ("all", "score_top200", "score_bottom200", "random200", "tier_oracle200")
FILTER_SEEDS = (0, 1, 2)
SCALE_CONDITIONS = ("scale_10", "scale_25", "scale_50")
SCALE_SEEDS = (0, 1)
PER_SEED_MASK = {"random200", "scale_10", "scale_25", "scale_50"}


def runs() -> list[tuple[str, str, int]]:
    out = [(c, c, s) for c in FILTER_CONDITIONS for s in FILTER_SEEDS]
    out += [(c, c, s) for c in SCALE_CONDITIONS for s in SCALE_SEEDS]
    return [(c, f"{m}_s{s}" if m in PER_SEED_MASK else m, s) for c, m, s in out]


def make_config(hdf5: Path, mask: str, seed: int, name: str, output_dir: Path, task: str, dataset_type: str, epochs: int | None, render_video: bool, save_every: int):
    config = config_factory("bc")
    config = modify_config_for_default_low_dim_exp(config)
    config = modify_bc_rnn_config_for_dataset(config, task_name=task, dataset_type=dataset_type, hdf5_type="low_dim")
    with config.values_unlocked():
        config.experiment.name = name
        config.experiment.validate = False
        config.experiment.render_video = render_video
        config.experiment.save.every_n_epochs = save_every
        config.experiment.rollout.horizon = DATASET_REGISTRY[task][dataset_type]["low_dim"]["horizon"]
        config.train.data = [{"path": str(hdf5.resolve()), "filter_key": mask}]
        config.train.hdf5_filter_key = mask
        config.train.hdf5_validation_filter_key = None
        config.train.output_dir = str(output_dir.resolve())
        config.train.seed = seed
        if epochs is not None:
            config.train.num_epochs = epochs
    return config


def main() -> None:
    ap = argparse.ArgumentParser(description="A2: robomimic configs + run list for the SCC array job")
    ap.add_argument("hdf5", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="A2 run root on SCC (configs/, runs.txt, trained_models/)")
    ap.add_argument("--prefix", default="a2_")
    ap.add_argument("--task", default="square")
    ap.add_argument("--dataset-type", default="mh")
    ap.add_argument("--epochs", type=int, default=None, help="override num_epochs (paper: 2000)")
    ap.add_argument("--render-video", action="store_true")
    ap.add_argument("--save-every", type=int, default=500, help="periodic checkpoint interval in epochs (paper: 50); best-success and last checkpoints are always kept")
    args = ap.parse_args()

    cfg_dir = args.out / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    lines, index = [], []
    for i, (cond, mask, seed) in enumerate(runs(), start=1):
        name = f"a2_{args.task}_{cond}_seed{seed}"
        config = make_config(args.hdf5, args.prefix + mask, seed, name, args.out / "trained_models", args.task, args.dataset_type, args.epochs, args.render_video, args.save_every)
        path = cfg_dir / f"{name}.json"
        config.dump(filename=str(path))
        lines.append(f"{name} {path.resolve()}")
        index.append({"task_id": i, "run": name, "condition": cond, "mask": args.prefix + mask, "seed": seed, "config": str(path.resolve())})
    (args.out / "runs.txt").write_text("\n".join(lines) + "\n")
    (args.out / "runs.json").write_text(json.dumps(index, indent=1))
    c = json.loads(Path(index[0]["config"]).read_text())
    print(f"{len(lines)} runs -> {args.out / 'runs.txt'}")
    print(f"epochs={c['train']['num_epochs']} steps/epoch={c['experiment']['epoch_every_n_steps']} batch={c['train']['batch_size']} "
          f"seq={c['train']['seq_length']} rnn={c['algo']['rnn']['hidden_dim']} gmm={c['algo']['gmm']['enabled']} "
          f"rollouts n={c['experiment']['rollout']['n']} every={c['experiment']['rollout']['rate']} horizon={c['experiment']['rollout']['horizon']}")


if __name__ == "__main__":
    main()
