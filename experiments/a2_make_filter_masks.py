"""A2: write the filtering and scaling train sets into a RoboMimic HDF5 as `mask/<prefix><name>` groups.

Ranks demos by the A1 heuristic quality score (lower = better) and writes one mask per
condition, plus a JSON sidecar with the demo ids, sizes and tier composition of every mask.
robomimic trains on a mask via `train.data[i].filter_key`, so no data is copied.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diagnostics.io import load_robomimic
from diagnostics.quality import FEATURES, SCORE_FEATURES, QualityParams, feature_matrix, heuristic_score

FILTER_SEEDS = (0, 1, 2)
SCALE_SEEDS = (0, 1)
SCALE_FRACTIONS = {"scale_10": 0.10, "scale_25": 0.25, "scale_50": 0.50}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_masks(ids: list[str], score: np.ndarray, tier: list[str | None], subset_size: int, master_seed: int) -> dict[str, list[str]]:
    """Condition name -> demo ids. Scaling subsets are nested per seed (10% ⊂ 25% ⊂ 50%)."""
    ids_arr = np.array(ids)
    order = np.argsort(score, kind="stable")
    n = len(ids)
    masks: dict[str, list[str]] = {
        "all": list(ids),
        f"score_top{subset_size}": ids_arr[order[:subset_size]].tolist(),
        f"score_bottom{subset_size}": ids_arr[order[n - subset_size:]].tolist(),
        f"tier_oracle{subset_size}": [d for d, t in zip(ids, tier) if t in ("better", "okay")],
    }
    for s in FILTER_SEEDS:
        rng = np.random.default_rng([master_seed, 200, s])
        masks[f"random{subset_size}_s{s}"] = ids_arr[np.sort(rng.choice(n, subset_size, replace=False))].tolist()
    for s in SCALE_SEEDS:
        perm = np.random.default_rng([master_seed, 300, s]).permutation(n)
        for name, frac in SCALE_FRACTIONS.items():
            k = int(round(frac * n))
            masks[f"{name}_s{s}"] = ids_arr[np.sort(perm[:k])].tolist()
    return masks


def write_masks(path: Path, masks: dict[str, list[str]], prefix: str, overwrite: bool) -> None:
    with h5py.File(path, "a") as f:
        grp = f.require_group("mask")
        for name, demos in masks.items():
            key = prefix + name
            if key in grp:
                if not overwrite:
                    sys.exit(f"mask/{key} exists; rerun with --overwrite")
                del grp[key]
            grp.create_dataset(key, data=np.array(demos, dtype="S"))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="A2: write filter/scaling masks into a RoboMimic MH HDF5")
    ap.add_argument("hdf5", type=Path)
    ap.add_argument("--sidecar", type=Path, default=root / "results" / "a2_masks_square.json")
    ap.add_argument("--prefix", default="a2_")
    ap.add_argument("--subset-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=518)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="write the sidecar only, leave the HDF5 untouched")
    args = ap.parse_args()

    params = QualityParams()
    episodes = load_robomimic(args.hdf5)
    ids = [ep["episode_id"] for ep in episodes]
    tier = [ep["meta"]["tier"] for ep in episodes]
    F = feature_matrix(episodes, params)
    score = heuristic_score(F)
    score_all7 = heuristic_score(F, FEATURES)

    masks = build_masks(ids, score, tier, args.subset_size, args.seed)
    oracle = masks[f"tier_oracle{args.subset_size}"]
    if len(oracle) != args.subset_size:
        print(f"WARNING: tier oracle has {len(oracle)} demos, expected {args.subset_size}")

    tier_of = dict(zip(ids, tier))
    summary = {
        name: {"n": len(d), "tiers": {t: sum(tier_of[x] == t for x in d) for t in ("better", "okay", "worse")}}
        for name, d in masks.items()
    }
    if not args.dry_run:
        write_masks(args.hdf5, masks, args.prefix, args.overwrite)

    rank = np.argsort(np.argsort(score, kind="stable"), kind="stable")
    rank7 = np.argsort(np.argsort(score_all7, kind="stable"), kind="stable")
    sidecar = {
        "experiment": "a2_masks",
        "date": _dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {
            "hdf5": args.hdf5.name,
            "mask_prefix": args.prefix,
            "subset_size": args.subset_size,
            "master_seed": args.seed,
            "filter_seeds": list(FILTER_SEEDS),
            "scale_seeds": list(SCALE_SEEDS),
            "scale_fractions": SCALE_FRACTIONS,
            "score_features": list(SCORE_FEATURES),
            "score": "mean z-score of log1p(score_features), lower = better (A1)",
            "params": params.to_dict(),
            "written_to_hdf5": not args.dry_run,
        },
        "metrics": {"n_demos": len(ids), "mask_summary": summary},
        "masks": masks,
        "per_item": [
            {"episode_id": d, "operator": ep["meta"]["operator"], "tier": tier[i], "score": float(score[i]), "rank": int(rank[i]),
             "score_all7": float(score_all7[i]), "rank_all7": int(rank7[i])}
            for i, (d, ep) in enumerate(zip(ids, episodes))
        ],
        "notes": "",
    }
    args.sidecar.parent.mkdir(parents=True, exist_ok=True)
    args.sidecar.write_text(json.dumps(sidecar, indent=1))
    for name, s in summary.items():
        print(f"{args.prefix}{name:22s} n={s['n']:3d}  better/okay/worse = {s['tiers']['better']}/{s['tiers']['okay']}/{s['tiers']['worse']}")
    print(f"{'(dry run, HDF5 unchanged)' if args.dry_run else 'masks written to ' + str(args.hdf5)}; sidecar {args.sidecar}")


if __name__ == "__main__":
    main()
