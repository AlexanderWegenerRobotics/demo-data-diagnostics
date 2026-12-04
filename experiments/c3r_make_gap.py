"""C3R: planted coverage gap on robomimic Can-PH.

Reads the initial can pose of every demo by resetting the env to `states[0]` (no guessing of
`object` obs indices), derives the spawn spec from the env's placement sampler, splits the demos
at the median of one axis, and writes `mask/c3r_gap_train`, `mask/c3r_pool`, `mask/c3r_full200`
into the HDF5 plus id lists, `configs/can_spec.yaml` and `results/c3r_spawns.json`.
Needs robomimic + robosuite (run on the SCC env).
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
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagnostics.io import _demo_sort_key


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_env(hdf5: Path):
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.obs_utils as ObsUtils

    ObsUtils.initialize_obs_modality_mapping_from_dict({"low_dim": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"], "rgb": []})
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=str(hdf5))
    env = EnvUtils.create_env_from_metadata(env_meta=env_meta, render=False, render_offscreen=False, use_image_obs=False)
    return env, env_meta


def can_spec(env, object_name: str) -> dict:
    """Effective spawn ranges of the object's centre, read from the env's placement sampler."""
    inner = env.env
    sampler = inner.placement_initializer.samplers["CollisionObjectSampler"]
    obj = next(o for o in inner.objects if o.name == object_name)
    ref = np.asarray(sampler.reference_pos, float)
    shrink = float(obj.horizontal_radius) if sampler.ensure_object_boundary_in_range else 0.0
    x = [float(ref[0] + sampler.x_range[0] + shrink), float(ref[0] + sampler.x_range[1] - shrink)]
    y = [float(ref[1] + sampler.y_range[0] + shrink), float(ref[1] + sampler.y_range[1] - shrink)]
    rot = sampler.rotation
    yaw = [0.0, float(2 * np.pi)] if rot is None else ([float(min(rot)), float(max(rot))] if np.iterable(rot) else [float(rot), float(rot)])
    return {
        "task": "robomimic can ph (PickPlaceCan)",
        "source": "robosuite placement sampler CollisionObjectSampler, centre range shrunk by the object's horizontal radius",
        "spawn": {"x_range": x, "y_range": y, "yaw_range": [0.0, 0.0], "z": float(ref[2]), "exclusions": []},
        "diagnostics": {"note": "yaw_range collapsed to [0, 0]: the can is rotationally symmetric about z, so yaw carries no coverage information and the density uses (x, y) only; the simulator samples yaw in sampler.yaw_range"},
        "sampler": {"reference_pos": ref.tolist(), "x_range": list(map(float, sampler.x_range)), "y_range": list(map(float, sampler.y_range)),
                    "object_horizontal_radius": float(obj.horizontal_radius), "ensure_object_boundary_in_range": bool(sampler.ensure_object_boundary_in_range), "yaw_range": yaw},
        "perturbations": [],
    }


def initial_poses(env, f: h5py.File, demos: list[str], object_name: str) -> tuple[np.ndarray, dict]:
    """[n, 3] initial (x, y, yaw) of the object per demo, plus a check of the `object` obs layout."""
    inner = env.env
    bid = inner.obj_body_id[object_name]
    poses, block_err = [], {"0:3": [], "7:10": []}
    env.reset()
    for d in demos:
        env.reset_to({"states": f[f"data/{d}/states"][0]})
        p = np.array(inner.sim.data.body_xpos[bid])
        q = np.array(inner.sim.data.body_xquat[bid])
        yaw = float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        poses.append([p[0], p[1], yaw])
        if "obs/object" in f[f"data/{d}"]:
            o = f[f"data/{d}/obs/object"][0]
            for k, sl in (("0:3", slice(0, 3)), ("7:10", slice(7, 10))):
                if len(o) >= sl.stop:
                    block_err[k].append(float(np.linalg.norm(o[sl] - p)))
    check = {k: (float(np.max(v)) if v else None) for k, v in block_err.items()}
    return np.array(poses), check


def write_masks(path: Path, masks: dict[str, list[str]], overwrite: bool) -> None:
    with h5py.File(path, "a") as f:
        grp = f.require_group("mask")
        for key, demos in masks.items():
            if key in grp:
                if not overwrite:
                    sys.exit(f"mask/{key} exists; rerun with --overwrite")
                del grp[key]
            grp.create_dataset(key, data=np.array(demos, dtype="S"))


def main() -> None:
    ap = argparse.ArgumentParser(description="C3R: planted coverage gap masks on Can-PH")
    ap.add_argument("hdf5", type=Path)
    ap.add_argument("--axis", choices=("x", "y"), default="y")
    ap.add_argument("--train-side", choices=("high", "low"), default="high", help="half of the axis kept for training")
    ap.add_argument("--object", default="Can")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--spec-out", type=Path, default=ROOT / "configs" / "can_spec.yaml")
    ap.add_argument("--subsets-dir", type=Path, default=ROOT / "configs" / "subsets")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "c3r_spawns.json")
    args = ap.parse_args()

    env, env_meta = make_env(args.hdf5)
    spec = can_spec(env, args.object)
    with h5py.File(args.hdf5, "r") as f:
        demos = sorted(f["data"].keys(), key=_demo_sort_key)
        poses, obs_check = initial_poses(env, f, demos, args.object)

    ax = {"x": 0, "y": 1}[args.axis]
    median = float(np.median(poses[:, ax]))
    high = poses[:, ax] > median
    train = high if args.train_side == "high" else ~high
    ids = np.array(demos)
    masks = {
        "c3r_gap_train": ids[train].tolist(),
        "c3r_pool": ids[~train].tolist(),
        "c3r_full200": ids.tolist(),
    }
    write_masks(args.hdf5, masks, args.overwrite)

    args.spec_out.parent.mkdir(parents=True, exist_ok=True)
    args.spec_out.write_text(yaml.safe_dump(spec, sort_keys=False))
    args.subsets_dir.mkdir(parents=True, exist_ok=True)
    for key in ("c3r_gap_train", "c3r_pool"):
        (args.subsets_dir / f"{key}.txt").write_text("\n".join(masks[key]) + "\n")

    r = spec["spawn"]
    inside = (poses[:, 0] >= r["x_range"][0] - 1e-3) & (poses[:, 0] <= r["x_range"][1] + 1e-3) & (poses[:, 1] >= r["y_range"][0] - 1e-3) & (poses[:, 1] <= r["y_range"][1] + 1e-3)
    other = 1 - ax
    result = {
        "experiment": "c3r_spawns",
        "date": _dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {"hdf5": args.hdf5.name, "env_name": env_meta["env_name"], "axis": args.axis, "train_side": args.train_side,
                   "object": args.object, "split": f"{args.axis} {'>' if args.train_side == 'high' else '<='} median"},
        "metrics": {
            "n_demos": len(demos), "median": median,
            "n_gap_train": int(train.sum()), "n_pool": int((~train).sum()),
            "spec_x_range": r["x_range"], "spec_y_range": r["y_range"],
            "data_x_range": [float(poses[:, 0].min()), float(poses[:, 0].max())],
            "data_y_range": [float(poses[:, 1].min()), float(poses[:, 1].max())],
            "fraction_inside_spec": float(inside.mean()),
            "corr_split_axis_vs_other": float(np.corrcoef(poses[:, ax], poses[:, other])[0, 1]),
            "object_obs_block_max_error_m": obs_check,
        },
        "per_item": [{"episode_id": d, "x": float(p[0]), "y": float(p[1]), "yaw": float(p[2]), "set": "gap_train" if t else "pool"}
                     for d, p, t in zip(demos, poses, train)],
        "notes": "",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    m = result["metrics"]
    print(f"env {env_meta['env_name']}  demos {m['n_demos']}")
    print(f"spec x {r['x_range']}  y {r['y_range']}  (data x {m['data_x_range']}  y {m['data_y_range']}, inside {m['fraction_inside_spec']:.2f})")
    print(f"object obs block vs sim body pos, max error [m]: {obs_check}")
    print(f"split {result['config']['split']} (median {median:.4f}): gap_train {m['n_gap_train']}  pool {m['n_pool']}  corr(axis, other) {m['corr_split_axis_vs_other']:+.2f}")
    print(f"wrote masks c3r_gap_train / c3r_pool / c3r_full200 into {args.hdf5}; {args.spec_out}; {args.out}")


if __name__ == "__main__":
    main()
