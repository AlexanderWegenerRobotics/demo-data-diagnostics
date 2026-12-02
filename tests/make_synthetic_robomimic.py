"""Write a small HDF5 in the RoboMimic MH low-dim layout for testing the loader and A1 pipeline.

Not data: trajectories are min-jerk pick-and-place segments with tier-dependent hesitation,
detours and regrasps, so the pipeline has a known signal to recover.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

TIER_STYLE = {
    "better": {"speed": 1.0, "pause_p": 0.05, "detour": 0.01, "regrasp_p": 0.02, "noise": 0.0005},
    "okay": {"speed": 0.8, "pause_p": 0.3, "detour": 0.04, "regrasp_p": 0.15, "noise": 0.001},
    "worse": {"speed": 0.6, "pause_p": 0.7, "detour": 0.08, "regrasp_p": 0.4, "noise": 0.002},
}


def min_jerk(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    s = np.linspace(0, 1, n)[:, None]
    return a + (b - a) * (10 * s**3 - 15 * s**4 + 6 * s**5)


def demo(rng: np.random.Generator, style: dict, dt: float) -> dict:
    start = np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.01, 3)
    can = np.array([0.1, -0.25, 0.86]) + rng.normal(0, 0.03, 3) * [1, 1, 0]
    goal = np.array([0.1, 0.25, 0.95]) + rng.normal(0, 0.03, 3) * [1, 1, 0]
    v = 0.25 * style["speed"]
    segs, grip = [], []

    def move(a, b, g, detour=0.0):
        n = max(8, int(np.linalg.norm(b - a) / (v * dt) * 1.8))
        mid = (a + b) / 2 + rng.normal(0, detour, 3)
        p = np.vstack([min_jerk(a, mid, n // 2), min_jerk(mid, b, n - n // 2)])
        segs.append(p)
        grip.append(np.full(len(p), g))

    def hold(p, g, t):
        n = int(t / dt)
        segs.append(np.repeat(p[None], n, 0))
        grip.append(np.full(n, g))

    above = can + [0, 0, 0.1]
    move(start, above, 1, style["detour"])
    if rng.random() < style["pause_p"]:
        hold(above, 1, rng.uniform(0.6, 1.5))
    move(above, can, 1)
    hold(can, 0, 0.3)
    if rng.random() < style["regrasp_p"]:
        hold(can, 1, 0.3)
        move(can, can + [0, 0, 0.03], 1)
        move(can + [0, 0, 0.03], can, 1)
        hold(can, 0, 0.3)
    move(can, above, 0)
    move(above, goal, 0, style["detour"])
    if rng.random() < style["pause_p"]:
        hold(goal, 0, rng.uniform(0.6, 1.5))
    hold(goal, 1, 0.3)

    p = np.vstack(segs) + rng.normal(0, style["noise"], (sum(map(len, segs)), 3))
    g = np.concatenate(grip).astype(float)
    finger = 0.012 + 0.028 * g
    qpos = np.stack([finger, -finger], 1)
    holding = (g == 0)[:, None]
    obj_pos = np.where(holding, p - [0, 0, 0.0], can)
    obj = np.hstack([obj_pos - p, np.tile([0, 0, 0, 1.0], (len(p), 1)), obj_pos, np.tile([0, 0, 0, 1.0], (len(p), 1))])
    quat = np.tile([1.0, 0, 0, 0], (len(p), 1))
    act = np.hstack([np.diff(p, axis=0, append=p[-1:]) / 0.05, np.zeros((len(p), 3)), (1 - 2 * g)[:, None]])
    return {"eef_pos": p, "eef_quat": quat, "gripper_qpos": qpos, "object": obj, "actions": act}


def write(path: Path, n_per_operator: int = 50, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    dt = 0.05
    masks: dict[str, list[str]] = {}
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": "PickPlaceCan", "type": 1, "env_kwargs": {"control_freq": 20}})
        i = 0
        for tier in ("better", "okay", "worse"):
            for op in (1, 2):
                for _ in range(n_per_operator):
                    i += 1
                    name = f"demo_{i}"
                    d = demo(rng, TIER_STYLE[tier], dt)
                    g = data.create_group(name)
                    g.attrs["num_samples"] = len(d["actions"])
                    g.create_dataset("actions", data=d["actions"])
                    o = g.create_group("obs")
                    o.create_dataset("robot0_eef_pos", data=d["eef_pos"])
                    o.create_dataset("robot0_eef_quat", data=d["eef_quat"])
                    o.create_dataset("robot0_gripper_qpos", data=d["gripper_qpos"])
                    o.create_dataset("object", data=d["object"])
                    masks.setdefault(tier, []).append(name)
                    masks.setdefault(f"{tier}_operator_{op}", []).append(name)
        names = [f"demo_{k}" for k in range(1, i + 1)]
        masks["train"] = names[: int(0.9 * i)]
        masks["valid"] = names[int(0.9 * i):]
        mg = f.create_group("mask")
        for k, v in masks.items():
            mg.create_dataset(k, data=np.array(v, dtype="S"))
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(write(a.out, seed=a.seed))
