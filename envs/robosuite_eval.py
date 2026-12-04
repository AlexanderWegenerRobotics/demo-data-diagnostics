"""Closed-loop evaluation of robomimic checkpoints in robosuite: seeded rollouts and object-pose overrides.

Shared by the A2 re-evaluation (fixed seeds, default spawn distribution) and the C3R grid
evaluation (object placed at a given (x, y, yaw) after a seeded reset). Needs robomimic + robosuite.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Loaded:
    policy: object
    env: object
    horizon: int
    ckpt_dict: dict


def load(ckpt: str | Path, horizon: int | None = None) -> Loaded:
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.torch_utils as TorchUtils

    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(ckpt_path=str(ckpt), device=device, verbose=False)
    env, _ = FileUtils.env_from_checkpoint(ckpt_dict=ckpt_dict, render=False, render_offscreen=False, verbose=False)
    cfg = ckpt_dict["config"]
    if isinstance(cfg, str):
        import json
        cfg = json.loads(cfg)
    return Loaded(policy, env, int(horizon or cfg["experiment"]["rollout"]["horizon"]), ckpt_dict)


def _seed(seed: int) -> None:
    import random

    import torch

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


def yaw_quat_wxyz(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def place_object(env, object_name: str, x: float, y: float, yaw: float | None = None, z: float | None = None) -> dict:
    """Overwrite the object's free joint after a reset and return the observation of the new state.

    z and the orientation keep the values of the seeded reset unless given (yaw=None keeps the sampled yaw).
    """
    inner = env.env
    obj = next(o for o in inner.objects if o.name == object_name)
    qpos = np.array(inner.sim.data.get_joint_qpos(obj.joints[0]), float)
    pos = np.array([x, y, qpos[2] if z is None else z])
    quat = qpos[3:7] if yaw is None else yaw_quat_wxyz(yaw)
    inner.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([pos, quat]))
    inner.sim.data.set_joint_qvel(obj.joints[0], np.zeros(6))
    inner.sim.forward()
    return env.reset_to({"states": np.array(inner.sim.get_state().flatten())})


def object_pose(env, object_name: str) -> np.ndarray:
    inner = env.env
    bid = inner.obj_body_id[object_name]
    p = np.array(inner.sim.data.body_xpos[bid])
    q = np.array(inner.sim.data.body_xquat[bid])
    yaw = float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
    return np.array([p[0], p[1], p[2], yaw])


def rollout(m: Loaded, seed: int, place: tuple | None = None) -> dict:
    """One episode. `place` = (object_name, x, y[, yaw]) overrides the object pose after the seeded reset."""
    _seed(seed)
    m.policy.start_episode()
    obs = m.env.reset()
    if place is not None:
        obs = place_object(m.env, *place)
    start = object_pose(m.env, place[0]) if place is not None else None
    success, steps = False, 0
    for steps in range(1, m.horizon + 1):
        act = m.policy(ob=obs)
        obs, _, done, _ = m.env.step(act)
        if m.env.is_success()["task"]:
            success = True
            break
        if done:
            break
    out = {"seed": seed, "success": bool(success), "steps": steps}
    if start is not None:
        out["object_start"] = start.tolist()
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))
