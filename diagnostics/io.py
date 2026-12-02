"""Loaders that turn source datasets into the common episode dict (see planning/03_conventions.md)."""
from __future__ import annotations

import csv
import json
import pickle
import re
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np


def rot6d_to_matrix(r6: np.ndarray, layout: str = "columns") -> np.ndarray:
    a1, a2 = r6[..., 0:3], r6[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    a2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 / np.linalg.norm(a2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    stacked = np.stack([b1, b2, b3], axis=-1)
    return stacked if layout == "columns" else np.swapaxes(stacked, -1, -2)


def quat_to_matrix(q: np.ndarray, order: str = "wxyz") -> np.ndarray:
    q = np.asarray(q, dtype=float)
    if order == "xyzw":
        q = q[..., [3, 0, 1, 2]]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrices [..., 3, 3] to wxyz quaternions with w >= 0."""
    R = np.asarray(R, dtype=float)
    m = R.reshape(-1, 3, 3)
    out = np.empty((m.shape[0], 4))
    for i, r in enumerate(m):
        t = np.trace(r)
        if t > 0:
            s = np.sqrt(t + 1.0) * 2
            out[i] = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        else:
            j = int(np.argmax(np.diag(r)))
            if j == 0:
                s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
                out[i] = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
            elif j == 1:
                s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
                out[i] = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
            else:
                s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
                out[i] = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    out[out[:, 0] < 0] *= -1
    return out.reshape(R.shape[:-2] + (4,))


def yaw_from_matrix(R: np.ndarray) -> np.ndarray:
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


ROBOMIMIC_OBS_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")
ROBOMIMIC_OBJ_OFFSET = 7
TIER_MASK = re.compile(r"^(better|okay|worse)(_operator_\d+)?$")


def _decode(names) -> list[str]:
    return [n.decode() if isinstance(n, bytes) else str(n) for n in names]


def _demo_sort_key(name: str) -> int:
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else -1


def robomimic_masks(f: h5py.File) -> tuple[dict[str, str], dict[str, str]]:
    """Map demo name to tier and to operator from the `mask/` group.

    Operator masks look like `better_operator_1`; the operator id is the full mask
    name so it stays unique across tiers.
    """
    tier, operator = {}, {}
    if "mask" not in f:
        return tier, operator
    for key in f["mask"].keys():
        m = TIER_MASK.match(key)
        if not m:
            continue
        for demo in _decode(f["mask"][key][()]):
            if m.group(2):
                operator[demo] = key
            else:
                tier[demo] = m.group(1)
    for demo, op in operator.items():
        tier.setdefault(demo, TIER_MASK.match(op).group(1))
    return tier, operator


def robomimic_dt(f: h5py.File, default: float = 0.05) -> float:
    try:
        env_args = json.loads(f["data"].attrs["env_args"])
        return 1.0 / float(env_args["env_kwargs"]["control_freq"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return default


def load_robomimic(path: str | Path, obs_keys: tuple[str, ...] = ROBOMIMIC_OBS_KEYS, obj_offset: int = ROBOMIMIC_OBJ_OFFSET) -> list[dict]:
    return list(iter_robomimic(path, obs_keys, obj_offset))


def iter_robomimic(path: str | Path, obs_keys: tuple[str, ...] = ROBOMIMIC_OBS_KEYS, obj_offset: int = ROBOMIMIC_OBJ_OFFSET) -> Iterator[dict]:
    """Yield RoboMimic low-dim demos as common episode dicts (see planning/03_conventions.md).

    `gripper` is the finger opening q[0] - q[1] of `robot0_gripper_qpos`. `obj_pos` and
    `obj_quat` are `object[obj_offset : obj_offset + 3]` and the following 4 dims; in the
    v1.5 Can low-dim file the world-frame can pose starts at index 7.
    """
    with h5py.File(path, "r") as f:
        tier, operator = robomimic_masks(f)
        dt = robomimic_dt(f)
        for name in sorted(f["data"].keys(), key=_demo_sort_key):
            g = f["data"][name]
            o = g["obs"]
            obs = np.concatenate([np.asarray(o[k], dtype=np.float64).reshape(len(o[k]), -1) for k in obs_keys if k in o], axis=1)
            q = np.asarray(o["robot0_gripper_qpos"], dtype=np.float64)
            gripper = (q[:, :1] - q[:, 1:2]) if q.shape[1] >= 2 else q[:, :1]
            obj = np.asarray(o["object"], dtype=np.float64) if "object" in o else None
            yield {
                "episode_id": name,
                "obs": obs,
                "act": np.asarray(g["actions"], dtype=np.float64),
                "ee_pos": np.asarray(o["robot0_eef_pos"], dtype=np.float64),
                "ee_quat": np.asarray(o["robot0_eef_quat"], dtype=np.float64),
                "gripper": gripper,
                "obj_pos": obj[:, obj_offset:obj_offset + 3] if obj is not None and obj.shape[1] >= obj_offset + 3 else None,
                "obj_quat": obj[:, obj_offset + 3:obj_offset + 7] if obj is not None and obj.shape[1] >= obj_offset + 7 else None,
                "dt": dt,
                "meta": {
                    "operator": operator.get(name),
                    "tier": tier.get(name),
                    "spawn": None,
                    "success": None,
                },
            }


AUTHORITY_HUMAN = 1
INTERVENTION_AUTHORITY = (0, 1, 2)


def flat16_to_matrix(flat: np.ndarray) -> np.ndarray:
    """Column-major flat 4x4 poses [..., 16] to rotation [..., 3, 3] and position [..., 3]."""
    M = np.asarray(flat, float).reshape(flat.shape[:-1] + (4, 4))
    M = np.swapaxes(M, -1, -2)
    return M[..., :3, :3], M[..., :3, 3]


def _attr(v: Any) -> Any:
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, np.generic):
        v = v.item()
    return v


def read_split(path: str | Path) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


def _read_scene(path: Path) -> tuple[np.ndarray, list[dict], np.ndarray, np.ndarray, list[str]]:
    """scene.csv -> wall clock [N], first row, object positions [N, n, 3], wxyz quats [N, n, 4], object names."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    if not rows:
        raise ValueError(f"{path}: empty scene log")
    n = int(rows[0].get("n_objects") or sum(1 for k in rows[0] if k.endswith("_spawn_yaw")))
    names = [rows[0][f"obj{i}_name"] for i in range(n)]
    t = np.array([int(r["wall_clock_ns"]) for r in rows], dtype=np.int64)
    pos = np.array([[[float(r[f"obj{i}_{c}"]) for c in "xyz"] for i in range(n)] for r in rows])
    quat = np.array([[[float(r[f"obj{i}_q{c}"]) for c in "wxyz"] for i in range(n)] for r in rows])
    return t, rows, pos, quat, names


def _nearest(src_t: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(src_t, query_t), 1, len(src_t) - 1)
    left = src_t[idx - 1]
    return np.where(np.abs(query_t - left) <= np.abs(src_t[idx] - query_t), idx - 1, idx)


def load_teleop_episode(ep_dir: str | Path, arms: tuple[str, ...] = ("arm_left", "arm_right"),
                        primary_arm: str = "arm_right", episode_file: str = "episode_policy.hdf5",
                        engaged_state: int = 4) -> dict:
    """One avatar episode folder (episode_policy.hdf5 + scene.csv) -> common episode dict.

    Bimanual, multi-object extras live under "arms" and "objects"; the common single-arm,
    single-object fields hold the primary arm and object 0.
    """
    ep_dir = Path(ep_dir)
    with h5py.File(ep_dir / episode_file, "r") as f:
        attrs = {k: _attr(v) for k, v in f.attrs.items()}
        t_ns = f["observations/timestamp_ns"][()].astype(np.int64)
        arm_data, obs_parts, act_parts = {}, [], []
        intervention = False
        for arm in arms:
            g = f[f"observations/{arm}"]
            R, p = flat16_to_matrix(g["O_T_EE_world"][()])
            grip = g["gripper_width"][()].astype(float)[:, None]
            state = g["state"][()]
            auth = g["authority"][()] if "authority" in g else None
            if auth is not None and np.isin(auth, INTERVENTION_AUTHORITY).any():
                intervention = True
            arm_data[arm] = {"ee_pos": p, "ee_quat": matrix_to_quat(R), "gripper": grip,
                             "engaged": state == engaged_state, "authority": auth}
            obs_parts += [p, R[..., :, 0], R[..., :, 1], grip]
            a = f[f"actions/{arm}"]
            Ra, pa = flat16_to_matrix(a["O_T_EE_cmd_world"][()])
            act_parts += [pa, Ra[..., :, 0], Ra[..., :, 1], a["gripper_cmd"][()].astype(float)[:, None]]
    for arm in arms:
        d = arm_data[arm]
        d["train_mask"] = d["engaged"] & (d["authority"] == AUTHORITY_HUMAN) if intervention else d["engaged"]
    s_t, s_rows, s_pos, s_quat, names = _read_scene(ep_dir / "scene.csv")
    idx = _nearest(s_t, t_ns)
    obj_pos, obj_quat = s_pos[idx], s_quat[idx]
    first = s_rows[0]
    seed_ok = str(first.get("seed")) == str(attrs.get("seed"))
    spawn = {"objects": [{"name": nm, "color": first.get(f"obj{i}_color"),
                          "x": float(first[f"obj{i}_x"]), "y": float(first[f"obj{i}_y"]), "z": float(first[f"obj{i}_z"]),
                          "yaw": float(first[f"obj{i}_spawn_yaw"]), "scale": float(first[f"obj{i}_scale"])}
                         for i, nm in enumerate(names)],
             "source": "scene.csv first row" if seed_ok else "scene.csv first row (seed mismatch)"}
    rate = attrs.get("rate_hz")
    dt = 1.0 / float(rate) if rate else float(np.median(np.diff(t_ns)) * 1e-9)
    prim = arm_data[primary_arm]
    success = attrs.get("success")
    return {
        "episode_id": str(attrs.get("episode_id", ep_dir.name)),
        "obs": np.concatenate(obs_parts + [obj_pos.reshape(len(t_ns), -1), obj_quat.reshape(len(t_ns), -1)], axis=1),
        "act": np.concatenate(act_parts, axis=1),
        "ee_pos": prim["ee_pos"], "ee_quat": prim["ee_quat"], "gripper": prim["gripper"],
        "obj_pos": obj_pos[:, 0], "obj_quat": obj_quat[:, 0],
        "dt": dt,
        "meta": {"operator": None, "tier": None, "spawn": spawn, "success": success == "success",
                 "outcome": success, "seed": attrs.get("seed"), "mode": attrs.get("mode"),
                 "intervention": intervention, "t_start_offset_s": float((t_ns[0] - s_t[0]) * 1e-9)},
        "arms": arm_data,
        "objects": {"names": names, "pos": obj_pos, "quat": obj_quat,
                    "scene_t_ns": s_t, "scene_pos": s_pos, "scene_quat": s_quat},
        "t_ns": t_ns,
    }


def load_teleop_cached(ep_dir: str | Path, cache_dir: str | Path | None = None, **kwargs) -> dict:
    """load_teleop_episode with an optional pickle cache keyed by folder name and loader kwargs."""
    if cache_dir is None:
        return load_teleop_episode(ep_dir, **kwargs)
    ep_dir = Path(ep_dir)
    key = "_".join(f"{k}-{v}" for k, v in sorted(kwargs.items())).replace("/", "").replace(" ", "")
    path = Path(cache_dir) / f"{ep_dir.name}{'_' + key if key else ''}.pkl"
    if path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    ep = load_teleop_episode(ep_dir, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(ep, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return ep


def load_teleop_dir(root: str | Path, split: str | Path | None = None, include_outcomes: tuple[str, ...] | None = None,
                    episode_file: str = "episode_policy.hdf5", cache_dir: str | Path | None = None, **kwargs) -> list[dict]:
    """All episode folders under root (or those listed in a split file), optionally filtered by outcome."""
    root = Path(root)
    ids = read_split(split) if split else sorted(d.name for d in root.iterdir() if (d / episode_file).exists())
    episodes = []
    for eid in ids:
        ep = load_teleop_cached(root / eid, cache_dir, episode_file=episode_file, **kwargs)
        if include_outcomes is None or ep["meta"]["outcome"] in include_outcomes:
            episodes.append(ep)
    if not episodes:
        raise FileNotFoundError(f"no episodes under {root}")
    return episodes
