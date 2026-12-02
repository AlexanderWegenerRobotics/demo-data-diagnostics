"""Loaders that turn source datasets into the common episode dict (see planning/03_conventions.md)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np
import yaml


@dataclass
class TeleopKeys:
    """HDF5 key candidates for teleop episodes; the first key present in a file is used."""

    proprio: list[str] = field(default_factory=lambda: ["observations/proprio", "obs/proprio", "proprio", "observations/qpos"])
    action: list[str] = field(default_factory=lambda: ["action", "actions"])
    object_pose: list[str] = field(default_factory=lambda: ["observations/object_poses", "observations/object_pose", "obs/object_poses", "object_poses", "object_pose", "scene/object_poses"])
    timestamp: list[str] = field(default_factory=lambda: ["timestamp", "timestamps", "observations/timestamp"])
    object_index: int = 0
    object_name: str | None = None
    quat_order: str = "wxyz"
    rot6d_layout: str = "columns"
    gripper_index: int = 9
    default_dt: float | None = None

    @classmethod
    def from_yaml(cls, path: str | Path | None) -> "TeleopKeys":
        if path is None:
            return cls()
        raw = yaml.safe_load(Path(path).read_text()) or {}
        names = {f.name for f in fields(cls)}
        unknown = set(raw) - names
        if unknown:
            raise ValueError(f"unknown key-map fields: {sorted(unknown)}")
        return cls(**raw)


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


def _first(group: h5py.Group, candidates: list[str]) -> np.ndarray | None:
    for key in candidates:
        if key in group and isinstance(group[key], h5py.Dataset):
            return np.asarray(group[key][()])
    return None


def _has_episode(group: h5py.Group, keys: TeleopKeys) -> bool:
    return any(k in group and isinstance(group[k], h5py.Dataset) for k in keys.proprio)


def _decode_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _load_meta(path: Path, group: h5py.Group) -> dict:
    meta: dict = {}
    for src in (group.file.attrs, group.attrs):
        for k, v in src.items():
            meta[k] = _decode_attr(v)
    for name in (f"{path.stem}.json", f"{path.stem}_meta.json", "meta.json", "episode_meta.json"):
        sidecar = path.parent / name
        if sidecar.exists():
            meta.update(json.loads(sidecar.read_text()))
            break
    return meta


def _find_objects(meta: Any) -> list | None:
    if isinstance(meta, dict):
        for key in ("objects", "spawn", "episode_config"):
            if key in meta:
                found = _find_objects(meta[key]) if key != "objects" else meta[key]
                if isinstance(found, list) and found:
                    return found
        for v in meta.values():
            found = _find_objects(v)
            if found:
                return found
    return None


def _spawn_from_meta(meta: dict, keys: TeleopKeys) -> dict | None:
    objects = _find_objects(meta)
    if not objects:
        return None
    entry = None
    if keys.object_name is not None:
        entry = next((o for o in objects if isinstance(o, dict) and keys.object_name in (o.get("object"), o.get("name"))), None)
    if entry is None and keys.object_index < len(objects):
        entry = objects[keys.object_index]
    if not isinstance(entry, dict):
        return None
    pos = entry.get("position") or entry.get("pos")
    if pos is None or len(pos) < 2:
        return None
    yaw = entry.get("yaw")
    if yaw is None and entry.get("quat") is not None:
        yaw = float(yaw_from_matrix(quat_to_matrix(np.asarray(entry["quat"]), keys.quat_order)))
    if yaw is None:
        return None
    return {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]) if len(pos) > 2 else None,
            "yaw": float(yaw), "scale": entry.get("scale"), "source": "meta"}


def _episode_from_group(path: Path, group: h5py.Group, episode_id: str, keys: TeleopKeys) -> dict:
    proprio = _first(group, keys.proprio).astype(float)
    act = _first(group, keys.action)
    obj = _first(group, keys.object_pose)
    if obj is None:
        raise KeyError(f"{path}:{group.name}: no object pose among {keys.object_pose}")
    obj = obj.astype(float)
    if obj.ndim == 3:
        obj = obj[:, keys.object_index]
    elif obj.ndim == 2 and obj.shape[1] > 7 and obj.shape[1] % 7 == 0:
        obj = obj[:, 7 * keys.object_index: 7 * keys.object_index + 7]
    ee_pos = proprio[:, 0:3]
    R_ee = rot6d_to_matrix(proprio[:, 3:9], keys.rot6d_layout)
    gripper = proprio[:, keys.gripper_index: keys.gripper_index + 1]
    obj_pos, obj_quat = obj[:, 0:3], obj[:, 3:7]
    if keys.quat_order == "xyzw":
        obj_quat = obj_quat[:, [3, 0, 1, 2]]
    ts = _first(group, keys.timestamp)
    if ts is not None and len(ts) > 1:
        dt = float(np.median(np.diff(ts.astype(float))))
    else:
        dt = _decode_attr(group.attrs.get("dt", group.file.attrs.get("dt", keys.default_dt)))
        if dt is None and "fps" in group.file.attrs:
            dt = 1.0 / float(group.file.attrs["fps"])
    raw_meta = _load_meta(path, group)
    spawn = _spawn_from_meta(raw_meta, keys)
    if spawn is None:
        R0 = quat_to_matrix(obj_quat[0])
        spawn = {"x": float(obj_pos[0, 0]), "y": float(obj_pos[0, 1]), "z": float(obj_pos[0, 2]),
                 "yaw": float(yaw_from_matrix(R0)), "scale": None, "source": "t0"}
    success = raw_meta.get("success")
    return {
        "episode_id": episode_id,
        "obs": np.concatenate([proprio, obj], axis=1),
        "act": None if act is None else act.astype(float),
        "ee_pos": ee_pos,
        "ee_quat": matrix_to_quat(R_ee),
        "gripper": gripper,
        "obj_pos": obj_pos,
        "obj_quat": obj_quat,
        "dt": None if dt is None else float(dt),
        "meta": {"operator": raw_meta.get("operator"), "tier": None, "spawn": spawn,
                 "success": None if success is None else bool(success)},
    }


def load_teleop_hdf5(root: str | Path, keys: TeleopKeys | None = None) -> list[dict]:
    """Load every teleop episode under `root` (one episode per file, or several groups per file)."""
    keys = keys or TeleopKeys()
    root = Path(root)
    files = sorted([root] if root.is_file() else [*root.rglob("*.hdf5"), *root.rglob("*.h5")])
    episodes: list[dict] = []
    for path in files:
        with h5py.File(path, "r") as f:
            if _has_episode(f, keys):
                episodes.append(_episode_from_group(path, f, str(path.relative_to(root.parent if root.is_file() else root).with_suffix("")), keys))
                continue
            parent = f["data"] if "data" in f else f
            for name in sorted(parent.keys(), key=lambda s: (len(s), s)):
                g = parent[name]
                if isinstance(g, h5py.Group) and _has_episode(g, keys):
                    episodes.append(_episode_from_group(path, g, f"{path.stem}/{name}", keys))
    if not episodes:
        raise FileNotFoundError(f"no teleop episodes found under {root} with proprio keys {keys.proprio}")
    return episodes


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
