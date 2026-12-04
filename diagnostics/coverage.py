"""Coverage diagnostics: kNN density over the task spec (cheap version) and over gripper-relative states."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from diagnostics.io import quat_to_matrix, yaw_from_matrix

TWO_PI = 2 * np.pi


def load_spec(path: str | Path) -> dict:
    spec = yaml.safe_load(Path(path).read_text())
    spawn = spec.get("spawn", spec)
    for name in ("x_range", "y_range", "yaw_range"):
        r = spawn.get(name)
        if r is None or len(r) != 2 or any(v is None for v in r):
            raise ValueError(f"{path}: spawn.{name} must be [lo, hi]; copy it from the simulator task yaml")
    return spec


def spec_ranges(spec: dict) -> np.ndarray:
    s = spec.get("spawn", spec)
    return np.array([s["x_range"], s["y_range"], s["yaw_range"]], dtype=float)


def yaw_period(spec: dict) -> float:
    """Yaw period after the object's rotational symmetry (spec key `yaw_symmetry`, default 1)."""
    return TWO_PI / int(spec.get("diagnostics", {}).get("yaw_symmetry", 1))


def feasible(spec: dict, xy: np.ndarray) -> np.ndarray:
    """False where (x, y) lies inside a circular exclusion zone of the spec (`spawn.exclusions`)."""
    xy = np.asarray(xy, float)[..., :2]
    ok = np.ones(xy.shape[:-1], bool)
    for ex in spec.get("spawn", spec).get("exclusions", []) or []:
        ok &= np.linalg.norm(xy - np.asarray(ex["center"], float), axis=-1) >= float(ex["radius"])
    return ok


def sample_spec(spec: dict | str | Path, n: int, seed: int = 0) -> np.ndarray:
    """Uniform samples [n, 3] of (x, y, yaw) from the spec ranges, rejecting exclusion zones."""
    if not isinstance(spec, dict):
        spec = load_spec(spec)
    r = spec_ranges(spec)
    rng = np.random.default_rng(seed)
    out = np.empty((0, 3))
    while len(out) < n:
        s = rng.uniform(r[:, 0], r[:, 1], size=(2 * n, 3))
        out = np.concatenate([out, s[feasible(spec, s)]])
    return out[:n]


def spec_grid(spec: dict, nx: int, ny: int, yaw: float = 0.0) -> np.ndarray:
    """Cell-centred nx*ny grid over the x/y ranges at a fixed yaw, ordered x-major then y."""
    r = spec_ranges(spec)
    xs = r[0, 0] + (np.arange(nx) + 0.5) * (r[0, 1] - r[0, 0]) / nx
    ys = r[1, 0] + (np.arange(ny) + 0.5) * (r[1, 1] - r[1, 0]) / ny
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), np.full(X.size, yaw)], axis=1)


def grid_entries(spec: dict, points: np.ndarray, object_name: str = "object_1") -> list[dict]:
    z = float(spec.get("spawn", spec).get("z", 0.0))
    return [{"object": object_name, "position": [float(x), float(y), z], "yaw": float(yaw), "scale": 1.0}
            for x, y, yaw in points]


def wrap(a: np.ndarray, period: float = TWO_PI) -> np.ndarray:
    return (a + period / 2) % period - period / 2


def spawn_metric(spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-dim scale and periods for (x, y, yaw). Yaw is scaled by its period, or by the spec width if smaller."""
    r = spec_ranges(spec)
    width = r[:, 1] - r[:, 0]
    period = yaw_period(spec)
    scale = np.array([width[0], width[1], min(width[2], period)])
    scale = np.where(scale > 0, scale, np.inf)
    return scale, np.array([0.0, 0.0, period])


def knn_mean_distance(pool: np.ndarray, queries: np.ndarray, k: int, scale: np.ndarray,
                      periods: np.ndarray | None = None, pool_groups: np.ndarray | None = None,
                      query_groups: np.ndarray | None = None, max_elems: int = 2 * 10**7) -> np.ndarray:
    """Mean distance to the k nearest pool points in scaled coordinates.

    periods[d] > 0 marks dimension d as periodic with that period. Pool points sharing a group id
    with the query are excluded (leave-one-out). Chunked so memory stays at ~max_elems floats.
    """
    pool = np.asarray(pool, float)
    queries = np.asarray(queries, float)
    periods = np.zeros(pool.shape[1]) if periods is None else np.asarray(periods, float)
    per = periods > 0
    chunk = max(1, max_elems // max(1, pool.shape[0] * pool.shape[1]))
    out = np.empty(len(queries))
    for s in range(0, len(queries), chunk):
        q = queries[s:s + chunk]
        dist = np.zeros((len(q), len(pool)))
        for d in range(pool.shape[1]):
            if not np.isfinite(scale[d]):
                continue
            diff = q[:, d, None] - pool[None, :, d]
            if per[d]:
                diff = wrap(diff, periods[d])
            dist += (diff / scale[d]) ** 2
        np.sqrt(dist, out=dist)
        if pool_groups is not None and query_groups is not None:
            dist[query_groups[s:s + chunk, None] == pool_groups[None, :]] = np.inf
        kk = min(k, dist.shape[1])
        out[s:s + chunk] = np.partition(dist, kk - 1, axis=1)[:, :kk].mean(axis=1)
    return out


def knn_density(*args, eps: float = 1e-9, **kwargs) -> np.ndarray:
    return 1.0 / (knn_mean_distance(*args, **kwargs) + eps)


def spawn_points(episodes: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """All object spawns (x, y, yaw) [N, 3] and the index of the episode each came from."""
    pts, ep_idx = [], []
    for i, e in enumerate(episodes):
        sp = e["meta"]["spawn"]
        for o in sp.get("objects", [sp]):
            pts.append([o["x"], o["y"], o["yaw"]])
            ep_idx.append(i)
    return np.array(pts, float), np.array(ep_idx)


def relative_states(ee_pos: np.ndarray, ee_quat: np.ndarray, gripper: np.ndarray,
                    obj_pos: np.ndarray, obj_quat: np.ndarray) -> np.ndarray:
    """[..., 5]: object position in the EE frame, object yaw relative to EE yaw about EE z, gripper.

    ee_* are [T, ...]; obj_* may carry an extra object axis [T, n, ...], which is broadcast.
    """
    R_ee = quat_to_matrix(ee_quat)
    R_obj = quat_to_matrix(obj_quat)
    if obj_pos.ndim == 3:
        R_ee = R_ee[:, None]
        ee_pos = ee_pos[:, None]
        gripper = np.asarray(gripper).reshape(len(gripper), 1, -1)
        gripper = np.broadcast_to(gripper, obj_pos.shape[:2] + (gripper.shape[-1],))
    rel_pos = np.einsum("...ji,...j->...i", R_ee, obj_pos - ee_pos)
    rel_R = np.einsum("...ji,...jk->...ik", R_ee, R_obj)
    rel_yaw = yaw_from_matrix(rel_R)
    g = np.asarray(gripper)[..., :1]
    return np.concatenate([rel_pos, rel_yaw[..., None], g], axis=-1)


def episode_arm_states(ep: dict, arm: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For one arm: states of all objects [T, n, 5], index of the nearest object [T], and the training-frame mask [T]."""
    a = ep["arms"][arm]
    obj = ep["objects"]
    st = relative_states(a["ee_pos"], a["ee_quat"], a["gripper"], obj["pos"], obj["quat"])
    nearest = np.argmin(np.linalg.norm(obj["pos"] - a["ee_pos"][:, None], axis=-1), axis=1)
    return st, nearest, a["train_mask"]


def state_metric(period: float) -> tuple[np.ndarray, np.ndarray]:
    periods = np.array([0.0, 0.0, 0.0, period, 0.0])
    return periods, np.array([False, False, False, True, False])


def state_scale(pool: np.ndarray, period: float) -> np.ndarray:
    """Robust per-dim scale (IQR/1.349); yaw uses the std of a uniform angle over its period."""
    q75, q25 = np.percentile(pool, [75, 25], axis=0)
    s = (q75 - q25) / 1.349
    s[3] = period / np.sqrt(12)
    return np.where(s > 1e-6, s, 1.0)


def first_train_index(mask: np.ndarray) -> int:
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else 0


def home_pose(episodes: list[dict], arm: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Mean EE pose and gripper of one arm at its first training frame across episodes."""
    t0 = [first_train_index(e["arms"][arm]["train_mask"]) for e in episodes]
    a = [e["arms"][arm] for e in episodes]
    pos = np.mean([x["ee_pos"][t] for x, t in zip(a, t0)], axis=0)
    q = np.array([x["ee_quat"][t] for x, t in zip(a, t0)])
    q = q * np.sign(q @ q[0])[:, None]
    quat = q.mean(axis=0)
    quat /= np.linalg.norm(quat)
    grip = float(np.mean([x["gripper"][t, 0] for x, t in zip(a, t0)]))
    return pos, quat, grip


def placed_object_states(points: np.ndarray, z: float, home: tuple[np.ndarray, np.ndarray, float]) -> np.ndarray:
    """Gripper-relative states [n, 5] for objects placed at (x, y, yaw) with the EE at the home pose."""
    pos, quat, grip = home
    n = len(points)
    obj_pos = np.column_stack([points[:, 0], points[:, 1], np.full(n, z)])
    half = points[:, 2] / 2
    obj_quat = np.column_stack([np.cos(half), np.zeros(n), np.zeros(n), np.sin(half)])
    return relative_states(np.tile(pos, (n, 1)), np.tile(quat, (n, 1)), np.full((n, 1), grip), obj_pos, obj_quat)


def uncovered_threshold(train_density: np.ndarray, percentile: float = 10.0) -> float:
    return float(np.percentile(train_density, percentile))


def finger_yaw(ee_quat: np.ndarray) -> np.ndarray:
    """Yaw of the EE y axis (finger axis) projected on the table."""
    y = quat_to_matrix(ee_quat)[..., :, 1]
    return np.arctan2(y[..., 1], y[..., 0])


def trajectory_states(ep: dict, arm: str, obj_period: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-timestep state [T, 9] of one arm and its periods [9].

    EE position (3), finger yaw (period pi), gripper width, nearest object's position in the EE
    frame (3) and its yaw relative to the EE (period obj_period).
    """
    a = ep["arms"][arm]
    st, nearest, _ = episode_arm_states(ep, arm)
    rel = st[np.arange(len(st)), nearest]
    states = np.column_stack([a["ee_pos"], finger_yaw(a["ee_quat"]), a["gripper"][:, 0], rel[:, :4]])
    periods = np.array([0, 0, 0, np.pi, 0, 0, 0, 0, obj_period], float)
    return states, periods


def robust_scale(pool: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Per-dim IQR/1.349; periodic dims use the std of a uniform angle over their period."""
    q75, q25 = np.percentile(pool, [75, 25], axis=0)
    s = (q75 - q25) / 1.349
    per = periods > 0
    s[per] = periods[per] / np.sqrt(12)
    return np.where(s > 1e-6, s, 1.0)


def phase_config(spec: dict) -> dict:
    ph = spec.get("phases")
    if not ph:
        raise ValueError("spec has no `phases:` block")
    return ph


def phase_labels(ep: dict, arm: str, arm_index: int, ph: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phase label per timestep, distance to the nearest object, and gripper-open flag.

    Follows the spec's `phases` block: objects are sampled from the raw scene log at the first
    scene row at or after each frame, only objects on the table count, the gripper is open when
    the commanded width exceeds `gripper_open_cmd`, open frames are bucketed by xy distance,
    closed frames get `closed_label`, open frames with no object on the table `none_label`.
    """
    o = ep["objects"]
    idx = np.clip(np.searchsorted(o["scene_t_ns"], ep["t_ns"]), 0, len(o["scene_t_ns"]) - 1)
    xyz = o["scene_pos"][idx]
    on = (xyz[..., 2] < ph["table_z_max"]) & (xyz[..., 0] < ph["table_x_max"])
    ee = ep["arms"][arm]["ee_pos"]
    d = np.linalg.norm(xyz[..., :2] - ee[:, None, :2], axis=-1)
    d[~on] = np.inf
    dist = d.min(axis=1)
    cmd = ep["act"][:, arm_index * ph["act_dims_per_arm"] + ph["gripper_cmd_index"]]
    is_open = cmd > ph["gripper_open_cmd"]
    labels = np.full(len(dist), ph["none_label"], dtype=object)
    for b in ph["buckets"]:
        labels[is_open & (dist >= b["lo"]) & (dist < b["hi"])] = b["name"]
    labels[~is_open] = ph["closed_label"]
    return labels, dist, is_open
