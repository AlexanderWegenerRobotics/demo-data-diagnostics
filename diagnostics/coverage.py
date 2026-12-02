"""Coverage diagnostics: kNN density over the task spec (cheap version) and over gripper-relative states."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from diagnostics.io import quat_to_matrix, yaw_from_matrix

SPAWN_DIMS = ("x", "y", "yaw")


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


def sample_spec(spec: dict | str | Path, n: int, seed: int = 0) -> np.ndarray:
    """Uniform samples [n, 3] of (x, y, yaw) from the spec ranges."""
    if not isinstance(spec, dict):
        spec = load_spec(spec)
    r = spec_ranges(spec)
    rng = np.random.default_rng(seed)
    return rng.uniform(r[:, 0], r[:, 1], size=(n, 3))


def spec_grid(spec: dict, nx: int, ny: int, yaw: float = 0.0) -> np.ndarray:
    """Cell-centred nx*ny grid over the x/y ranges at a fixed yaw, ordered x-major then y."""
    r = spec_ranges(spec)
    xs = r[0, 0] + (np.arange(nx) + 0.5) * (r[0, 1] - r[0, 0]) / nx
    ys = r[1, 0] + (np.arange(ny) + 0.5) * (r[1, 1] - r[1, 0]) / ny
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), np.full(X.size, yaw)], axis=1)


def grid_entries(spec: dict, points: np.ndarray, object_name: str = "object_1") -> list[dict]:
    s = spec.get("spawn", spec)
    z = float(s.get("z", 0.0))
    return [{"object": object_name, "position": [float(x), float(y), z], "yaw": float(yaw), "scale": 1.0}
            for x, y, yaw in points]


def wrap_angle(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def spawn_metric(spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-dim scale and periodic mask for (x, y, yaw); a fixed-yaw spec gets a zero weight on yaw."""
    r = spec_ranges(spec)
    width = r[:, 1] - r[:, 0]
    scale = np.where(width > 0, width, np.inf)
    periodic = np.array([False, False, True])
    return scale, periodic


def knn_mean_distance(pool: np.ndarray, queries: np.ndarray, k: int, scale: np.ndarray,
                      periodic: np.ndarray | None = None, pool_groups: np.ndarray | None = None,
                      query_groups: np.ndarray | None = None, chunk: int = 2048) -> np.ndarray:
    """Mean distance to the k nearest pool points in scaled coordinates.

    Pool points sharing a group id with the query (e.g. the same episode) are excluded,
    which gives leave-one-out densities for training points.
    """
    pool = np.asarray(pool, float)
    queries = np.asarray(queries, float)
    periodic = np.zeros(pool.shape[1], bool) if periodic is None else periodic
    out = np.empty(len(queries))
    for s in range(0, len(queries), chunk):
        q = queries[s:s + chunk]
        d = q[:, None, :] - pool[None, :, :]
        if periodic.any():
            d[..., periodic] = wrap_angle(d[..., periodic])
        d = d / scale
        dist = np.sqrt(np.sum(d * d, axis=-1))
        if pool_groups is not None and query_groups is not None:
            dist[query_groups[s:s + chunk, None] == pool_groups[None, :]] = np.inf
        kk = min(k, dist.shape[1])
        part = np.partition(dist, kk - 1, axis=1)[:, :kk]
        out[s:s + chunk] = part.mean(axis=1)
    return out


def knn_density(*args, eps: float = 1e-9, **kwargs) -> np.ndarray:
    return 1.0 / (knn_mean_distance(*args, **kwargs) + eps)


def spawn_points(episodes: list[dict]) -> np.ndarray:
    return np.array([[e["meta"]["spawn"]["x"], e["meta"]["spawn"]["y"], e["meta"]["spawn"]["yaw"]] for e in episodes])


def ee_relative_states(ee_pos: np.ndarray, ee_quat: np.ndarray, gripper: np.ndarray,
                       obj_pos: np.ndarray, obj_quat: np.ndarray) -> np.ndarray:
    """[T, 5]: object position in the EE frame, object yaw relative to EE yaw (about EE z), gripper."""
    R_ee = quat_to_matrix(ee_quat)
    R_obj = quat_to_matrix(obj_quat)
    rel_pos = np.einsum("tji,tj->ti", R_ee, obj_pos - ee_pos)
    rel_yaw = yaw_from_matrix(np.einsum("tji,tjk->tik", R_ee, R_obj))
    return np.concatenate([rel_pos, rel_yaw[:, None], np.asarray(gripper).reshape(len(ee_pos), -1)[:, :1]], axis=1)


def episode_states(ep: dict, stride: int = 1) -> np.ndarray:
    return ee_relative_states(ep["ee_pos"], ep["ee_quat"], ep["gripper"], ep["obj_pos"], ep["obj_quat"])[::stride]


STATE_PERIODIC = np.array([False, False, False, True, False])


def state_scale(pool: np.ndarray) -> np.ndarray:
    """Robust per-dim scale (IQR/1.349) of the state pool; yaw uses its circular spread."""
    q75, q25 = np.percentile(pool, [75, 25], axis=0)
    s = (q75 - q25) / 1.349
    s[3] = max(np.sqrt(-2 * np.log(np.abs(np.mean(np.exp(1j * pool[:, 3]))) + 1e-12)), 1e-3)
    return np.where(s > 1e-6, s, 1.0)


def home_pose(episodes: list[dict]) -> tuple[np.ndarray, np.ndarray, float]:
    """Mean EE pose and gripper at t=0 across episodes."""
    pos = np.mean([e["ee_pos"][0] for e in episodes], axis=0)
    q = np.array([e["ee_quat"][0] for e in episodes])
    q = q * np.sign(q @ q[0])[:, None]
    quat = q.mean(axis=0)
    quat /= np.linalg.norm(quat)
    grip = float(np.mean([e["gripper"][0, 0] for e in episodes]))
    return pos, quat, grip


def grid_query_states(points: np.ndarray, z: float, home: tuple[np.ndarray, np.ndarray, float]) -> np.ndarray:
    """Gripper-relative states for objects placed at (x, y, yaw) with the EE at the home pose."""
    pos, quat, grip = home
    n = len(points)
    obj_pos = np.column_stack([points[:, 0], points[:, 1], np.full(n, z)])
    half = points[:, 2] / 2
    obj_quat = np.column_stack([np.cos(half), np.zeros(n), np.zeros(n), np.sin(half)])
    return ee_relative_states(np.tile(pos, (n, 1)), np.tile(quat, (n, 1)), np.full((n, 1), grip), obj_pos, obj_quat)


def uncovered_threshold(train_density: np.ndarray, percentile: float = 10.0) -> float:
    return float(np.percentile(train_density, percentile))
