import json
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diagnostics import coverage as cov
from diagnostics.io import load_teleop_hdf5, matrix_to_quat, quat_to_matrix, rot6d_to_matrix
from experiments import c1_knn_coverage


def _write_episode(path: Path, spawn: tuple[float, float, float], rng: np.random.Generator, with_meta: bool) -> None:
    T = 120
    s = np.linspace(0, 1, T)[:, None]
    home = np.array([0.4, 0.0, 0.5])
    target = np.array([spawn[0], spawn[1], 0.05])
    ee = home + (target + [0, 0, 0.1] - home) * np.minimum(2 * s, 1)
    R = np.tile(np.diag([1.0, -1.0, -1.0]), (T, 1, 1))
    r6 = np.concatenate([R[:, :, 0], R[:, :, 1]], axis=1)
    grip = (s > 0.6).astype(float)
    proprio = np.concatenate([ee, r6, grip], axis=1)
    obj = np.tile(np.r_[target, np.cos(spawn[2] / 2), 0, 0, np.sin(spawn[2] / 2)], (T, 1))
    obj[:, :3] += rng.normal(0, 1e-4, (T, 3))
    with h5py.File(path, "w") as f:
        f["observations/proprio"] = proprio
        f["observations/object_poses"] = obj[:, None, :]
        f["action"] = proprio
        f["timestamp"] = np.arange(T) * 0.05
    if with_meta:
        meta = {"seed": 1, "objects": [{"object": "object_1", "position": list(target), "yaw": spawn[2], "scale": 1.0}]}
        path.with_suffix(".json").write_text(json.dumps(meta))


def test_rotation_roundtrip():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(50, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    R = quat_to_matrix(q)
    assert np.allclose(matrix_to_quat(R), q, atol=1e-8)
    r6 = np.concatenate([R[:, :, 0], R[:, :, 1]], axis=1)
    assert np.allclose(rot6d_to_matrix(r6), R, atol=1e-8)


def test_knn_leave_one_out():
    pool = np.array([[0.0], [1.0], [3.0]])
    g = np.arange(3)
    d = cov.knn_mean_distance(pool, pool, 1, np.array([1.0]), pool_groups=g, query_groups=g)
    assert np.allclose(d, [1, 1, 2])


def test_c1_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    data = tmp_path / "data"
    data.mkdir()
    for i in range(60):
        x, y = rng.uniform(0.3, 0.45), rng.uniform(-0.2, 0.2)
        _write_episode(data / f"ep_{i:03d}.hdf5", (x, y, rng.uniform(-0.5, 0.5)), rng, with_meta=i % 2 == 0)
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump({"spawn": {"x_range": [0.3, 0.6], "y_range": [-0.2, 0.2], "yaw_range": [-0.5, 0.5], "z": 0.05}}))
    eps = load_teleop_hdf5(data)
    assert len(eps) == 60
    assert {e["meta"]["spawn"]["source"] for e in eps} == {"meta", "t0"}
    sp = cov.spawn_points(eps)
    assert np.all(sp[:, 0] <= 0.45 + 1e-3)
    st = cov.episode_states(eps[0])
    assert st.shape == (120, 5)
    assert abs(st[-1, 2] - 0.1) < 1e-3
    out = tmp_path / "res.json"
    grid = tmp_path / "grid.yaml"
    r = c1_knn_coverage.main([str(data), str(spec), "--out", str(out), "--grid", str(grid)])
    entries = yaml.safe_load(grid.read_text())
    assert len(entries) == 25 and set(entries[0]) == {"object", "position", "yaw", "scale"}
    unc = set(r["metrics"]["uncovered_cells"])
    far = {c["grid_index"] for c in r["per_item"] if c["x"] > 0.5}
    near = {c["grid_index"] for c in r["per_item"] if c["x"] < 0.42 and abs(c["y"]) < 0.15}
    assert far <= unc
    assert not (near & unc)
