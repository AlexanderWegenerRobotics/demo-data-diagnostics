import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diagnostics import coverage as cov
from diagnostics.io import flat16_to_matrix, load_teleop_dir, matrix_to_quat, quat_to_matrix, rot6d_to_matrix
from experiments import c1_knn_coverage

T = 80
ARMS = ("arm_left", "arm_right")
HOME = {"arm_left": np.array([0.95, 0.38, 1.12]), "arm_right": np.array([0.95, -0.30, 1.15])}
R_DOWN = np.diag([1.0, -1.0, -1.0])


def _flat16(pos: np.ndarray, R: np.ndarray) -> np.ndarray:
    M = np.tile(np.eye(4), (len(pos), 1, 1))
    M[:, :3, :3] = R
    M[:, :3, 3] = pos
    return np.swapaxes(M, -1, -2).reshape(len(pos), 16)


def _write_episode(d: Path, eid: str, spawns: list[tuple[float, float, float]], seed: int) -> None:
    d.mkdir(parents=True)
    t0 = 1_000_000_000_000 + seed * 10**11
    ts = t0 + np.arange(T) * 50_000_000
    s = np.linspace(0, 1, T)[:, None]
    with h5py.File(d / "episode_policy.hdf5", "w") as f:
        f.attrs.update({"episode_id": eid, "seed": str(seed), "mode": "1", "rate_hz": 20.0, "success": "success"})
        f["observations/timestamp_ns"] = ts
        for arm, k in zip(ARMS, (2, 0)):
            target = np.array([spawns[k][0], spawns[k][1], 0.825])
            pos = HOME[arm] + (target - HOME[arm]) * np.minimum(2 * s, 1)
            flat = _flat16(pos, np.tile(R_DOWN, (T, 1, 1)))
            g = f.create_group(f"observations/{arm}")
            g["O_T_EE_world"] = flat
            g["gripper_width"] = np.where(s[:, 0] > 0.6, 0.03, 0.08)
            g["state"] = np.where(np.arange(T) >= 5, 4, 1)
            a = f.create_group(f"actions/{arm}")
            a["O_T_EE_cmd_world"] = flat
            a["gripper_cmd"] = np.zeros(T)
    cols = ["time", "wall_clock_ns", "mode", "seed", "n_objects"]
    for i in range(4):
        cols += [f"obj{i}_{c}" for c in ("name", "color", "x", "y", "z", "qw", "qx", "qy", "qz", "spawn_yaw", "scale")]
    rows = []
    for j, t in enumerate(np.r_[t0 - 2 * 10**9, ts]):
        r = [f"{j * 0.05:.3f}", str(int(t)), "1", str(seed), "4"]
        for i, (x, y, yaw) in enumerate(spawns):
            r += [f"object_{i + 1}", "red" if i < 2 else "blue", f"{x:.6f}", f"{y:.6f}", "0.725",
                  f"{np.cos(yaw / 2):.6f}", "0", "0", f"{np.sin(yaw / 2):.6f}", f"{yaw:.6f}", "1.0"]
        rows.append(";".join(r))
    (d / "scene.csv").write_text(";".join(cols) + "\n" + "\n".join(rows) + "\n")


def test_rotation_roundtrip():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(50, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    R = quat_to_matrix(q)
    assert np.allclose(matrix_to_quat(R), q, atol=1e-8)
    assert np.allclose(rot6d_to_matrix(np.concatenate([R[:, :, 0], R[:, :, 1]], axis=1)), R, atol=1e-8)
    p = rng.normal(size=(50, 3))
    R2, p2 = flat16_to_matrix(_flat16(p, R))
    assert np.allclose(R2, R) and np.allclose(p2, p)


def test_knn_leave_one_out_and_period():
    pool = np.array([[0.0], [1.0], [3.0]])
    g = np.arange(3)
    d = cov.knn_mean_distance(pool, pool, 1, np.array([1.0]), pool_groups=g, query_groups=g)
    assert np.allclose(d, [1, 1, 2])
    d = cov.knn_mean_distance(np.array([[0.05]]), np.array([[np.pi / 2 - 0.05]]), 1, np.array([1.0]), np.array([np.pi / 2]))
    assert np.isclose(d[0], 0.1)


def test_feasible_and_sampling():
    spec = {"spawn": {"x_range": [0, 1], "y_range": [0, 1], "yaw_range": [0, 1], "exclusions": [{"center": [1, 1], "radius": 0.5}]}}
    s = cov.sample_spec(spec, 500)
    assert len(s) == 500 and cov.feasible(spec, s).all()


def test_c1_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    data = tmp_path / "avatar"
    for i in range(40):
        spawns = [(rng.uniform(0.45, 0.6), rng.uniform(-0.3, 0.3), rng.uniform(0, 2 * np.pi)) for _ in range(4)]
        _write_episode(data / f"{i:03d}", f"{i:03d}", spawns, i)
    (tmp_path / "train.txt").write_text("\n".join(f"{i:03d}" for i in range(40)))
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump({"spawn": {"x_range": [0.45, 0.78], "y_range": [-0.3, 0.3], "yaw_range": [0, 6.2832], "z": 0.725,
                                              "exclusions": [{"name": "bin", "center": [0.86, 0.0], "radius": 0.12}]},
                                    "diagnostics": {"yaw_symmetry": 4}}))
    eps = load_teleop_dir(data, tmp_path / "train.txt")
    assert len(eps) == 40 and eps[0]["meta"]["spawn"]["source"] == "scene.csv first row"
    st, near, mask = cov.episode_arm_states(eps[0], "arm_right")
    assert st.shape == (T, 4, 5) and near[-1] == 0 and not mask[:5].any()
    assert np.allclose(st[-1, 0, :3], [0, 0, 0.1], atol=1e-6)
    out, grid = tmp_path / "res.json", tmp_path / "grid.yaml"
    r = c1_knn_coverage.main([str(data), str(spec), "--split", str(tmp_path / "train.txt"), "--out", str(out), "--grid", str(grid)])
    entries = yaml.safe_load(grid.read_text())["entries"]
    assert len(entries) == 25 and set(entries[0]) == {"object", "position", "yaw", "scale"}
    by_idx = {c["grid_index"]: c for c in r["per_item"]}
    far = {i for i, c in by_idx.items() if c["x"] > 0.66 and not c["excluded"]}
    near_ = {i for i, c in by_idx.items() if c["x"] < 0.56 and abs(c["y"]) < 0.2}
    assert far and far <= set(r["metrics"]["uncovered_cells"])
    assert not (near_ & set(r["metrics"]["uncovered_cells"]))
    assert r["metrics"]["n_excluded_cells"] >= 1
