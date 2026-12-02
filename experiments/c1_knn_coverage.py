"""C1: kNN coverage density of teleop sorting episodes over the spawn spec and over gripper-relative states."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diagnostics import coverage as cov
from diagnostics.io import TeleopKeys, load_teleop_hdf5


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hdf5_dir")
    p.add_argument("spec")
    p.add_argument("--keys", default=None, help="yaml overriding TeleopKeys fields")
    p.add_argument("--grid", default=None, help="grid yaml (B1 format); written from the spec if missing")
    p.add_argument("--nx", type=int, default=5)
    p.add_argument("--ny", type=int, default=5)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n-spec", type=int, default=2000)
    p.add_argument("--percentile", type=float, default=10.0)
    p.add_argument("--stride", type=int, default=0, help="state subsampling; 0 = auto (pool <= 30k)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/c1_knn_coverage.json")
    a = p.parse_args(argv)

    spec = cov.load_spec(a.spec)
    episodes = load_teleop_hdf5(a.hdf5_dir, TeleopKeys.from_yaml(a.keys))
    n_ep = len(episodes)
    if n_ep <= a.k:
        raise ValueError(f"need more than k={a.k} episodes, got {n_ep}")

    grid_path = Path(a.grid) if a.grid else None
    if grid_path and grid_path.exists():
        entries = yaml.safe_load(grid_path.read_text())
        grid = np.array([[e["position"][0], e["position"][1], e.get("yaw", 0.0)] for e in entries], float)
    else:
        grid = cov.spec_grid(spec, a.nx, a.ny, 0.0)
        if grid_path:
            grid_path.parent.mkdir(parents=True, exist_ok=True)
            grid_path.write_text(yaml.safe_dump(cov.grid_entries(spec, grid), sort_keys=False))

    spawns = cov.spawn_points(episodes)
    sources = [e["meta"]["spawn"]["source"] for e in episodes]
    scale, periodic = cov.spawn_metric(spec)
    ranges = cov.spec_ranges(spec)
    ids = np.arange(n_ep)
    dens_train = cov.knn_density(spawns, spawns, a.k, scale, periodic, ids, ids)
    thr = cov.uncovered_threshold(dens_train, a.percentile)
    dens_grid = cov.knn_density(spawns, grid, a.k, scale, periodic)
    samples = cov.sample_spec(spec, a.n_spec, a.seed)
    dens_samples = cov.knn_density(spawns, samples, a.k, scale, periodic)

    xy_scale = scale.copy()
    xy_scale[2] = np.inf
    dens_train_xy = cov.knn_density(spawns, spawns, a.k, xy_scale, periodic, ids, ids)
    thr_xy = cov.uncovered_threshold(dens_train_xy, a.percentile)
    dens_grid_xy = cov.knn_density(spawns, grid, a.k, xy_scale, periodic)
    mx, my = np.meshgrid(np.linspace(*ranges[0], 80), np.linspace(*ranges[1], 80), indexing="xy")
    mesh = np.column_stack([mx.ravel(), my.ravel(), np.zeros(mx.size)])
    dens_mesh_xy = cov.knn_density(spawns, mesh, a.k, xy_scale, periodic).reshape(mx.shape)

    total_T = sum(len(e["ee_pos"]) for e in episodes)
    stride = a.stride or max(1, int(np.ceil(total_T / 30000)))
    per_ep_states = [cov.episode_states(e, stride) for e in episodes]
    pool = np.concatenate(per_ep_states)
    groups = np.concatenate([np.full(len(s), i) for i, s in enumerate(per_ep_states)])
    s_scale = cov.state_scale(pool)
    dens_traj = cov.knn_density(pool, pool, a.k, s_scale, cov.STATE_PERIODIC, groups, groups)
    home = cov.home_pose(episodes)
    z_spawn = spec.get("spawn", spec).get("z")
    if z_spawn is None:
        z_spawn = float(np.median([e["obj_pos"][0, 2] for e in episodes]))
    q_grid = cov.grid_query_states(grid, z_spawn, home)
    dens_grid_b = cov.knn_density(pool, q_grid, a.k, s_scale, cov.STATE_PERIODIC)
    q_train0 = np.array([s[0] for s in per_ep_states])
    dens_train_b0 = cov.knn_density(pool, q_train0, a.k, s_scale, cov.STATE_PERIODIC, groups, ids)
    thr_b = cov.uncovered_threshold(dens_train_b0, a.percentile)

    nx, ny = (a.nx, a.ny) if not (grid_path and grid_path.exists()) else (None, None)
    cells = []
    for i, (g, d, dxy, db) in enumerate(zip(grid, dens_grid, dens_grid_xy, dens_grid_b)):
        cell = {"grid_index": i, "x": float(g[0]), "y": float(g[1]), "yaw": float(g[2]),
                "density_spawn": float(d), "density_spawn_xy": float(dxy), "density_state_home": float(db),
                "uncovered": bool(d < thr), "uncovered_xy": bool(dxy < thr_xy), "uncovered_state": bool(db < thr_b)}
        if nx:
            cell["ix"], cell["iy"] = i // ny, i % ny
        cells.append(cell)

    per_episode = [{"episode_id": e["episode_id"], "spawn": {k: e["meta"]["spawn"][k] for k in ("x", "y", "z", "yaw")},
                    "spawn_source": e["meta"]["spawn"]["source"], "density_spawn_loo": float(dt_),
                    "density_state_traj_median": float(np.median(dens_traj[groups == i]))}
                   for i, (e, dt_) in enumerate(zip(episodes, dens_train))]

    in_range = np.all((spawns >= ranges[:, 0] - 1e-9) & (spawns <= ranges[:, 1] + 1e-9), axis=1)
    occ, _, _ = np.histogram2d(spawns[:, 0], spawns[:, 1], bins=[a.nx, a.ny], range=ranges[:2].tolist())
    result = {
        "experiment": "c1_knn_coverage",
        "date": dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {"hdf5_dir": str(a.hdf5_dir), "spec": str(a.spec), "keys": a.keys, "grid": a.grid,
                   "k": a.k, "n_spec": a.n_spec, "percentile": a.percentile, "stride": stride, "seed": a.seed,
                   "spec_ranges": {"x": ranges[0].tolist(), "y": ranges[1].tolist(), "yaw": ranges[2].tolist()},
                   "spawn_metric": "euclidean on (x,y,yaw)/spec width, yaw wrapped; density = 1/mean kNN dist",
                   "state_metric": "euclidean on [obj pos in EE frame, rel yaw, gripper]/robust pool scale, yaw wrapped",
                   "state_scale": s_scale.tolist(), "home_pose": {"pos": home[0].tolist(), "quat_wxyz": home[1].tolist(), "gripper": home[2]},
                   "z_spawn": float(z_spawn)},
        "metrics": {
            "n_episodes": n_ep,
            "spawn_source_counts": {s: sources.count(s) for s in sorted(set(sources))},
            "spawns_outside_spec": int((~in_range).sum()),
            "threshold_spawn": thr, "threshold_spawn_xy": thr_xy, "threshold_state_home": thr_b,
            "n_uncovered_cells": int(sum(c["uncovered"] for c in cells)),
            "uncovered_cells": [c["grid_index"] for c in cells if c["uncovered"]],
            "uncovered_spec_fraction": float(np.mean(dens_samples < thr)),
            "spec_sample_density_quantiles": dict(zip(["p10", "p50", "p90"], np.percentile(dens_samples, [10, 50, 90]).tolist())),
            "train_density_quantiles": dict(zip(["p10", "p50", "p90"], np.percentile(dens_train, [10, 50, 90]).tolist())),
            "spawns_per_5x5_cell": occ.astype(int).tolist(),
            "empty_occupancy_cells": int((occ == 0).sum()),
            "state_pool_size": int(len(pool)),
            "traj_density_quantiles": dict(zip(["p10", "p50", "p90"], np.percentile(dens_traj, [10, 50, 90]).tolist())),
        },
        "per_item": cells,
        "per_episode": per_episode,
        "plot_data": {"mesh_x": mx[0].tolist(), "mesh_y": my[:, 0].tolist(), "mesh_density_xy": dens_mesh_xy.tolist(),
                      "traj_density_hist": np.histogram(np.log10(dens_traj), bins=40)[0].tolist(),
                      "traj_density_hist_edges_log10": np.histogram(np.log10(dens_traj), bins=40)[1].tolist()},
        "notes": "uncovered = grid density below the given percentile of leave-one-out densities at the training spawns; C3 calibrates this against success.",
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result["metrics"], indent=1))
    return result


if __name__ == "__main__":
    main()
