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
from diagnostics.io import load_teleop_dir


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    except Exception:
        return "unknown"


def quantiles(x: np.ndarray) -> dict:
    return dict(zip(["p10", "p50", "p90"], np.percentile(x, [10, 50, 90]).tolist()))


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data_root", help="folder of episode folders (episode_policy.hdf5 + scene.csv)")
    p.add_argument("spec")
    p.add_argument("--split", default=None, help="file listing episode ids (e.g. teleop-policy data/splits_v4/train.txt)")
    p.add_argument("--include-outcomes", nargs="*", default=["success", "partial"])
    p.add_argument("--arms", nargs="+", default=["arm_left", "arm_right"])
    p.add_argument("--grid", default=None, help="grid yaml (B1 format); written from the spec if missing")
    p.add_argument("--nx", type=int, default=5)
    p.add_argument("--ny", type=int, default=5)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n-spec", type=int, default=2000)
    p.add_argument("--percentile", type=float, default=10.0)
    p.add_argument("--max-pool", type=int, default=30000, help="per-arm state pool size after subsampling")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/c1_knn_coverage.json")
    a = p.parse_args(argv)

    spec = cov.load_spec(a.spec)
    episodes = load_teleop_dir(a.data_root, a.split, tuple(a.include_outcomes) if a.include_outcomes else None, arms=tuple(a.arms))
    n_ep = len(episodes)
    period = cov.yaw_period(spec)
    ranges = cov.spec_ranges(spec)

    grid_path = Path(a.grid) if a.grid else None
    if grid_path and grid_path.exists():
        entries = yaml.safe_load(grid_path.read_text())
        entries = entries["entries"] if isinstance(entries, dict) else entries
        grid = np.array([[e["position"][0], e["position"][1], e.get("yaw", 0.0)] for e in entries], float)
    else:
        grid = cov.spec_grid(spec, a.nx, a.ny, 0.0)
        if grid_path:
            grid_path.parent.mkdir(parents=True, exist_ok=True)
            grid_path.write_text(yaml.safe_dump({"entries": cov.grid_entries(spec, grid)}, sort_keys=False))

    spawns, spawn_ep = cov.spawn_points(episodes)
    n_sp = len(spawns)
    scale, periods = cov.spawn_metric(spec)
    self_ids = np.arange(n_sp)
    dens_train = cov.knn_density(spawns, spawns, a.k, scale, periods, self_ids, self_ids)
    thr = cov.uncovered_threshold(dens_train, a.percentile)
    dens_grid = cov.knn_density(spawns, grid, a.k, scale, periods)
    samples = cov.sample_spec(spec, a.n_spec, a.seed)
    dens_samples = cov.knn_density(spawns, samples, a.k, scale, periods)

    xy_scale = scale.copy()
    xy_scale[2] = np.inf
    dens_train_xy = cov.knn_density(spawns, spawns, a.k, xy_scale, periods, self_ids, self_ids)
    thr_xy = cov.uncovered_threshold(dens_train_xy, a.percentile)
    dens_grid_xy = cov.knn_density(spawns, grid, a.k, xy_scale, periods)
    mx, my = np.meshgrid(np.linspace(*ranges[0], 80), np.linspace(*ranges[1], 80), indexing="xy")
    mesh = np.column_stack([mx.ravel(), my.ravel(), np.zeros(mx.size)])
    dens_mesh_xy = cov.knn_density(spawns, mesh, a.k, xy_scale, periods)
    dens_mesh_xy[~cov.feasible(spec, mesh)] = np.nan
    dens_mesh_xy = dens_mesh_xy.reshape(mx.shape)
    grid_ok = cov.feasible(spec, grid)

    z_spawn = spec.get("spawn", spec).get("z")
    if z_spawn is None:
        z_spawn = float(np.median([o["z"] for e in episodes for o in e["meta"]["spawn"]["objects"]]))
    s_periods, _ = cov.state_metric(period)
    arm_out, traj_by_arm, grid_b_arms, t0_b_arms = {}, {}, [], []
    for arm in a.arms:
        per_ep = [cov.episode_arm_states(e, arm) for e in episodes]
        n_frames = sum(int(m.sum()) for _, _, m in per_ep)
        n_obj = per_ep[0][0].shape[1]
        stride = max(1, int(np.ceil(n_frames * n_obj / a.max_pool)))
        pool_parts, pool_groups, traj_parts, traj_groups = [], [], [], []
        for i, (st, near, mask) in enumerate(per_ep):
            idx = np.flatnonzero(mask)[::stride]
            pool_parts.append(st[idx].reshape(-1, 5))
            pool_groups.append(np.full(len(idx) * n_obj, i))
            traj_parts.append(st[idx, near[idx]])
            traj_groups.append(np.full(len(idx), i))
        pool, groups = np.concatenate(pool_parts), np.concatenate(pool_groups)
        traj, tgroups = np.concatenate(traj_parts), np.concatenate(traj_groups)
        s_scale = cov.state_scale(pool, period)
        dens_traj = cov.knn_density(pool, traj, a.k, s_scale, s_periods, groups, tgroups)
        home = cov.home_pose(episodes, arm)
        grid_b_arms.append(cov.knn_density(pool, cov.placed_object_states(grid, z_spawn, home), a.k, s_scale, s_periods))
        t0_states = np.array([st[cov.first_train_index(m)][j] for st, _, m in per_ep for j in range(n_obj)])
        t0_groups = np.repeat(np.arange(n_ep), n_obj)
        t0_b_arms.append(cov.knn_density(pool, t0_states, a.k, s_scale, s_periods, groups, t0_groups))
        traj_by_arm[arm] = (dens_traj, tgroups)
        arm_out[arm] = {"stride": stride, "pool_size": int(len(pool)), "state_scale": s_scale.tolist(),
                        "home_pose": {"pos": home[0].tolist(), "quat_wxyz": home[1].tolist(), "gripper": home[2]},
                        "traj_density_quantiles": quantiles(dens_traj)}
    dens_grid_b = np.max(grid_b_arms, axis=0)
    dens_t0_b = np.max(t0_b_arms, axis=0)
    thr_b = cov.uncovered_threshold(dens_t0_b, a.percentile)

    from_file = bool(grid_path and grid_path.exists())
    cells = []
    for i, (g, d, dxy, db, ok) in enumerate(zip(grid, dens_grid, dens_grid_xy, dens_grid_b, grid_ok)):
        cell = {"grid_index": i, "x": float(g[0]), "y": float(g[1]), "yaw": float(g[2]),
                "density_spawn": float(d), "density_spawn_xy": float(dxy), "density_state_home": float(db),
                "excluded": bool(not ok),
                "uncovered": bool(ok and d < thr), "uncovered_xy": bool(ok and dxy < thr_xy), "uncovered_state": bool(ok and db < thr_b),
                "label": "excluded" if not ok else ("uncovered" if d < thr else "covered")}
        if not from_file:
            cell["ix"], cell["iy"] = i // a.ny, i % a.ny
        cells.append(cell)

    per_episode = []
    for i, e in enumerate(episodes):
        sel = spawn_ep == i
        per_episode.append({"episode_id": e["episode_id"], "outcome": e["meta"]["outcome"], "mode": e["meta"]["mode"],
                            "intervention": e["meta"]["intervention"],
                            "spawns": [{k: o[k] for k in ("name", "color", "x", "y", "yaw")} for o in e["meta"]["spawn"]["objects"]],
                            "density_spawn_loo": dens_train[sel].tolist(),
                            "density_state_traj_median": {arm: float(np.median(v[g == i])) if (g == i).any() else None
                                                          for arm, (v, g) in traj_by_arm.items()}})

    in_range = np.all((spawns[:, :2] >= ranges[:2, 0] - 1e-9) & (spawns[:, :2] <= ranges[:2, 1] + 1e-9), axis=1)
    occ, _, _ = np.histogram2d(spawns[:, 0], spawns[:, 1], bins=[a.nx, a.ny], range=ranges[:2].tolist())
    folded_yaw = np.mod(spawns[:, 2], period)
    yaw_hist = np.histogram(folded_yaw, bins=8, range=(0, period))[0]
    uni = cov.sample_spec(spec, n_sp, a.seed + 1)
    spawns_excluded = int((~cov.feasible(spec, spawns)).sum())
    nn_data = cov.knn_mean_distance(spawns, spawns, 1, xy_scale, periods, self_ids, self_ids)
    nn_uni = cov.knn_mean_distance(uni, uni, 1, xy_scale, periods, np.arange(n_sp), np.arange(n_sp))
    traj_all = np.concatenate([v for v, _ in traj_by_arm.values()])
    hist_counts, hist_edges = np.histogram(np.log10(traj_all), bins=40)
    result = {
        "experiment": "c1_knn_coverage",
        "date": dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {"data_root": str(a.data_root), "spec": str(a.spec), "split": a.split, "include_outcomes": a.include_outcomes,
                   "arms": a.arms, "grid": a.grid, "k": a.k, "n_spec": a.n_spec, "percentile": a.percentile,
                   "max_pool": a.max_pool, "seed": a.seed, "yaw_period": period,
                   "spec_ranges": {"x": ranges[0].tolist(), "y": ranges[1].tolist(), "yaw": ranges[2].tolist()},
                   "exclusions": spec.get("spawn", spec).get("exclusions", []),
                   "spawn_metric": "euclidean on (x/w_x, y/w_y, yaw/period) with yaw wrapped at the symmetry period; density = 1/mean kNN dist; every object spawn is one point",
                   "state_metric": "per arm: [object pos in EE frame, relative yaw (wrapped), gripper width] / robust pool scale; pool = all objects at training frames; trajectory queries = nearest object; grid density = max over arms",
                   "z_spawn": float(z_spawn), "arms_detail": arm_out},
        "metrics": {
            "n_episodes": n_ep, "n_object_spawns": n_sp,
            "outcomes": {o: sum(e["meta"]["outcome"] == o for e in episodes) for o in sorted({e["meta"]["outcome"] for e in episodes})},
            "n_intervention_episodes": int(sum(e["meta"]["intervention"] for e in episodes)),
            "n_bimanual_episodes": int(sum(str(e["meta"]["mode"]) == "1" for e in episodes)),
            "spawn_source": sorted({e["meta"]["spawn"]["source"] for e in episodes}),
            "spawns_outside_spec_xy": int((~in_range).sum()),
            "spawns_in_exclusion_zones": spawns_excluded,
            "threshold_spawn": thr, "threshold_spawn_xy": thr_xy, "threshold_state_home": thr_b,
            "n_excluded_cells": int(sum(c["excluded"] for c in cells)),
            "excluded_cells": [c["grid_index"] for c in cells if c["excluded"]],
            "n_uncovered_cells": int(sum(c["uncovered"] for c in cells)),
            "uncovered_cells": [c["grid_index"] for c in cells if c["uncovered"]],
            "n_uncovered_cells_xy": int(sum(c["uncovered_xy"] for c in cells)),
            "n_uncovered_cells_state": int(sum(c["uncovered_state"] for c in cells)),
            "uncovered_spec_fraction": float(np.mean(dens_samples < thr)),
            "spec_sample_density_quantiles": quantiles(dens_samples),
            "train_density_quantiles": quantiles(dens_train),
            "spawns_per_5x5_cell": occ.astype(int).tolist(),
            "empty_occupancy_cells": int((occ == 0).sum()),
            "occupancy_cv": float(occ.std() / occ.mean()),
            "folded_yaw_hist_8bins": yaw_hist.tolist(),
            "nn_dist_xy_median_data": float(np.median(nn_data)), "nn_dist_xy_median_uniform_feasible": float(np.median(nn_uni)),
            "occupancy_cv_uniform_feasible": float((lambda o: o.std() / o.mean())(np.histogram2d(uni[:, 0], uni[:, 1], bins=[a.nx, a.ny], range=ranges[:2].tolist())[0])),
        },
        "per_item": cells,
        "per_episode": per_episode,
        "plot_data": {"mesh_x": mx[0].tolist(), "mesh_y": my[:, 0].tolist(), "mesh_density_xy": dens_mesh_xy.tolist(),
                      "spawns_xy": spawns[:, :2].round(4).tolist(),
                      "traj_density_hist": hist_counts.tolist(), "traj_density_hist_edges_log10": hist_edges.tolist()},
        "notes": "uncovered = grid density below the given percentile of leave-one-out densities at the training spawns; C3 calibrates this against success.",
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result["metrics"], indent=1))
    return result


if __name__ == "__main__":
    main()
