"""C4 (ii): plant a coverage bias by subsetting episodes and check that spawn density (a) flags the removed region."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diagnostics import coverage as cov
from diagnostics.io import load_teleop_dir


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    except Exception:
        return "unknown"


def rates(flag: np.ndarray, removed: np.ndarray, dens: np.ndarray) -> dict:
    out = {"n_removed": int(removed.sum()), "n_kept": int((~removed).sum()),
           "recall": float(flag[removed].mean()) if removed.any() else None,
           "false_alarm": float(flag[~removed].mean()) if (~removed).any() else None}
    out["auc_low_density_is_removed"] = float(roc_auc_score(removed, -dens)) if removed.any() and (~removed).any() else None
    return out


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data_root")
    p.add_argument("spec")
    p.add_argument("--grid", required=True, help="grid yaml (B1 format)")
    p.add_argument("--include-outcomes", nargs="*", default=["success", "partial"])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n-spec", type=int, default=2000)
    p.add_argument("--percentile", type=float, default=10.0)
    p.add_argument("--c1-threshold", type=float, default=None, help="C1's fixed threshold (results/c1_knn_coverage.json metrics.threshold_spawn)")
    p.add_argument("--yaw-majority", type=int, default=3, help="parcels per episode that must fall in the kept yaw half")
    p.add_argument("--n-random", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache-dir", default=None, help="pickle cache for loaded episodes")
    p.add_argument("--subset-dir", default="configs/subsets")
    p.add_argument("--out", default="results/c4_planted_bias.json")
    a = p.parse_args(argv)

    spec = cov.load_spec(a.spec)
    period = cov.yaw_period(spec)
    ranges = cov.spec_ranges(spec)
    scale, periods = cov.spawn_metric(spec)
    episodes = load_teleop_dir(a.data_root, None, tuple(a.include_outcomes) if a.include_outcomes else None, arms=("arm_left", "arm_right"), cache_dir=a.cache_dir)
    ids = np.array([e["episode_id"].zfill(3) for e in episodes])
    spawns, spawn_ep = cov.spawn_points(episodes)
    n_ep = len(episodes)

    ep_mean_x = np.array([spawns[spawn_ep == i, 0].mean() for i in range(n_ep)])
    x_split = float(np.median(ep_mean_x))
    folded = np.mod(spawns[:, 2], period)
    n_low_yaw = np.array([(folded[spawn_ep == i] < period / 2).sum() for i in range(n_ep)])
    subsets = {"bias_x_low": ep_mean_x < x_split, "bias_yaw_half": n_low_yaw >= a.yaw_majority}

    entries = yaml.safe_load(Path(a.grid).read_text())
    entries = entries["entries"] if isinstance(entries, dict) else entries
    grid_xy = np.array([[e["position"][0], e["position"][1]] for e in entries], float)
    grid_ok = cov.feasible(spec, grid_xy)
    grid_yaws = {"yaw0": 0.0, "yaw_q1": period / 4, "yaw_q3": 3 * period / 4}
    grids = {k: np.column_stack([grid_xy, np.full(len(grid_xy), y)]) for k, y in grid_yaws.items()}
    samples = cov.sample_spec(spec, a.n_spec, a.seed)

    def removed_mask(name: str, q: np.ndarray) -> np.ndarray:
        return q[:, 0] >= x_split if name == "bias_x_low" else np.mod(q[:, 2], period) >= period / 2

    def evaluate(keep_ep: np.ndarray) -> dict:
        sel = np.isin(spawn_ep, np.flatnonzero(keep_ep))
        pts = spawns[sel]
        ids_ = np.arange(len(pts))
        loo = cov.knn_density(pts, pts, a.k, scale, periods, ids_, ids_)
        return {"n_episodes": int(keep_ep.sum()), "n_spawns": int(len(pts)), "threshold_own": cov.uncovered_threshold(loo, a.percentile),
                "dens_samples": cov.knn_density(pts, samples, a.k, scale, periods),
                "dens_grid": {k: cov.knn_density(pts, g, a.k, scale, periods) for k, g in grids.items()}, "pts": pts}

    full = evaluate(np.ones(n_ep, bool))
    thresholds = {"own": None, "full_set": full["threshold_own"]}
    if a.c1_threshold is not None:
        thresholds["c1"] = a.c1_threshold

    def score(name: str, res: dict) -> dict:
        out = {}
        rem_s = removed_mask(name, samples)
        for tname, tval in thresholds.items():
            thr = res["threshold_own"] if tval is None else tval
            o = {"threshold": float(thr), "samples": rates(res["dens_samples"] < thr, rem_s, res["dens_samples"])}
            gq = np.concatenate([grids[k] for k in grids])[np.tile(grid_ok, len(grids))]
            gd = np.concatenate([res["dens_grid"][k][grid_ok] for k in grids])
            o["grid"] = rates(gd < thr, removed_mask(name, gq), gd)
            out[tname] = o
        return out

    rng = np.random.default_rng(a.seed)
    results, per_item, plot = {}, [], {}
    mx, my = np.meshgrid(np.linspace(*ranges[0], 60), np.linspace(*ranges[1], 60), indexing="xy")
    mesh = np.column_stack([mx.ravel(), my.ravel(), np.zeros(mx.size)])
    xy_scale = scale.copy()
    xy_scale[2] = np.inf
    infeasible = ~cov.feasible(spec, mesh)
    yaw_line = np.linspace(0, period, 37)
    xy_probe = cov.sample_spec(spec, 200, a.seed + 7)

    def yaw_profile(pts: np.ndarray) -> list[float]:
        q = np.array([[x, y, w] for w in yaw_line for x, y, _ in xy_probe])
        return cov.knn_density(pts, q, a.k, scale, periods).reshape(len(yaw_line), -1).mean(axis=1).tolist()

    def mesh_density(pts: np.ndarray) -> np.ndarray:
        d = cov.knn_density(pts, mesh, a.k, xy_scale, periods)
        d[infeasible] = np.nan
        return d.reshape(mx.shape)

    full_mesh = mesh_density(full["pts"])
    plot["full_yaw_profile"] = yaw_profile(full["pts"])
    Path(a.subset_dir).mkdir(parents=True, exist_ok=True)
    for name, keep in subsets.items():
        (Path(a.subset_dir) / f"{name}.txt").write_text("\n".join(ids[keep]) + "\n")
        res = evaluate(keep)
        ctrl = []
        for r in range(a.n_random):
            rk = np.zeros(n_ep, bool)
            rk[rng.choice(n_ep, int(keep.sum()), replace=False)] = True
            ctrl.append(score(name, evaluate(rk)))
        ctrl_summary = {t: {q: {m: float(np.mean([c[t][q][m] for c in ctrl])) for m in ("recall", "false_alarm", "auc_low_density_is_removed")}
                            for q in ("samples", "grid")} for t in thresholds}
        sub_spawns = res["pts"]
        rem_frac_spawns = float(removed_mask(name, sub_spawns).mean())
        rem_frac_full = float(removed_mask(name, full["pts"]).mean())
        results[name] = {"n_episodes": res["n_episodes"], "n_spawns": res["n_spawns"],
                         "removed_region": f"x >= {x_split:.4f}" if name == "bias_x_low" else f"folded yaw in [{np.degrees(period / 2):.0f}, {np.degrees(period):.0f}) deg",
                         "spawn_fraction_in_removed_region": {"full": rem_frac_full, "subset": rem_frac_spawns},
                         "threshold_own": res["threshold_own"], "scores": score(name, res), "random_control_mean": ctrl_summary,
                         "flagged_grid_cells": {k: [int(i) for i in np.flatnonzero(grid_ok & (res["dens_grid"][k] < res["threshold_own"]))] for k in grids}}
        if name == "bias_x_low":
            xb = np.quantile(full["pts"][:, 0], [0, .25, .5, .75, 1])
            qb = np.clip(np.digitize(samples[:, 0], xb[1:-1]), 0, 3)
            results[name]["flag_rate_by_x_quartile_own"] = [float((res["dens_samples"][qb == i] < res["threshold_own"]).mean()) for i in range(4)]
            results[name]["x_quartile_edges"] = xb.tolist()
            sub_mesh = mesh_density(sub_spawns)
            plot[name] = {"mesh_diff_full_minus_subset": np.round(full_mesh - sub_mesh, 3).tolist(), "subset_spawns_xy": sub_spawns[:, :2].round(4).tolist()}
        else:
            yb = np.linspace(0, period, 5)
            qb = np.clip(np.digitize(np.mod(samples[:, 2], period), yb[1:-1]), 0, 3)
            results[name]["flag_rate_by_yaw_quarter_own"] = [float((res["dens_samples"][qb == i] < res["threshold_own"]).mean()) for i in range(4)]
            plot[name] = {"yaw_profile_subset": yaw_profile(sub_spawns)}
        for k, g in grids.items():
            for i in range(len(g)):
                per_item.append({"subset": name, "grid": k, "grid_index": i, "x": float(g[i, 0]), "y": float(g[i, 1]), "yaw": float(g[i, 2]),
                                 "excluded": bool(not grid_ok[i]), "removed_region": bool(removed_mask(name, g[i:i + 1])[0]),
                                 "density_full": float(full["dens_grid"][k][i]), "density_subset": float(res["dens_grid"][k][i]),
                                 "flagged_own": bool(grid_ok[i] and res["dens_grid"][k][i] < res["threshold_own"])})

    result = {
        "experiment": "c4_planted_bias",
        "date": dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {"data_root": str(a.data_root), "spec": str(a.spec), "grid": a.grid, "include_outcomes": a.include_outcomes,
                   "k": a.k, "n_spec": a.n_spec, "percentile": a.percentile, "c1_threshold": a.c1_threshold, "yaw_majority": a.yaw_majority,
                   "n_random": a.n_random, "seed": a.seed, "cache_dir": a.cache_dir, "yaw_period": period, "x_split_median_episode_mean_x": x_split,
                   "density": "C1 spawn density (a): (x/w_x, y/w_y, yaw/period wrapped), 1/mean kNN dist, every parcel spawn one point",
                   "thresholds": "own = 10th pct of leave-one-out densities of the subset's own spawns (what a user of the diagnostic would compute); full_set = same on all episodes; c1 = C1's threshold on splits_v4/train",
                   "grids": {k: float(v) for k, v in grid_yaws.items()},
                   "random_control": "size-matched random episode subsets, mean over n_random draws, same region definitions",
                   "command": "python experiments/c4_planted_bias.py <data_root> configs/sorting_spec.yaml --grid configs/grids/sorting_5x5.yaml --c1-threshold 8.6139"},
        "metrics": {"n_episodes_full": n_ep, "n_spawns_full": int(len(spawns)), "threshold_full_set": full["threshold_own"],
                    "subsets": results},
        "per_item": per_item,
        "queries": {"grid_xy": grid_xy.tolist(), "grid_feasible": grid_ok.tolist(), "grid_yaws": grid_yaws,
                    "spec_samples": np.round(samples, 6).tolist()},
        "plot_data": {"mesh_x": mx[0].tolist(), "mesh_y": my[:, 0].tolist(), "mesh_density_full": np.round(full_mesh, 3).tolist(),
                      "yaw_line_deg": np.degrees(yaw_line).tolist(), **plot},
        "notes": "Recall/false alarm only mean something against random_control_mean: halving the data lowers density everywhere.",
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps(result["metrics"], indent=1, default=str))
    return result


if __name__ == "__main__":
    main()
