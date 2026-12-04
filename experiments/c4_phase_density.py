"""C4 (i): trajectory-state kNN density per eval_by_phase phase vs. ACT open-loop error."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diagnostics import coverage as cov
from diagnostics.io import load_teleop_cached, load_teleop_dir

ERROR_COLS = ["pos_mm@0", "pos_mm@10", "pos_mm@39", "yaw_deg@10", "grip_mm@10"]
REL5 = [5, 6, 7, 8, 4]


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    except Exception:
        return "unknown"


def iqr(x: np.ndarray) -> dict:
    if len(x) == 0:
        return {"n": 0, "p25": None, "p50": None, "p75": None}
    p = np.percentile(x, [25, 50, 75])
    return {"n": int(len(x)), "p25": float(p[0]), "p50": float(p[1]), "p75": float(p[2])}


def rho(a: np.ndarray, b: np.ndarray) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return {"rho": None, "p": None, "n": int(ok.sum())}
    r, p = spearmanr(a[ok], b[ok])
    return {"rho": float(r), "p": float(p), "n": int(ok.sum())}


def episode_frames(episodes: list[dict], arms: list[str], obj_period: float, ph: dict, mask_key: str,
                   active_horizon: int = 39, active_min: float = 0.01) -> dict:
    """Per arm: states, periods, episode index, frame index, phase label, normalized time, active flag, for frames in mask_key.

    Active = the EE moves at least active_min metres within the next active_horizon frames.
    """
    out = {}
    for ai, arm in enumerate(arms):
        S, E, T, L, N, A = [], [], [], [], [], []
        periods = None
        for i, ep in enumerate(episodes):
            m = ep["arms"][arm][mask_key]
            idx = np.flatnonzero(m)
            if len(idx) == 0:
                continue
            st, periods = cov.trajectory_states(ep, arm, obj_period)
            lab, _, _ = cov.phase_labels(ep, arm, ai, ph)
            p = ep["arms"][arm]["ee_pos"]
            fut = p[np.minimum(idx + active_horizon, len(p) - 1)]
            A.append(np.linalg.norm(fut - p[idx], axis=1) >= active_min)
            S.append(st[idx]); E.append(np.full(len(idx), i)); T.append(idx); L.append(lab[idx])
            span = max(1, idx[-1] - idx[0])
            N.append((idx - idx[0]) / span)
        out[arm] = {"states": np.concatenate(S), "periods": periods, "ep": np.concatenate(E), "t": np.concatenate(T),
                    "label": np.concatenate(L), "tnorm": np.concatenate(N), "active": np.concatenate(A)}
    return out


def subsample(n: int, max_n: int, seed: int) -> np.ndarray:
    if n <= max_n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, max_n, replace=False))


def segment_time(labels: np.ndarray, ep: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Normalized time 0..1 within each contiguous run of one phase label (per episode, consecutive frames)."""
    out = np.zeros(len(labels))
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start] or ep[i] != ep[start] or t[i] != t[i - 1] + 1:
            n = i - start
            out[start:i] = np.arange(n) / max(1, n - 1)
            start = i
    return out


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data_root")
    p.add_argument("spec")
    p.add_argument("eval_csv", help="teleop-policy eval_by_phase_<split>.csv")
    p.add_argument("--pool-split", required=True, help="training split of the checkpoint that produced eval_csv")
    p.add_argument("--extra-pool-split", default=None, help="second pool for comparison (e.g. splits_v4/train.txt)")
    p.add_argument("--include-outcomes", nargs="*", default=["success", "partial"])
    p.add_argument("--arms", nargs="+", default=["arm_left", "arm_right"])
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--max-pool", type=int, default=20000)
    p.add_argument("--max-loo-queries", type=int, default=20000)
    p.add_argument("--n-bins", type=int, default=20)
    p.add_argument("--n-phase-bins", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--active-horizon", type=int, default=39)
    p.add_argument("--active-min", type=float, default=0.01)
    p.add_argument("--cache-dir", default=None, help="pickle cache for loaded episodes")
    p.add_argument("--out", default="results/c4_phase_density.json")
    a = p.parse_args(argv)

    spec = cov.load_spec(a.spec)
    ph = cov.phase_config(spec)
    obj_period = cov.yaw_period(spec)
    phases = [b["name"] for b in ph["buckets"]] + [ph["closed_label"], ph["none_label"]]
    bucket_names = [b["name"] for b in ph["buckets"]]
    arms = list(a.arms)
    outcomes = tuple(a.include_outcomes) if a.include_outcomes else None

    df = pd.read_csv(a.eval_csv)
    df["ep_id"] = df["ep"].astype(str).str.zfill(3)
    val_ids = sorted(df["ep_id"].unique())
    val_eps = [load_teleop_cached(Path(a.data_root) / e, a.cache_dir, episode_file="episode_policy.hdf5", arms=tuple(arms)) for e in val_ids]
    pools = {"pool": load_teleop_dir(a.data_root, a.pool_split, outcomes, arms=tuple(arms), cache_dir=a.cache_dir)}
    if a.extra_pool_split:
        pools["extra_pool"] = load_teleop_dir(a.data_root, a.extra_pool_split, outcomes, arms=tuple(arms), cache_dir=a.cache_dir)
    overlap = {k: sorted(set(val_ids) & {e["episode_id"].zfill(3) for e in v}) for k, v in pools.items()}

    val_f = episode_frames(val_eps, arms, obj_period, ph, "engaged", a.active_horizon, a.active_min)
    pool_f = {k: episode_frames(v, arms, obj_period, ph, "train_mask", a.active_horizon, a.active_min) for k, v in pools.items()}

    variants = {"full9": ("pool", slice(None)), "rel5": ("pool", REL5)}
    if a.extra_pool_split:
        variants["full9_extra_pool"] = ("extra_pool", slice(None))

    val_dens = {v: {} for v in variants}
    loo = {}
    detail = {}
    for vname, (pname, cols) in variants.items():
        detail[vname] = {}
        for ai, arm in enumerate(arms):
            pf = pool_f[pname][arm]
            sel = subsample(len(pf["states"]), a.max_pool, a.seed + ai)
            pool = pf["states"][sel][:, cols]
            periods = pf["periods"][cols]
            groups = pf["ep"][sel]
            scale = cov.robust_scale(pool, periods)
            vf = val_f[arm]
            val_dens[vname][arm] = cov.knn_density(pool, vf["states"][:, cols], a.k, scale, periods)
            detail[vname][arm] = {"pool_size": int(len(pool)), "pool_frames": int(len(pf["states"])), "scale": scale.tolist()}
            if vname == "full9":
                q = subsample(len(pf["states"]), a.max_loo_queries, a.seed + 10 + ai)
                d = cov.knn_density(pool, pf["states"][q][:, cols], a.k, scale, periods, groups, pf["ep"][q])
                loo[arm] = {"density": d, "label": pf["label"][q], "tnorm": pf["tnorm"][q]}

    frame_key = {}
    for arm in arms:
        vf = val_f[arm]
        for j, (e, t) in enumerate(zip(vf["ep"], vf["t"])):
            frame_key[(val_ids[e], arm, int(t))] = j
    rows = df.copy()
    rows["j"] = [frame_key.get((e, arm, int(t)), -1) for e, arm, t in zip(rows.ep_id, rows.arm, rows.t)]
    n_unmatched = int((rows.j < 0).sum())
    rows = rows[rows.j >= 0].copy()
    for vname in variants:
        rows[f"dens_{vname}"] = [val_dens[vname][arm][j] for arm, j in zip(rows.arm, rows.j)]
    rows["phase"] = [val_f[arm]["label"][j] for arm, j in zip(rows.arm, rows.j)]
    rows["tnorm"] = [val_f[arm]["tnorm"][j] for arm, j in zip(rows.arm, rows.j)]
    rows["active"] = [bool(val_f[arm]["active"][j]) for arm, j in zip(rows.arm, rows.j)]
    rows["excess_mm@10"] = rows["pos_mm@10"] - rows["hold_mm@10"]
    err_cols = ERROR_COLS + ["excess_mm@10"]

    val_all = {k: np.concatenate([val_f[arm][k] for arm in arms]) for k in ("label", "tnorm", "ep", "t", "active")}
    val_all["arm"] = np.concatenate([np.full(len(val_f[arm]["label"]), arm) for arm in arms])
    for vname in variants:
        val_all[vname] = np.concatenate([val_dens[vname][arm] for arm in arms])
    loo_all = {k: np.concatenate([loo[arm][k] for arm in arms]) for k in ("density", "label", "tnorm")}

    def phase_table(vmask: np.ndarray, r: pd.DataFrame) -> dict:
        out = {}
        for phn in phases:
            m = (val_all["label"] == phn) & vmask
            rr = r[r.phase == phn]
            out[phn] = {"val_frames": int(m.sum()), "density_val": {v: iqr(val_all[v][m]) for v in variants},
                        "error": {c: iqr(rr[c].to_numpy()) for c in ("pos_mm@10", "pos_mm@39", "hold_mm@10", "excess_mm@10")}}
        return out

    ract = rows[rows.active]
    active_only = {"val_active_fraction": float(val_all["active"].mean()), "eval_rows_active": int(len(ract)),
                   "per_phase": phase_table(val_all["active"], ract),
                   "spearman_rows": {v: {c: rho(ract[f"dens_{v}"].to_numpy(), ract[c].to_numpy()) for c in ("pos_mm@10", "pos_mm@39", "excess_mm@10")} for v in variants},
                   "spearman_within_phase": {v: {b: {c: rho(ract[ract.phase == b][f"dens_{v}"].to_numpy(), ract[ract.phase == b][c].to_numpy())
                                                     for c in ("pos_mm@10", "pos_mm@39")} for b in bucket_names} for v in variants}}
    ga = ract.groupby(["ep_id", "arm", "phase"]).median(numeric_only=True).reset_index()
    active_only["spearman_ep_arm_phase_medians"] = {v: {c: rho(ga[f"dens_{v}"].to_numpy(), ga[c].to_numpy()) for c in ("pos_mm@10", "pos_mm@39", "excess_mm@10")} for v in variants}

    per_phase = {}
    for phn in phases:
        m = val_all["label"] == phn
        r = rows[rows.phase == phn]
        per_phase[phn] = {"val_frames": int(m.sum()), "val_frame_fraction": float(m.mean()),
                          "density_val": {v: iqr(val_all[v][m]) for v in variants},
                          "density_train_loo": iqr(loo_all["density"][loo_all["label"] == phn]),
                          "error": {c: iqr(r[c].to_numpy()) for c in err_cols + ["hold_mm@10", "hold_mm@39"]}}

    corr_rows = {v: {c: rho(rows[f"dens_{v}"].to_numpy(), rows[c].to_numpy()) for c in err_cols} for v in variants}
    corr_within = {v: {b: {c: rho(rows[rows.phase == b][f"dens_{v}"].to_numpy(), rows[rows.phase == b][c].to_numpy())
                           for c in ("pos_mm@10", "pos_mm@39")} for b in bucket_names} for v in variants}
    g = rows.groupby(["ep_id", "arm", "phase"]).median(numeric_only=True).reset_index()
    corr_groups = {v: {c: rho(g[f"dens_{v}"].to_numpy(), g[c].to_numpy()) for c in err_cols} for v in variants}
    gp = rows.groupby("phase").median(numeric_only=True)
    corr_phase_medians = {v: {c: rho(gp[f"dens_{v}"].to_numpy(), gp[c].to_numpy()) for c in ("pos_mm@10", "pos_mm@39")} for v in variants}

    def argmin_phase(key_fn, names):
        vals = {n: key_fn(n) for n in names}
        vals = {n: x for n, x in vals.items() if x is not None}
        return min(vals, key=vals.get) if vals else None, vals

    dens_min_all, _ = argmin_phase(lambda n: per_phase[n]["density_val"]["full9"]["p50"], [n for n in phases if per_phase[n]["val_frames"] > 50])
    dens_min_open, _ = argmin_phase(lambda n: per_phase[n]["density_val"]["full9"]["p50"], bucket_names)
    err_max = {c: max(bucket_names, key=lambda n: per_phase[n]["error"][c]["p50"] or -np.inf) for c in err_cols}

    edges = np.linspace(0, 1, a.n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2

    def binned(x: np.ndarray, tn: np.ndarray) -> list[dict]:
        b = np.clip(np.digitize(tn, edges) - 1, 0, a.n_bins - 1)
        return [iqr(x[b == i]) for i in range(a.n_bins)]

    tb = np.clip(np.digitize(val_all["tnorm"], edges) - 1, 0, a.n_bins - 1)
    phase_frac = {phn: [float(np.mean(val_all["label"][tb == i] == phn)) if (tb == i).any() else 0.0 for i in range(a.n_bins)] for phn in phases}
    seg_t = np.concatenate([segment_time(val_f[arm]["label"], val_f[arm]["ep"], val_f[arm]["t"]) for arm in arms])
    pb = np.linspace(0, 1, a.n_phase_bins + 1)
    per_phase_time = {phn: [iqr(val_all["full9"][(val_all["label"] == phn) & (np.clip(np.digitize(seg_t, pb) - 1, 0, a.n_phase_bins - 1) == i)])["p50"]
                            for i in range(a.n_phase_bins)] for phn in phases}

    per_item = []
    for (e, arm, phn), r in g.set_index(["ep_id", "arm", "phase"]).iterrows():
        per_item.append({"episode_id": e, "arm": arm, "phase": phn, "n_rows": int((rows.ep_id == e).sum()),
                         **{f"density_{v}": float(r[f"dens_{v}"]) for v in variants},
                         **{c: float(r[c]) for c in err_cols}})

    result = {
        "experiment": "c4_phase_density",
        "date": dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {"data_root": str(a.data_root), "spec": str(a.spec), "eval_csv": str(a.eval_csv),
                   "pool_split": a.pool_split, "extra_pool_split": a.extra_pool_split, "include_outcomes": a.include_outcomes,
                   "arms": arms, "k": a.k, "max_pool": a.max_pool, "max_loo_queries": a.max_loo_queries, "seed": a.seed, "cache_dir": a.cache_dir,
                   "n_bins": a.n_bins, "active_horizon": a.active_horizon, "active_min_m": a.active_min, "phases": ph, "obj_yaw_period": obj_period,
                   "state_full9": "per arm: EE pos (3), finger yaw (period pi), gripper width, nearest parcel pos in EE frame (3), parcel yaw rel. to EE (period pi/2); robust per-dim scale fit on the pool",
                   "state_rel5": "C1 density (b) state: nearest parcel pos in EE frame (3), relative yaw, gripper width",
                   "density": "1 / mean distance to k nearest pool states; pool = training frames (train_mask) of the pool split, subsampled; val queries = all engaged frames of the eval_csv episodes; train curve = leave-one-episode-out on the pool",
                   "error": "eval_by_phase: open-loop error of the raw ACT chunk vs. the logged action, gripper-open frames only, horizons 0/10/39 steps; excess = pos - hold (hold = stay at the measured pose)",
                   "variants": {k: v[0] for k, v in variants.items()}, "detail": detail,
                   "command": "python experiments/c4_phase_density.py <data_root> configs/sorting_spec.yaml <teleop-policy>/eval_by_phase_val.csv --pool-split <teleop-policy>/data/splits/train.txt --extra-pool-split <teleop-policy>/data/splits_v4/train.txt"},
        "metrics": {
            "n_val_episodes": len(val_ids), "val_episode_ids": val_ids,
            "n_pool_episodes": {k: len(v) for k, v in pools.items()}, "val_in_pool": overlap,
            "n_eval_rows": int(len(df)), "n_eval_rows_matched": int(len(rows)), "n_eval_rows_unmatched": n_unmatched,
            "eval_rows_per_phase": rows.phase.value_counts().to_dict(),
            "per_phase": per_phase,
            "density_min_phase_all": dens_min_all, "density_min_phase_open": dens_min_open,
            "error_max_phase": err_max,
            "spearman_rows": corr_rows, "spearman_within_phase": corr_within,
            "spearman_ep_arm_phase_medians": corr_groups, "spearman_phase_medians": corr_phase_medians,
            "density_per_phase_time_full9": per_phase_time,
            "active_only": active_only,
        },
        "per_item": per_item,
        "plot_data": {"tnorm_centers": centers.tolist(),
                      "density_val_full9": binned(val_all["full9"], val_all["tnorm"]),
                      "density_val_rel5": binned(val_all["rel5"], val_all["tnorm"]),
                      "density_train_loo_full9": binned(loo_all["density"], loo_all["tnorm"]),
                      "error_pos10": binned(rows["pos_mm@10"].to_numpy(), rows["tnorm"].to_numpy()),
                      "error_pos39": binned(rows["pos_mm@39"].to_numpy(), rows["tnorm"].to_numpy()),
                      "hold10": binned(rows["hold_mm@10"].to_numpy(), rows["tnorm"].to_numpy()),
                      "density_val_full9_active": binned(val_all["full9"][val_all["active"]], val_all["tnorm"][val_all["active"]]),
                      "error_pos10_active": binned(ract["pos_mm@10"].to_numpy(), ract["tnorm"].to_numpy()),
                      "phase_fraction": phase_frac, "phases": phases, "buckets": bucket_names},
        "notes": "Phases follow eval_by_phase: gripper-open frames bucketed by xy distance to the nearest on-table parcel; error exists only for open frames, so 'closed' (holding/transport/place) has density but no ACT error.",
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    m = result["metrics"]
    print(json.dumps({k: m[k] for k in ("n_val_episodes", "n_pool_episodes", "val_in_pool", "n_eval_rows_matched", "n_eval_rows_unmatched",
                                         "density_min_phase_all", "density_min_phase_open", "error_max_phase", "spearman_rows",
                                         "spearman_ep_arm_phase_medians")}, indent=1, default=str))
    return result


if __name__ == "__main__":
    main()
