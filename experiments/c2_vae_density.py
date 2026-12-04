"""C2: VAE latent density on C4's planted-bias subsets/queries and per phase, compared with C4's kNN.

Three stages so the torch part can run alone:
  prepare   (numpy)  build observation windows for all episodes, spawn and query windows, run definitions
  train     (torch)  one VAE per run, encode the rows that run needs
  evaluate  (numpy)  latent kNN densities, recall/false alarm/AUC vs. random controls, phase medians
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diagnostics import latent as lat


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def prepare(a: argparse.Namespace) -> None:
    import pandas as pd

    from diagnostics import coverage as cov
    from diagnostics.io import load_teleop_dir, read_split

    spec = cov.load_spec(a.spec)
    ph = cov.phase_config(spec)
    sym = int(spec.get("diagnostics", {}).get("yaw_symmetry", 1))
    phases = [b["name"] for b in ph["buckets"]] + [ph["closed_label"], ph["none_label"]]
    arms = ("arm_left", "arm_right")
    episodes = load_teleop_dir(a.data_root, None, None, arms=arms, cache_dir=a.cache_dir)
    ids = [e["episode_id"].zfill(3) for e in episodes]

    AX, AE, AA, AT, AP = [], [], [], [], []
    SX, SE, SA, SP, SPOSE = [], [], [], [], []
    for i, ep in enumerate(episodes):
        for ai, arm in enumerate(arms):
            arm_d = ep["arms"][arm]
            F = lat.arm_frame_features(ep, arm, sym)
            engaged = arm_d["engaged"]
            act = lat.active_mask(arm_d["ee_pos"], a.active_horizon, a.active_min) & engaged
            ends = lat.window_ends(engaged, act, a.W)[::a.stride]
            if len(ends):
                lab, _, _ = cov.phase_labels(ep, arm, ai, ph)
                AX.append(lat.windows(F, ends, a.W).astype(np.float32))
                AE.append(np.full(len(ends), i)); AA.append(np.full(len(ends), ai)); AT.append(ends)
                AP.append(np.array([phases.index(x) for x in lab[ends]]))
            if arm_d["train_mask"].any():
                fr = lat.spawn_frames(ep, arm, sym)
                SX.append(lat.static_windows(fr, a.W).astype(np.float32))
                SE.append(np.full(len(fr), i)); SA.append(np.full(len(fr), ai)); SP.append(np.arange(len(fr)))
                SPOSE.append(np.array([[o["x"], o["y"], o["yaw"]] for o in ep["meta"]["spawn"]["objects"]]))

    q = json.loads(Path(a.c4_bias_json).read_text())
    qq = q["queries"]
    samples = np.array(qq["spec_samples"], float)
    grid_xy = np.array(qq["grid_xy"], float)
    yaw_keys = list(qq["grid_yaws"])
    pts = [samples] + [np.column_stack([grid_xy, np.full(len(grid_xy), qq["grid_yaws"][k])]) for k in yaw_keys]
    qset = np.concatenate([np.full(len(p), j) for j, p in enumerate(pts)])
    qidx = np.concatenate([np.arange(len(p)) for p in pts])
    allp = np.concatenate(pts)
    ok_eps = [e for e in episodes if e["meta"]["outcome"] in ("success", "partial")]
    z = float(spec["spawn"]["z"])
    QX, QA, QS, QI = [], [], [], []
    homes = {}
    for ai, arm in enumerate(arms):
        home = cov.home_pose(ok_eps, arm)
        homes[arm] = {"pos": home[0].tolist(), "quat_wxyz": home[1].tolist(), "gripper": home[2]}
        QX.append(lat.static_windows(lat.query_frames(allp, z, home, sym), a.W).astype(np.float32))
        QA.append(np.full(len(allp), ai)); QS.append(qset); QI.append(qidx)

    ids_ok = [e["episode_id"].zfill(3) for e in ok_eps]
    subsets = {name: [ln.strip().zfill(3) for ln in Path(a.subset_dir, f"{name}.txt").read_text().split() if ln.strip()] for name in ("bias_x_low", "bias_yaw_half")}
    rng = np.random.default_rng(q["config"]["seed"])
    runs = {}
    for name, members in subsets.items():
        runs[name] = {"kind": "bias", "bias": name, "episodes": members}
        for r in range(q["config"]["n_random"]):
            pick = rng.choice(len(ids_ok), len(members), replace=False)
            runs[f"{name}_rand{r:02d}"] = {"kind": "random", "bias": name, "episodes": [ids_ok[j] for j in sorted(pick)]}
    out_of = {"success", "partial"}
    v3 = [e for e in read_split(a.phase_train_split)]
    v3_ok = [eid.zfill(3) for eid in v3 if episodes[ids.index(eid.zfill(3))]["meta"]["outcome"] in out_of]
    val = sorted(pd.read_csv(a.phase_val_csv, usecols=["ep"])["ep"].astype(str).str.zfill(3).unique())
    runs["phase"] = {"kind": "phase", "episodes": v3_ok, "encode_active": v3_ok + val, "val": val}

    out = Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "c2_windows.npz",
                        active_X=np.concatenate(AX), active_ep=np.concatenate(AE), active_arm=np.concatenate(AA),
                        active_t=np.concatenate(AT), active_phase=np.concatenate(AP),
                        spawn_X=np.concatenate(SX), spawn_ep=np.concatenate(SE), spawn_arm=np.concatenate(SA),
                        spawn_parcel=np.concatenate(SP), spawn_pose=np.concatenate(SPOSE) if SPOSE else np.zeros((0, 3)),
                        query_X=np.concatenate(QX), query_arm=np.concatenate(QA), query_set=np.concatenate(QS), query_idx=np.concatenate(QI))
    meta = {"episode_ids": ids, "arms": list(arms), "phases": phases, "query_sets": ["samples"] + [f"grid_{k}" for k in yaw_keys],
            "W": a.W, "stride": a.stride, "active_horizon": a.active_horizon, "active_min": a.active_min, "yaw_symmetry": sym,
            "frame_fields": list(lat.FRAME_FIELDS), "homes": homes, "runs": runs,
            "sources": {"data_root": str(a.data_root), "spec": str(a.spec), "c4_bias_json": str(a.c4_bias_json),
                        "subset_dir": str(a.subset_dir), "phase_train_split": str(a.phase_train_split), "phase_val_csv": str(a.phase_val_csv)}}
    (out / "c2_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"active windows {sum(len(x) for x in AX)}, spawn windows {sum(len(x) for x in SX)}, query windows {sum(len(x) for x in QX)}, runs {len(runs)}")


def train(a: argparse.Namespace) -> None:
    out = Path(a.work_dir)
    d = np.load(out / "c2_windows.npz")
    meta = json.loads((out / "c2_meta.json").read_text())
    ids = meta["episode_ids"]
    names = a.runs or list(meta["runs"])
    t_all = time.time()
    for n, name in enumerate(names):
        path = out / f"latent_{name}.npz"
        if path.exists() and not a.overwrite:
            print(f"[{n + 1}/{len(names)}] {name}: exists, skipped")
            continue
        run = meta["runs"][name]
        eps = np.array([ids.index(e) for e in run["episodes"]])
        a_rows = np.flatnonzero(np.isin(d["active_ep"], eps))
        s_rows = np.flatnonzero(np.isin(d["spawn_ep"], eps))
        X = np.concatenate([d["active_X"][a_rows], np.repeat(d["spawn_X"][s_rows], a.spawn_repeat, axis=0)])
        t0 = time.time()
        model, mean, std, log = lat.train_vae(X, a.latent, a.hidden, a.epochs, a.batch, a.lr, a.beta, a.seed, a.device)
        res = {"spawn_rows": s_rows, "z_spawn": lat.encode(model, d["spawn_X"][s_rows], mean, std),
               "z_query": lat.encode(model, d["query_X"], mean, std)}
        if "encode_active" in run:
            enc = np.array([ids.index(e) for e in run["encode_active"]])
            e_rows = np.flatnonzero(np.isin(d["active_ep"], enc))
            res["active_rows"] = e_rows
            res["z_active"] = lat.encode(model, d["active_X"][e_rows], mean, std)
        secs = time.time() - t0
        np.savez_compressed(path, **res, log=json.dumps({"epochs": log, "n_train": int(len(X)), "n_active": int(len(a_rows)),
                                                         "n_spawn": int(len(s_rows)), "seconds": secs}))
        print(f"[{n + 1}/{len(names)}] {name}: n={len(X)} recon/dim={log[-1]['recon_mse_per_dim']:.4f} kl={log[-1]['kl']:.2f} {secs:.1f}s")
    print(f"done in {time.time() - t_all:.0f}s")


def evaluate(a: argparse.Namespace) -> None:
    from sklearn.metrics import roc_auc_score

    out = Path(a.work_dir)
    d = np.load(out / "c2_windows.npz")
    meta = json.loads((out / "c2_meta.json").read_text())
    c4b = json.loads(Path(a.c4_bias_json).read_text())
    c4p = json.loads(Path(a.c4_phase_json).read_text())
    q = c4b["queries"]
    period = c4b["config"]["yaw_period"]
    x_split = c4b["config"]["x_split_median_episode_mean_x"]
    pct = c4b["config"]["percentile"]
    samples = np.array(q["spec_samples"], float)
    grid_xy = np.array(q["grid_xy"], float)
    feas = np.array(q["grid_feasible"], bool)
    yaw_keys = list(q["grid_yaws"])
    qsets = [samples] + [np.column_stack([grid_xy, np.full(len(grid_xy), q["grid_yaws"][k])]) for k in yaw_keys]
    n_arms = len(meta["arms"])

    def removed(bias: str, p: np.ndarray) -> np.ndarray:
        return p[:, 0] >= x_split if bias == "bias_x_low" else np.mod(p[:, 2], period) >= period / 2

    def rates(flag, rem, dens):
        o = {"n_removed": int(rem.sum()), "n_kept": int((~rem).sum()),
             "recall": float(flag[rem].mean()), "false_alarm": float(flag[~rem].mean())}
        o["auc_low_density_is_removed"] = float(roc_auc_score(rem, -dens))
        return o

    def spawn_eval(name: str) -> dict:
        run = meta["runs"][name]
        z = np.load(out / f"latent_{name}.npz")
        rows = z["spawn_rows"]
        ep, arm, par = d["spawn_ep"][rows], d["spawn_arm"][rows], d["spawn_parcel"][rows]
        key = ep * 100 + par
        keys = np.unique(key)
        dens_sp = np.full((len(keys), n_arms), -np.inf)
        dens_q = np.full((len(d["query_X"]) // n_arms, n_arms), -np.inf)
        for ai in range(n_arms):
            m = arm == ai
            pool = z["z_spawn"][m]
            dl = lat.latent_density(pool, pool, a.k, ep[m], ep[m])
            dens_sp[np.searchsorted(keys, key[m]), ai] = dl
            qm = d["query_arm"] == ai
            dens_q[:, ai] = lat.latent_density(pool, z["z_query"][qm], a.k)
        sp = dens_sp.max(axis=1)
        thr = float(np.percentile(sp, pct))
        dq = dens_q.max(axis=1)
        qs, qi = d["query_set"][d["query_arm"] == 0], d["query_idx"][d["query_arm"] == 0]
        res = {"n_episodes": len(run["episodes"]), "n_spawns": int(len(keys)), "threshold_own": thr}
        ds = dq[qs == 0][np.argsort(qi[qs == 0])]
        res["samples"] = rates(ds < thr, removed(run["bias"], samples), ds)
        gd, gp = [], []
        for j in range(1, len(qsets)):
            dj = dq[qs == j][np.argsort(qi[qs == j])]
            gd.append(dj[feas]); gp.append(qsets[j][feas])
        gd, gp = np.concatenate(gd), np.concatenate(gp)
        res["grid"] = rates(gd < thr, removed(run["bias"], gp), gd)
        log = json.loads(str(z["log"]))
        res["train"] = {"recon_mse_per_dim": log["epochs"][-1]["recon_mse_per_dim"], "kl": log["epochs"][-1]["kl"], "seconds": log["seconds"], "n_train": log["n_train"]}
        if run["bias"] == "bias_yaw_half":
            yb = np.linspace(0, period, 5)
            b = np.clip(np.digitize(np.mod(samples[:, 2], period), yb[1:-1]), 0, 3)
            res["flag_rate_by_yaw_quarter"] = [float((ds[b == i] < thr).mean()) for i in range(4)]
        else:
            xb = np.array(c4b["metrics"]["subsets"]["bias_x_low"]["x_quartile_edges"])
            b = np.clip(np.digitize(samples[:, 0], xb[1:-1]), 0, 3)
            res["flag_rate_by_x_quartile"] = [float((ds[b == i] < thr).mean()) for i in range(4)]
        return res

    bias = {}
    for bname in ("bias_x_low", "bias_yaw_half"):
        sub = spawn_eval(bname)
        ctrl_names = [n for n, r in meta["runs"].items() if r["kind"] == "random" and r["bias"] == bname]
        ctrl = [spawn_eval(n) for n in ctrl_names]
        mean = {qk: {mk: float(np.mean([c[qk][mk] for c in ctrl])) for mk in ("recall", "false_alarm", "auc_low_density_is_removed")} for qk in ("samples", "grid")}
        sd = {qk: {"auc_low_density_is_removed": float(np.std([c[qk]["auc_low_density_is_removed"] for c in ctrl]))} for qk in ("samples", "grid")}
        frac_ctrl_auc_ge = float(np.mean([c["samples"]["auc_low_density_is_removed"] >= sub["samples"]["auc_low_density_is_removed"] for c in ctrl]))
        k4 = c4b["metrics"]["subsets"][bname]
        bias[bname] = {"vae": sub, "vae_random_control_mean": mean, "vae_random_control_sd": sd,
                       "vae_fraction_controls_with_auc_ge_subset": frac_ctrl_auc_ge, "n_controls": len(ctrl),
                       "knn_c4": {"samples": k4["scores"]["own"]["samples"], "grid": k4["scores"]["own"]["grid"],
                                  "random_control_mean": k4["random_control_mean"]["own"]}}

    zp = np.load(out / "latent_phase.npz")
    run = meta["runs"]["phase"]
    ids = meta["episode_ids"]
    rows = zp["active_rows"]
    ep, arm, phs = d["active_ep"][rows], d["active_arm"][rows], d["active_phase"][rows]
    train_ix = np.array([ids.index(e) for e in run["episodes"]])
    val_ix = np.array([ids.index(e) for e in run["val"]])
    is_tr, is_val = np.isin(ep, train_ix), np.isin(ep, val_ix)
    dens = np.full(len(rows), np.nan)
    rng = np.random.default_rng(a.seed)
    for ai in range(n_arms):
        pm = np.flatnonzero(is_tr & (arm == ai))
        if len(pm) > a.max_pool:
            pm = np.sort(rng.choice(pm, a.max_pool, replace=False))
        qm = is_val & (arm == ai)
        dens[qm] = lat.latent_density(zp["z_active"][pm], zp["z_active"][qm], a.k)
    phases = meta["phases"]
    c4a = c4p["metrics"]["active_only"]["per_phase"]
    per_phase = {}
    for j, p in enumerate(phases):
        m = is_val & (phs == j)
        per_phase[p] = {"n_windows": int(m.sum()), "vae_median": float(np.median(dens[m])) if m.any() else None,
                        "vae_p25": float(np.percentile(dens[m], 25)) if m.any() else None, "vae_p75": float(np.percentile(dens[m], 75)) if m.any() else None,
                        "knn_c4_median": c4a[p]["density_val"]["full9"]["p50"] if p in c4a else None}
    have = [p for p in phases if per_phase[p]["vae_median"] is not None and per_phase[p]["knn_c4_median"] is not None]
    from scipy.stats import spearmanr
    order_vae = sorted(have, key=lambda p: per_phase[p]["vae_median"])
    order_knn = sorted(have, key=lambda p: per_phase[p]["knn_c4_median"])
    plog = json.loads(str(zp["log"]))
    result = {
        "experiment": "c2_vae_density",
        "date": dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {"work_dir": str(a.work_dir), "k": a.k, "max_pool": a.max_pool, "seed": a.seed, "percentile": pct,
                   "W": meta["W"], "stride": meta["stride"], "frame_fields": meta["frame_fields"], "yaw_symmetry": meta["yaw_symmetry"],
                   "active": f"EE moves >= {meta['active_min']} m within {meta['active_horizon']} frames (as C4); windows end on an active frame, all W frames engaged",
                   "spawn_windows": "static W-frame window: arm at its first training frame, each parcel at its pose there (one window per parcel and arm); queries: same with the EE at the mean home pose (C1 convention)",
                   "training_set": "per run: active windows of the run's episodes (nearest parcel) + spawn windows repeated train.spawn_repeat times",
                   "spawn_density": "per arm: kNN in latent (encoder mean) against the run's spawn windows of that arm, leave-one-episode-out for the pool; spawn/query density = max over arms; threshold = percentile of the run's own spawn densities",
                   "phase_density": "VAE trained on phase-run episodes (splits_v3/train, success+partial); pool = their active windows per arm (subsampled), queries = active windows of the 35 val episodes, label = phase at the window's last frame",
                   "homes": meta["homes"], "runs_sources": meta["sources"], "train": json.loads(a.train_config) if a.train_config else None},
        "metrics": {"bias": bias,
                    "phase": {"per_phase": per_phase, "order_vae_low_to_high": order_vae, "order_knn_c4_low_to_high": order_knn,
                              "spearman_phase_medians": float(spearmanr([per_phase[p]["vae_median"] for p in have], [per_phase[p]["knn_c4_median"] for p in have]).statistic),
                              "n_phases": len(have),
                              "train": {"recon_mse_per_dim": plog["epochs"][-1]["recon_mse_per_dim"], "kl": plog["epochs"][-1]["kl"], "seconds": plog["seconds"], "n_train": plog["n_train"]}},
                    "training_seconds_total": float(sum(json.loads(str(np.load(out / f"latent_{n}.npz")["log"]))["seconds"] for n in meta["runs"])),
                    "n_runs": len(meta["runs"])},
        "per_item": [{"run": n, "kind": r["kind"], "bias": r.get("bias"), "n_episodes": len(r["episodes"]),
                      **{k: v for k, v in (spawn_eval(n) if r["kind"] != "phase" else {}).items() if k in ("samples", "grid", "threshold_own", "train")}}
                     for n, r in meta["runs"].items() if r["kind"] != "phase"],
        "notes": "Same subsets, random controls (C4's RNG reproduced), queries, threshold rule and phase labels as C4; only the state->density map changes.",
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    for b, v in bias.items():
        print(b, "VAE AUC", round(v["vae"]["samples"]["auc_low_density_is_removed"], 3), "random", round(v["vae_random_control_mean"]["samples"]["auc_low_density_is_removed"], 3),
              "| kNN AUC", round(v["knn_c4"]["samples"]["auc_low_density_is_removed"], 3), "random", round(v["knn_c4"]["random_control_mean"]["samples"]["auc_low_density_is_removed"], 3))
    print("phase order VAE", order_vae, "kNN", order_knn)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("data_root")
    p.add_argument("spec")
    p.add_argument("--c4-bias-json", default="results/c4_planted_bias.json")
    p.add_argument("--subset-dir", default="configs/subsets")
    p.add_argument("--phase-train-split", required=True)
    p.add_argument("--phase-val-csv", required=True)
    p.add_argument("--W", type=int, default=10)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--active-horizon", type=int, default=39)
    p.add_argument("--active-min", type=float, default=0.01)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--work-dir", default="outputs/c2")
    t = sub.add_parser("train")
    t.add_argument("--work-dir", default="outputs/c2")
    t.add_argument("--runs", nargs="*", default=None)
    t.add_argument("--latent", type=int, default=8)
    t.add_argument("--hidden", type=int, default=256)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--beta", type=float, default=1.0)
    t.add_argument("--spawn-repeat", type=int, default=10)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None)
    t.add_argument("--overwrite", action="store_true")
    e = sub.add_parser("evaluate")
    e.add_argument("--work-dir", default="outputs/c2")
    e.add_argument("--c4-bias-json", default="results/c4_planted_bias.json")
    e.add_argument("--c4-phase-json", default="results/c4_phase_density.json")
    e.add_argument("--k", type=int, default=10)
    e.add_argument("--max-pool", type=int, default=20000)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--train-config", default='{"latent": 8, "hidden": 256, "epochs": 20, "batch": 512, "lr": 0.001, "beta": 1.0, "spawn_repeat": 10, "seed": 0, "arch": "MLP 2x256 enc/dec, ReLU, Gaussian recon (MSE on standardized inputs)"}')
    e.add_argument("--out", default="results/c2_vae_density.json")
    a = ap.parse_args(argv)
    {"prepare": prepare, "train": train, "evaluate": evaluate}[a.stage](a)


if __name__ == "__main__":
    main()
