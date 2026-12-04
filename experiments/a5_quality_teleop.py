"""A5: A1 trajectory quality features on the teleop sorting episodes vs. their outcome labels."""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diagnostics import coverage as cov
from diagnostics.io import load_teleop_dir
from diagnostics.quality import FEATURES, SCORE_FEATURES, QualityParams, heuristic_score, multi_arm_features

OUTCOME_CODE = {"success": 0, "partial": 1, "failure": 2}
PER_PARCEL = ("duration", "path_length", "pauses", "reversals", "gripper_toggles")


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def spearman(x: np.ndarray, y: np.ndarray) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return {"rho": None, "p": None, "n": int(ok.sum())}
    r = spearmanr(x[ok], y[ok])
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(ok.sum())}


def auc(score: np.ndarray, code: np.ndarray, pos: int, neg: int) -> dict:
    m = np.isin(code, [pos, neg]) & np.isfinite(score)
    y = code[m] == pos
    if y.all() or not y.any():
        return {"auc": None, "n_pos": int(y.sum()), "n_neg": int((~y).sum())}
    p = float(mannwhitneyu(score[m][y], score[m][~y], alternative="two-sided").pvalue)
    return {"auc": float(roc_auc_score(y, score[m])), "p_mannwhitney": p, "n_pos": int(y.sum()), "n_neg": int((~y).sum())}


def tercile_table(score: np.ndarray, code: np.ndarray) -> dict:
    ok = np.isfinite(score)
    edges = np.quantile(score[ok], [1 / 3, 2 / 3])
    terc = np.digitize(score, edges)
    return {name: [int(np.sum(ok & (code == c) & (terc == t))) for t in range(3)] for name, c in OUTCOME_CODE.items()}


def sorted_count(ep: dict, ep_dir: Path, spec: dict) -> tuple[int, int]:
    """Parcels within bin_radius of their correct / wrong bin, end_offset_s before the episode ends."""
    tp = spec["task_progress"]
    centers = {ex["name"]: np.asarray(ex["center"], float) for ex in spec["spawn"]["exclusions"] if ex["name"] in tp["bins"]}
    with h5py.File(ep_dir / "episode_policy.hdf5", "r") as f:
        raw = f.attrs[tp["color_bin_attr"]]
    cmap = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
    st = ep["objects"]["scene_t_ns"]
    i = max(0, np.searchsorted(st, ep["t_ns"][-1] - int(tp["end_offset_s"] * 1e9)) - 1)
    xy = ep["objects"]["scene_pos"][i][:, :2]
    correct = wrong = 0
    for k, o in enumerate(ep["meta"]["spawn"]["objects"]):
        target = cmap.get(o["color"])
        for name, c in centers.items():
            if np.linalg.norm(xy[k] - c) < tp["bin_radius"]:
                correct += name == target
                wrong += name != target
    return int(correct), int(wrong)


def block(score: np.ndarray, code: np.ndarray, mask: np.ndarray) -> dict:
    s, c = np.where(mask, score, np.nan), code
    return {"n": int((mask & np.isfinite(score)).sum()),
            "n_per_outcome": {k: int(np.sum(mask & np.isfinite(score) & (code == v))) for k, v in OUTCOME_CODE.items()},
            "spearman_vs_outcome": spearman(s, c.astype(float)),
            "auc_success_vs_failure": auc(s, c, 2, 0), "auc_success_vs_partial": auc(s, c, 1, 0), "auc_success_vs_not_success": auc(s, (c > 0).astype(int) * 2, 2, 0)}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data_root")
    ap.add_argument("spec")
    ap.add_argument("--split", default=None, help="optional file of episode ids; default all episode folders")
    ap.add_argument("--arms", nargs="+", default=["arm_left", "arm_right"])
    ap.add_argument("--min-arm-path", type=float, default=0.3)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default="results/a5_quality_teleop.json")
    a = ap.parse_args(argv)

    spec = cov.load_spec(a.spec)
    params = QualityParams()
    episodes = load_teleop_dir(a.data_root, a.split, None, arms=tuple(a.arms), cache_dir=a.cache_dir)
    rows = []
    for ep in episodes:
        f, active = multi_arm_features(ep, params, "engaged", a.min_arm_path)
        corr, wrong = sorted_count(ep, Path(a.data_root) / ep["episode_id"].zfill(3), spec)
        rows.append({"episode_id": ep["episode_id"], "outcome": ep["meta"]["outcome"], "mode": str(ep["meta"]["mode"]),
                     "mode_1": str(ep["meta"]["mode"]) == "1", "intervention": bool(ep["meta"]["intervention"]),
                     "active_arms": active, "n_sorted_correct": corr, "n_sorted_wrong": wrong, **f})
    keep = [r for r in rows if r["outcome"] in OUTCOME_CODE and np.isfinite(r["duration"])]
    F = np.array([[r[k] for k in FEATURES] for r in keep])
    code = np.array([OUTCOME_CODE[r["outcome"]] for r in keep])
    n_sorted = np.array([r["n_sorted_correct"] for r in keep], float)
    score = heuristic_score(F)
    score7 = heuristic_score(F, FEATURES)
    pp = n_sorted >= 1
    Fpp = F.copy()
    for k in PER_PARCEL:
        j = FEATURES.index(k)
        Fpp[:, j] = np.where(pp, F[:, j] / np.maximum(n_sorted, 1), np.nan)
    score_pp = np.full(len(keep), np.nan)
    score_pp[pp] = heuristic_score(Fpp[pp])
    bim = np.array([r["mode_1"] for r in keep])
    dag = np.array([r["intervention"] for r in keep])
    allm = np.ones(len(keep), bool)

    scores = {"score": score, "score_all7": score7, "score_per_parcel": score_pp}
    metrics = {
        "n_episodes_loaded": len(rows), "n_episodes_used": len(keep),
        "dropped": [r["episode_id"] for r in rows if r not in keep],
        "outcomes": {k: int((code == v).sum()) for k, v in OUTCOME_CODE.items()},
        "n_sorted_by_outcome": {k: {str(n): int(np.sum((code == v) & (n_sorted == n))) for n in range(5)} for k, v in OUTCOME_CODE.items()},
        "scores": {name: {"all": block(s, code, allm), "mode_0": block(s, code, ~bim), "mode_1": block(s, code, bim),
                          "no_dagger": block(s, code, ~dag), "spearman_vs_n_sorted": spearman(s, n_sorted)} for name, s in scores.items()},
        "per_feature": {k: {"spearman_vs_outcome": spearman(F[:, j], code.astype(float)), "auc_success_vs_failure": auc(F[:, j], code, 2, 0),
                            "auc_success_vs_partial": auc(F[:, j], code, 1, 0)}
                        for j, k in enumerate(FEATURES)},
        "per_feature_per_parcel": {k: {"spearman_vs_outcome": spearman(Fpp[:, FEATURES.index(k)], code.astype(float)),
                                       "auc_success_vs_failure": auc(Fpp[:, FEATURES.index(k)], code, 2, 0)} for k in PER_PARCEL},
        "tercile_table_score": {"columns": ["best third", "middle third", "worst third"], "rows": tercile_table(score, code)},
        "tercile_table_score_per_parcel": {"columns": ["best third", "middle third", "worst third"], "rows": tercile_table(score_pp, code)},
        "outcome_feature_medians": {k: {f: float(np.median(F[code == v, j])) for j, f in enumerate(FEATURES)} for k, v in OUTCOME_CODE.items()},
        "mode_feature_medians": {m: {f: float(np.median(F[mask, j])) for j, f in enumerate(FEATURES)} for m, mask in (("mode_0", ~bim), ("mode_1", bim))},
        "active_arm_sets": {",".join(k): int(v) for k, v in __import__("collections").Counter(tuple(r["active_arms"]) for r in keep).items()},
    }
    per_item = []
    for i, r in enumerate(keep):
        per_item.append({**r, "score": float(score[i]), "score_all7": float(score7[i]),
                         "score_per_parcel": None if not np.isfinite(score_pp[i]) else float(score_pp[i]),
                         **{f"{k}_per_parcel": None if not pp[i] else float(Fpp[i, FEATURES.index(k)]) for k in PER_PARCEL}})
    result = {
        "experiment": "a5_quality_teleop",
        "date": _dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {"data_root": str(a.data_root), "spec": str(a.spec), "split": a.split, "arms": a.arms, "min_arm_path": a.min_arm_path,
                   "features": list(FEATURES), "score_features": list(SCORE_FEATURES), "params": params.to_dict(),
                   "outcome_code": OUTCOME_CODE, "task_progress": spec["task_progress"],
                   "features_teleop": "A1 episode_features unchanged, run per arm on its engaged frames (state==4 span); duration = longest span, counts and path summed over arms with path >= min_arm_path, path ratio and jerk averaged",
                   "score": "A1 4-feature heuristic: mean z-score of log1p(duration, path_ratio, pauses, reversals), higher = worse, z-scored over the episodes used",
                   "score_per_parcel": "same, with duration, path length, pauses, reversals, toggles divided by the number of correctly sorted parcels; episodes with 0 sorted excluded",
                   "mode": "HDF5 attr mode; mode_0 vs mode_1 strata. Both arms move in most mode-0 episodes, so mode is not single- vs bimanual",
                   "auc": "positive class = failure (or not-success); score higher = worse, so AUC > 0.5 means the score ranks failures as worse",
                   "command": "python experiments/a5_quality_teleop.py <data_root> configs/sorting_spec.yaml"},
        "metrics": metrics,
        "per_item": per_item,
        "notes": "Outcome labels encode task completion: failures are aborted episodes with 0-2 parcels sorted, so raw duration-type features are biased toward rating failures as good. No operator labels exist, so A1's learned leave-one-operator-out ranker is not applicable.",
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    s = metrics["scores"]
    for name in scores:
        b = s[name]["all"]
        print(f"{name:18s} n={b['n']} rho={b['spearman_vs_outcome']['rho']} AUC s-vs-f={b['auc_success_vs_failure']['auc']} AUC s-vs-p={b['auc_success_vs_partial']['auc']} AUC s-vs-not={b['auc_success_vs_not_success']['auc']}")
    return result


if __name__ == "__main__":
    main()
