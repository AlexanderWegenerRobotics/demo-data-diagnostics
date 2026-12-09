from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diagnostics.io import load_robomimic
from diagnostics.quality import FEATURES, SCORE_FEATURES, QualityParams, feature_matrix, heuristic_score, learned_score_loo

TIER_CODE = {"better": 0, "okay": 1, "worse": 2}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def spearman(x: np.ndarray, y: np.ndarray) -> dict:
    r = spearmanr(x, y)
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(len(x))}


def auc_better_vs_worse(score: np.ndarray, tier: np.ndarray) -> float:
    m = tier != 1
    return float(roc_auc_score(tier[m] == 2, score[m]))


def tercile_table(score: np.ndarray, tier: np.ndarray) -> dict:
    edges = np.quantile(score, [1 / 3, 2 / 3])
    terc = np.digitize(score, edges)
    return {name: [int(np.sum((tier == code) & (terc == t))) for t in range(3)] for name, code in TIER_CODE.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="A1: trajectory quality features vs. RoboMimic-MH operator tiers")
    ap.add_argument("hdf5", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "a1_quality_vs_tiers.json")
    ap.add_argument("--dataset-name", default=None)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--experiment", default="a1_quality_vs_tiers")
    args = ap.parse_args()

    params = QualityParams()
    episodes = load_robomimic(args.hdf5)
    nan_eps = [ep["episode_id"] for ep in episodes if any(np.isnan(ep[k]).any() for k in ("obs", "act", "ee_pos", "ee_quat", "gripper"))]
    n_loaded = len(episodes)
    episodes = [ep for ep in episodes if ep["meta"]["tier"] in TIER_CODE]
    if not episodes:
        sys.exit("no episodes with tier labels found in mask/")

    F = feature_matrix(episodes, params)
    tier = np.array([TIER_CODE[ep["meta"]["tier"]] for ep in episodes])
    ops = np.array([ep["meta"]["operator"] or ep["meta"]["tier"] for ep in episodes])

    score = heuristic_score(F)
    score_all = heuristic_score(F, FEATURES)
    learned, coef = learned_score_loo(F, tier, ops, C=args.C)

    per_feature = {k: spearman(F[:, i], tier) for i, k in enumerate(FEATURES)}
    tier_means = {name: {k: float(F[tier == code, i].mean()) for i, k in enumerate(FEATURES)} for name, code in TIER_CODE.items()}
    per_operator = {
        op: {
            "tier": episodes[int(np.flatnonzero(ops == op)[0])]["meta"]["tier"],
            "n": int((ops == op).sum()),
            "score_mean": float(score[ops == op].mean()),
            "learned_mean": float(learned[ops == op].mean()),
            **{k: float(F[ops == op, i].mean()) for i, k in enumerate(FEATURES)},
        }
        for op in sorted(set(ops))
    }

    result = {
        "experiment": args.experiment,
        "date": _dt.date.today().isoformat(),
        "git": git_sha(),
        "config": {
            "hdf5": args.hdf5.name,
            "dataset": args.dataset_name or args.hdf5.stem,
            "features": list(FEATURES),
            "params": params.to_dict(),
            "tier_code": TIER_CODE,
            "score_features": list(SCORE_FEATURES),
            "heuristic": "mean z-score of log1p(score_features), higher = worse; score_all7 uses all features",
            "learned": f"multinomial logistic regression on standardized log1p features, C={args.C}, leave-one-operator-out, score = expected tier",
            "dt": episodes[0]["dt"],
        },
        "metrics": {
            "n_episodes_loaded": n_loaded,
            "n_episodes_with_tier": len(episodes),
            "episodes_with_nan": nan_eps,
            "spearman_score_vs_tier": spearman(score, tier),
            "spearman_score_all7_vs_tier": spearman(score_all, tier),
            "spearman_learned_vs_tier": spearman(learned, tier),
            "auc_better_vs_worse": {"heuristic": auc_better_vs_worse(score, tier), "heuristic_all7": auc_better_vs_worse(score_all, tier), "learned": auc_better_vs_worse(learned, tier)},
            "per_feature_spearman_vs_tier": per_feature,
            "tercile_table_heuristic": {"columns": ["best third", "middle third", "worst third"], "rows": tercile_table(score, tier)},
            "tercile_table_learned": {"columns": ["best third", "middle third", "worst third"], "rows": tercile_table(learned, tier)},
            "tier_feature_means": tier_means,
            "per_operator": per_operator,
            "learned_coef_full_fit": coef,
        },
        "per_item": [
            {
                "episode_id": ep["episode_id"],
                "operator": ep["meta"]["operator"],
                "tier": ep["meta"]["tier"],
                "score": float(score[i]),
                "score_all7": float(score_all[i]),
                "learned_score": float(learned[i]),
                **{k: float(F[i, j]) for j, k in enumerate(FEATURES)},
            }
            for i, ep in enumerate(episodes)
        ],
        "notes": "",
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    m = result["metrics"]
    print(f"all-7 heuristic rho={m['spearman_score_all7_vs_tier']['rho']:.3f}")
    print(f"n={len(episodes)}  heuristic rho={m['spearman_score_vs_tier']['rho']:.3f} (p={m['spearman_score_vs_tier']['p']:.2g})  "
          f"learned rho={m['spearman_learned_vs_tier']['rho']:.3f} (p={m['spearman_learned_vs_tier']['p']:.2g})")
    print("AUC better-vs-worse:", {k: round(v, 3) for k, v in m["auc_better_vs_worse"].items()})
    for k, v in per_feature.items():
        print(f"  {k:16s} rho={v['rho']:+.3f}  p={v['p']:.2g}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
