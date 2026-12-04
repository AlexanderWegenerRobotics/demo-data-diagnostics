"""A5 plot: A1 features and scores by teleop episode outcome."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTCOMES = ("success", "partial", "failure")
COLORS = ("#9ec5f0", "#4a8fd9", "#1d4f91")
LABELS = {
    "duration": "duration [s]",
    "path_length": "EE path length, both arms [m]",
    "path_ratio": "path-length ratio",
    "pauses": "pauses [#]",
    "reversals": "velocity reversals [#]",
    "mean_jerk": "mean jerk [m/s³]",
    "gripper_toggles": "gripper toggles [#]",
    "score": "score, 4 features (higher = worse)",
    "score_all7": "score, all 7 features",
    "score_per_parcel": "score per sorted parcel",
}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=root / "results" / "a5_quality_teleop.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.json.with_suffix(".png")
    res = json.loads(args.json.read_text())
    items, m = res["per_item"], res["metrics"]
    panels = list(res["config"]["features"]) + ["score_all7", "score", "score_per_parcel"]
    stat = {k: (v["spearman_vs_outcome"]["rho"], v["auc_success_vs_failure"]["auc"], v["auc_success_vs_partial"]["auc"]) for k, v in m["per_feature"].items()}
    for k in ("score", "score_all7", "score_per_parcel"):
        b = m["scores"][k]["all"]
        stat[k] = (b["spearman_vs_outcome"]["rho"], b["auc_success_vs_failure"]["auc"], b["auc_success_vs_partial"]["auc"])
    rng = np.random.default_rng(0)
    ncol = 5
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.9 * nrow))
    for ax, key in zip(axes.flat, panels):
        data = [np.array([it[key] for it in items if it["outcome"] == o and it[key] is not None], float) for o in OUTCOMES]
        for i, (d, c) in enumerate(zip(data, COLORS)):
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=8, color=c, alpha=0.6, linewidths=0)
        ax.boxplot(data, positions=range(3), widths=0.5, showfliers=False,
                   medianprops={"color": "black", "linewidth": 1.5},
                   boxprops={"linewidth": 1}, whiskerprops={"linewidth": 1}, capprops={"linewidth": 1})
        ax.set_xticks(range(3), [f"{o}\nn={len(d)}" for o, d in zip(OUTCOMES, data)])
        r, au, ap_ = stat[key]
        ax.set_title(f"{LABELS.get(key, key)}\nρ = {r:+.2f}, AUC vs fail {au:.2f}, vs partial {ap_:.2f}", fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"Teleop sorting: trajectory features by episode outcome (n = {m['n_episodes_used']}; AUC > 0.5 = feature higher in the non-success group)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
