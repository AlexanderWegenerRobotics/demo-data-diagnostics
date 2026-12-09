from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TIERS = ("better", "okay", "worse")
COLORS = ("#9ec5f0", "#4a8fd9", "#1d4f91")
LABELS = {
    "duration": "duration [s]",
    "path_length": "EE path length [m]",
    "path_ratio": "path-length ratio",
    "pauses": "pauses [#]",
    "reversals": "velocity reversals [#]",
    "mean_jerk": "mean jerk [m/s³]",
    "gripper_toggles": "gripper toggles [#]",
    "score": "score, 4 features (higher = worse)",
    "score_all7": "score, all 7 features",
    "learned_score": "learned score, held-out operator",
}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=root / "results" / "a1_quality_vs_tiers.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.json.with_suffix(".png")

    res = json.loads(args.json.read_text())
    items = res["per_item"]
    m = res["metrics"]
    panels = list(res["config"]["features"]) + ["score_all7", "score", "learned_score"]
    rho = {k: v["rho"] for k, v in m["per_feature_spearman_vs_tier"].items()}
    rho["score"] = m["spearman_score_vs_tier"]["rho"]
    rho["score_all7"] = m["spearman_score_all7_vs_tier"]["rho"]
    rho["learned_score"] = m["spearman_learned_vs_tier"]["rho"]

    rng = np.random.default_rng(0)
    ncol = 5
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.8 * nrow))
    for ax, key in zip(axes.flat, panels):
        data = [np.array([it[key] for it in items if it["tier"] == t]) for t in TIERS]
        for i, (d, c) in enumerate(zip(data, COLORS)):
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=8, color=c, alpha=0.55, linewidths=0)
        ax.boxplot(data, positions=range(3), widths=0.5, showfliers=False,
                   medianprops={"color": "black", "linewidth": 1.5},
                   boxprops={"linewidth": 1}, whiskerprops={"linewidth": 1}, capprops={"linewidth": 1})
        ax.set_xticks(range(3), TIERS)
        ax.set_title(f"{LABELS.get(key, key)}\nSpearman ρ = {rho[key]:+.2f}", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    n = m["spearman_score_vs_tier"]["n"]
    fig.suptitle(f"{res['config']['dataset']}: trajectory features by operator tier (n = {n})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
