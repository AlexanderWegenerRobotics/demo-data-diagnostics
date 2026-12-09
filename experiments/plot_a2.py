from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "all": "all\n(300)",
    "score_top200": "score\nbest 200",
    "random200": "random\n200",
    "tier_oracle200": "tier oracle\n200",
    "score_bottom200": "score\nworst 200",
}
BAR = "#4a8fd9"
REF = "#b8b8b8"
INK = "#333333"


def style(ax) -> None:
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)


def seeds(items: list[dict], cond: str, key: str) -> list[float]:
    return [p[key] for p in items if p["condition"] == cond and p["complete"] and p[key] is not None]


def plot_filtering(res: dict, key: str, out: Path) -> None:
    items = res["per_item"]
    order = [c for c in res["metrics"]["filter_order"] if seeds(items, c, key)]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    rng = np.random.default_rng(0)
    for i, c in enumerate(order):
        v = np.array(seeds(items, c, key))
        color = REF if c in ("all", "random200") else BAR
        ax.bar(i, v.mean(), width=0.6, color=color, edgecolor="white", linewidth=2)
        if len(v) > 1:
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), color=INK, capsize=4, linewidth=1)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=INK, zorder=3, linewidths=0)
        ax.text(i, min(v.mean() + (v.std(ddof=1) if len(v) > 1 else 0) + 0.03, 1.02), f"{v.mean():.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(order)), [LABELS.get(c, c) for c in order])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(f"success rate ({key.replace('_', ' ')})", fontsize=9)
    n = res["config"]["rollout"]["n"]
    ax.set_title(f"Square-MH, BC-RNN low-dim: filtering by trajectory quality score\nmean ± std over seeds, {n} rollouts per checkpoint, dots = seeds", fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")


def plot_scaling(res: dict, key: str, out: Path) -> None:
    items = res["per_item"]
    order = [c for c in res["metrics"]["scale_order"] if seeds(items, c, key)]
    n = [next(p["n_demos"] for p in items if p["condition"] == c) for c in order]
    vals = [np.array(seeds(items, c, key)) for c in order]
    mean = np.array([v.mean() for v in vals])
    std = np.array([v.std(ddof=1) if len(v) > 1 else 0.0 for v in vals])
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.fill_between(n, mean - std, mean + std, color=BAR, alpha=0.15, linewidth=0)
    ax.plot(n, mean, color=BAR, linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    for x, v in zip(n, vals):
        ax.scatter(np.full(len(v), x), v, s=10, color=INK, zorder=3, linewidths=0)
    for x, m in zip(n, mean):
        ax.annotate(f"{m:.2f}", (x, m), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(n, [str(x) for x in n])
    ax.minorticks_off()
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("# demonstrations (random subset, log scale)", fontsize=9)
    ax.set_ylabel(f"success rate ({key.replace('_', ' ')})", fontsize=9)
    ax.set_title("Square-MH, BC-RNN low-dim: data scaling\nmean ± std over seeds, dots = seeds", fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=root / "results" / "a2_filtering_square.json")
    ap.add_argument("--key", default="best_success", help="best_success | last_success | last5_mean_success")
    ap.add_argument("--out-dir", type=Path, default=root / "results")
    ap.add_argument("--tag", default="", help="suffix for the output file names, e.g. reeval")
    args = ap.parse_args()
    res = json.loads(args.json.read_text())
    suffix = ("" if args.key == "best_success" else f"_{args.key}") + (f"_{args.tag}" if args.tag else "")
    plot_filtering(res, args.key, args.out_dir / f"a2_filtering_square{suffix}.png")
    plot_scaling(res, args.key, args.out_dir / f"a2_scaling_square{suffix}.png")


if __name__ == "__main__":
    main()
