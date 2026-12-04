"""C2 plot: kNN (C4) vs. VAE latent density on the planted biases and per phase, from results/c2_vae_density.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KNN, VAE, GRAY, TEXT = "#257de0", "#f47230", "#9c9c9c", "#333333"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=root / "results" / "c2_vae_density.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.json.with_suffix(".png")
    m = json.loads(args.json.read_text())["metrics"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.3], "wspace": 0.3})
    for j, (key, title) in enumerate((("auc_low_density_is_removed", "AUC (low density = removed region)"), ("recall", "Recall at the own 10% threshold"))):
        a = ax[j]
        x = np.arange(2)
        names = ["bias_x_low", "bias_yaw_half"]
        vals = [[m["bias"][b]["knn_c4"]["samples"][key] for b in names], [m["bias"][b]["knn_c4"]["random_control_mean"]["samples"][key] for b in names],
                [m["bias"][b]["vae"]["samples"][key] for b in names], [m["bias"][b]["vae_random_control_mean"]["samples"][key] for b in names]]
        cols = [KNN, "#b6d5f8", VAE, "#f9c3a6"]
        labs = ["kNN subset", "kNN random", "VAE subset", "VAE random"]
        for i, (v, c, lab) in enumerate(zip(vals, cols, labs)):
            a.bar(x + (i - 1.5) * 0.2, v, width=0.18, color=c, label=lab)
            for xx, vv in zip(x + (i - 1.5) * 0.2, v):
                a.text(xx, vv + 0.01, f"{vv:.2f}", ha="center", fontsize=7, color=TEXT)
        if key.startswith("auc"):
            a.axhline(0.5, color=GRAY, ls="--", lw=1)
            a.set_ylim(0, 1.05)
        a.set_xticks(x, names, fontsize=8)
        a.set_title(f"Planted bias, 2000 spec samples\n{title}", fontsize=9, color=TEXT, loc="left")
        if not key.startswith("auc"):
            a.set_ylim(0, max(max(v) for v in vals) * 1.35)
        a.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
        style(a)
    pp = m["phase"]["per_phase"]
    phases = [p for p in pp if pp[p]["vae_median"] is not None and pp[p]["knn_c4_median"] is not None]
    kv = np.array([pp[p]["knn_c4_median"] for p in phases])
    vv = np.array([pp[p]["vae_median"] for p in phases])
    x = np.arange(len(phases))
    ax[2].bar(x - 0.2, kv / kv.mean(), width=0.38, color=KNN, label="kNN (C4), active arm")
    ax[2].bar(x + 0.2, vv / vv.mean(), width=0.38, color=VAE, label="VAE latent, active windows")
    ax[2].axhline(1.0, color=GRAY, ls="--", lw=1)
    ax[2].set_xticks(x, phases, fontsize=8)
    ax[2].set_ylabel("median density / mean over phases", fontsize=8, color=TEXT)
    ax[2].set_title(f"Per-phase median density, 35 val episodes\nnormalized per method; Spearman of medians {m['phase']['spearman_phase_medians']:.2f} (n={m['phase']['n_phases']})", fontsize=9, color=TEXT, loc="left")
    ax[2].legend(fontsize=7, frameon=False)
    style(ax[2])
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
