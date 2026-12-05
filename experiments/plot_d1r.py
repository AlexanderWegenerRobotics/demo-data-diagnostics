from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#333333"
COLORS = {"base": "#b8b8b8", "random": "#9ec5f0", "targeted": "#1d4f91"}
LABELS = {"base": "base", "random": "+ random", "targeted": "+ targeted"}


def density_map(ax, xy: np.ndarray, d: np.ndarray, vmax: float, title: str, median: float, axis: str, picks: list | None, base: list) -> None:
    xs = sorted(set(xy[:, 0].round(6)))
    ys = sorted(set(xy[:, 1].round(6)))
    M = np.full((len(xs), len(ys)), np.nan)
    for (x, y), v in zip(xy.round(6), d):
        M[xs.index(x), ys.index(y)] = v
    dx = xs[1] - xs[0] if len(xs) > 1 else 0.05
    dy = ys[1] - ys[0] if len(ys) > 1 else 0.05
    im = ax.imshow(M, origin="lower", extent=[ys[0] - dy / 2, ys[-1] + dy / 2, xs[0] - dx / 2, xs[-1] + dx / 2], cmap="Greys", vmin=0, vmax=vmax, aspect="equal")
    if base:
        b = np.array(base)
        ax.scatter(b[:, 1], b[:, 0], s=6, color="white", edgecolors=INK, linewidths=0.3, zorder=3)
    if picks:
        p = np.array(picks)
        ax.scatter(p[:, 1], p[:, 0], s=14, color="#d9534f", edgecolors="white", linewidths=0.6, zorder=4)
    if axis == "y":
        ax.axvline(median, color=INK, linestyle="--", linewidth=1)
    else:
        ax.axhline(median, color=INK, linestyle="--", linewidth=1)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("can y [m]", fontsize=8)
    ax.set_ylabel("can x [m]", fontsize=8)
    ax.tick_params(labelsize=7)
    return im


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=root / "results" / "d1r_pool_selection.json")
    ap.add_argument("--selection", type=Path, default=root / "results" / "d1r_selection.json")
    ap.add_argument("--spawns", type=Path, default=root / "results" / "c3r_spawns.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    res = json.loads(args.json.read_text())
    sel = json.loads(args.selection.read_text())
    sp = json.loads(args.spawns.read_text())
    m = res["metrics"]
    xy = np.array(m["grid_xy"])
    dens = {k: np.array(v) for k, v in m["grid_density"].items()}
    vmax = max(v.max() for v in dens.values())
    pos = {p["episode_id"]: [p["x"], p["y"]] for p in sp["per_item"]}
    base_xy = [pos[i] for i in pos if i not in {p["episode_id"] for p in sel["per_item"]}]
    out = args.out or args.json.with_suffix(".png")

    maps = [("base", "before: base training set", None)]
    maps += [(n, f"after: + {n.replace('_', ' ')} ({len(s['episode_ids'])})", [pos[i] for i in s["episode_ids"]]) for n, s in sel["selections"].items()]
    fig = plt.figure(figsize=(3.6 * len(maps), 7.2))
    gs = fig.add_gridspec(2, len(maps), height_ratios=[1.15, 1])
    axis = sp["config"]["axis"]
    median = sp["metrics"]["median"]
    for i, (name, title, picks) in enumerate(maps):
        ax = fig.add_subplot(gs[0, i])
        density_map(ax, xy, dens[name], vmax, title, median, axis, picks, base_xy)

    ax = fig.add_subplot(gs[1, :])
    conds = [c for c in ("base", "random", "targeted") if c in m["per_condition"]]
    regions = ("overall", "in_gap", "out_of_gap")
    w = 0.8 / len(conds)
    rng = np.random.default_rng(0)
    for j, c in enumerate(conds):
        for i, r in enumerate(regions):
            d = m["per_condition"][c]["region"][r]
            x = i + (j - (len(conds) - 1) / 2) * w
            ax.bar(x, d["mean"], width=w * 0.92, color=COLORS[c], edgecolor="white", linewidth=2, label=LABELS[c] if i == 0 else None)
            if d["std"] is not None:
                ax.errorbar(x, d["mean"], yerr=d["std"], color=INK, capsize=3, linewidth=1)
            ax.scatter(x + rng.uniform(-w * 0.15, w * 0.15, len(d["per_seed"])), d["per_seed"], s=10, color=INK, zorder=3, linewidths=0)
            ax.text(x, min(d["mean"] + (d["std"] or 0) + 0.03, 1.02), f"{d['mean']:.2f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(regions)), ["all cells", "former gap", "covered side"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("success rate", fontsize=8)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False, ncol=len(conds), loc="upper right")
    n = res["config"]["n_per_cell"]
    fig.suptitle(f"Can-PH, BC-RNN: {sel['config']['budget']} extra demos chosen by spawn density vs. at random (mean ± std over seeds, {n} rollouts per cell)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
