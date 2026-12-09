from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#333333"
GAP = "#d9534f"
OUT = "#4a8fd9"


def cell_table(items: list[dict], cond: str) -> dict:
    cells = {}
    for p in items:
        if p["condition"] != cond:
            continue
        c = cells.setdefault(p["grid_index"], {"x": p["x"], "y": p["y"], "k": 0, "n": 0, "d": p["density_train"], "gap": p["in_gap"]})
        c["k"] += p["n_success"]
        c["n"] += p["n"]
    return cells


def heat(ax, cells: dict, value, cmap: str, vmin, vmax, title: str, fmt: str, median: float, axis: str, spawns: list[dict] | None = None):
    xs = sorted({c["x"] for c in cells.values()})
    ys = sorted({c["y"] for c in cells.values()})
    M = np.full((len(xs), len(ys)), np.nan)
    for c in cells.values():
        M[xs.index(c["x"]), ys.index(c["y"])] = value(c)
    dx = (xs[1] - xs[0]) if len(xs) > 1 else 0.05
    dy = (ys[1] - ys[0]) if len(ys) > 1 else 0.05
    extent = [ys[0] - dy / 2, ys[-1] + dy / 2, xs[0] - dx / 2, xs[-1] + dx / 2]
    im = ax.imshow(M, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if np.isfinite(M[i, j]):
                dark = (M[i, j] - vmin) / max(vmax - vmin, 1e-9) > 0.6
                ax.text(y, x, format(M[i, j], fmt), ha="center", va="center", fontsize=6.5, color="white" if dark else INK)
    if spawns:
        for s in spawns:
            ax.scatter(s["y"], s["x"], s=5, color="white" if s["set"] == "gap_train" else "black", edgecolors=INK, linewidths=0.3, zorder=3)
    if axis == "y":
        ax.axvline(median, color=INK, linestyle="--", linewidth=1)
    else:
        ax.axhline(median, color=INK, linestyle="--", linewidth=1)
    ax.set_xlabel("can y [m]", fontsize=8)
    ax.set_ylabel("can x [m]", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=root / "results" / "c3r_planted_gap.json")
    ap.add_argument("--spawns", type=Path, default=root / "results" / "c3r_spawns.json")
    ap.add_argument("--condition", default="gap_train")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    res = json.loads(args.json.read_text())
    sp = json.loads(args.spawns.read_text())["per_item"]
    m = res["metrics"]
    pc = m["per_condition"][args.condition]
    cells = cell_table(res["per_item"], args.condition)
    out = args.out or args.json.with_name(f"c3r_planted_gap_{args.condition}.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    heat(axes[0], cells, lambda c: c["k"] / c["n"], "Blues", 0, 1,
         f"success per cell ({pc['n_seeds']} seeds × {res['config']['n_per_cell']} rollouts)", ".2f", m["median"], m["axis"])
    dmax = max(c["d"] for c in cells.values())
    heat(axes[1], cells, lambda c: c["d"], "Greys", 0, dmax, "spawn density of the training set (kNN, k=5)", ".1f", m["median"], m["axis"],
         [s for s in sp if s["set"] in ({"gap_train"} if args.condition == "gap_train" else {"gap_train", "pool"})])
    ax = axes[2]
    d = np.array([c["d"] for c in cells.values()])
    s = np.array([c["k"] / c["n"] for c in cells.values()])
    g = np.array([c["gap"] for c in cells.values()])
    ax.scatter(d[~g], s[~g], s=22, color=OUT, edgecolors="white", linewidths=1, label="training side", zorder=3)
    ax.scatter(d[g], s[g], s=22, color=GAP, edgecolors="white", linewidths=1, label="gap side", zorder=3)
    ax.axvline(pc["relative_threshold_p10"], color=INK, linestyle="--", linewidth=1, label="relative threshold (p10)")
    if pc["calibrated_threshold"]["threshold"] is not None:
        ax.axvline(pc["calibrated_threshold"]["threshold"], color=INK, linestyle=":", linewidth=1.2, label="calibrated threshold")
    rho = pc["spearman_density_vs_success"]
    ax.set_title(f"density vs. success, Spearman ρ = {rho['rho']:+.2f}", fontsize=9)
    ax.set_xlabel("spawn density", fontsize=8)
    ax.set_ylabel("success rate", fontsize=8)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    for sname in ("top", "right"):
        ax.spines[sname].set_visible(False)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    r = pc["region"]
    fig.suptitle(f"Can-PH, BC-RNN trained on {args.condition}: in-gap {r['in_gap']['success']:.2f}, out-of-gap {r['out_of_gap']['success']:.2f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
