"""Plot results/c1_knn_coverage.json: spawn-density heatmap, along-trajectory density histogram, per-cell table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json", nargs="?", default="results/c1_knn_coverage.json")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    r = json.loads(Path(a.json).read_text())
    m, pd, cells = r["metrics"], r["plot_data"], r["per_item"]
    rng = r["config"]["spec_ranges"]
    spawns = np.array([[e["spawn"]["x"], e["spawn"]["y"]] for e in r["per_episode"]])

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(14, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1.25])

    ax = fig.add_subplot(gs[0])
    D = np.asarray(pd["mesh_density_xy"])
    im = ax.pcolormesh(pd["mesh_x"], pd["mesh_y"], D, cmap="Blues", shading="auto")
    ax.contour(pd["mesh_x"], pd["mesh_y"], D, levels=[m["threshold_spawn_xy"]], colors="#444444", linewidths=1, linestyles="--")
    ax.scatter(spawns[:, 0], spawns[:, 1], s=10, c="#222222", lw=0, label=f"training spawns (n={m['n_episodes']})")
    unc = np.array([c["uncovered"] for c in cells])
    gx = np.array([c["x"] for c in cells])
    gy = np.array([c["y"] for c in cells])
    ax.scatter(gx[~unc], gy[~unc], s=18, marker="o", facecolors="none", edgecolors="#c0392b", lw=1)
    ax.scatter(gx[unc], gy[unc], s=60, marker="x", c="#c0392b", lw=1.6)
    ax.scatter([], [], marker="x", c="#c0392b", label="grid cell, uncovered")
    ax.scatter([], [], marker="o", facecolors="none", edgecolors="#c0392b", label="grid cell, covered")
    ax.set_xlim(rng["x"])
    ax.set_ylim(rng["y"])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("spawn x [m]")
    ax.set_ylabel("spawn y [m]")
    ax.set_title("(a) spawn density over the task spec (x, y)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), fontsize=8, frameon=False, ncol=2)
    fig.colorbar(im, ax=ax, shrink=0.8, label="kNN density (k=%d), dashed = threshold" % r["config"]["k"])

    ax = fig.add_subplot(gs[1])
    edges = np.asarray(pd["traj_density_hist_edges_log10"])
    ax.stairs(pd["traj_density_hist"], edges, fill=True, color="#9ecae1", edgecolor="#3182bd")
    ax.axvline(np.log10(m["threshold_state_home"]), color="#444444", ls="--", lw=1, label="threshold (10th pct of t=0 states)")
    gb = np.log10([c["density_state_home"] for c in cells])
    ymax = max(pd["traj_density_hist"]) if pd["traj_density_hist"] else 1
    ax.plot(gb, np.full_like(gb, -0.04 * ymax), "|", color="#c0392b", ms=10, label="grid queries (EE at home)")
    ax.set_xlabel("log10 kNN density, gripper-relative state")
    ax.set_ylabel("timesteps (leave-one-episode-out)")
    ax.set_title("(b) density along training trajectories")
    ax.legend(fontsize=8, frameon=False)

    ax = fig.add_subplot(gs[2])
    ax.axis("off")
    rows = [[c["grid_index"], f"{c['x']:.3f}", f"{c['y']:.3f}", f"{c['density_spawn']:.1f}", f"{c['density_state_home']:.2f}",
             "uncovered" if c["uncovered"] else ""] for c in cells]
    tab = ax.table(cellText=rows, colLabels=["cell", "x", "y", "dens (a)", "dens (b)", "label"], loc="upper center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(7)
    tab.scale(1, 0.9)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if i > 0 and rows[i - 1][5]:
            cell.set_text_props(color="#c0392b")
    ax.set_title(f"per-cell densities; uncovered {m['n_uncovered_cells']}/{len(cells)} cells, "
                 f"{100 * m['uncovered_spec_fraction']:.0f}% of spec", fontsize=9)

    out = Path(a.out) if a.out else Path(a.json).with_suffix(".png")
    fig.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()
