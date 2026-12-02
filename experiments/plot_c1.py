"""Plot results/c1_knn_coverage.json: spawn-density heatmap, along-trajectory density histogram, per-cell table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

RED = "#c0392b"
GREY = "#7f7f7f"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json", nargs="?", default="results/c1_knn_coverage.json")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    r = json.loads(Path(a.json).read_text())
    m, pd, cells, cfg = r["metrics"], r["plot_data"], r["per_item"], r["config"]
    rng = cfg["spec_ranges"]
    spawns = np.asarray(pd["spawns_xy"])

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(15, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1, 1.0])

    ax = fig.add_subplot(gs[0])
    D = np.ma.masked_invalid(np.asarray(pd["mesh_density_xy"], float))
    im = ax.pcolormesh(pd["mesh_x"], pd["mesh_y"], D, cmap="Blues", shading="auto")
    ax.contour(pd["mesh_x"], pd["mesh_y"], D.filled(np.nan), levels=[m["threshold_spawn_xy"]], colors="#444444", linewidths=1, linestyles="--")
    for ex in cfg.get("exclusions", []):
        ax.add_patch(Circle(ex["center"], ex["radius"], fill=False, ec=GREY, lw=1, ls=":"))
        ax.text(rng["x"][1] - 0.004, ex["center"][1], ex.get("name", ""), color=GREY, fontsize=7, ha="right", va="center")
    ax.scatter(spawns[:, 0], spawns[:, 1], s=4, c="#222222", lw=0, label=f"object spawns (n={m['n_object_spawns']}, {m['n_episodes']} episodes)")
    lab = np.array([c["label"] for c in cells])
    gx = np.array([c["x"] for c in cells])
    gy = np.array([c["y"] for c in cells])
    sel = lab == "covered"
    ax.scatter(gx[sel], gy[sel], s=22, marker="o", facecolors="none", edgecolors=RED, lw=1, label="grid cell, covered")
    sel = lab == "uncovered"
    ax.scatter(gx[sel], gy[sel], s=60, marker="x", c=RED, lw=1.8, label="grid cell, uncovered")
    sel = lab == "excluded"
    ax.scatter(gx[sel], gy[sel], s=26, marker="s", facecolors="none", edgecolors=GREY, lw=1, label="grid cell, in bin exclusion zone")
    for c in cells:
        ax.annotate(str(c["grid_index"]), (c["x"], c["y"]), xytext=(4, 3), textcoords="offset points", fontsize=6, color="#555555")
    ax.set_xlim(rng["x"])
    ax.set_ylim(rng["y"])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("spawn x [m]")
    ax.set_ylabel("spawn y [m]")
    ax.set_title("(a) spawn density over the task spec (x, y)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.15, -0.12), fontsize=7.5, frameon=False, ncol=2)
    fig.colorbar(im, cax=ax.inset_axes([1.04, 0.1, 0.04, 0.8]), label=f"kNN density (k={cfg['k']}), dashed = threshold")

    ax = fig.add_subplot(gs[1])
    edges = np.asarray(pd["traj_density_hist_edges_log10"])
    counts = np.asarray(pd["traj_density_hist"])
    ax.stairs(counts, edges, fill=True, color="#9ecae1", edgecolor="#3182bd")
    ax.axvline(np.log10(m["threshold_state_home"]), color="#444444", ls="--", lw=1, label="threshold (10th pct, objects at first frame)")
    ok = [c for c in cells if not c["excluded"]]
    ex = [c for c in cells if c["excluded"]]
    ymax = counts.max() if counts.size else 1
    ax.plot(np.log10([c["density_state_home"] for c in ok]), np.full(len(ok), -0.04 * ymax), "|", color=RED, ms=10, label="grid queries, EE at home")
    ax.plot(np.log10([c["density_state_home"] for c in ex]), np.full(len(ex), -0.09 * ymax), "|", color=GREY, ms=10, label="grid queries in exclusion zone")
    ax.set_xlabel("log10 kNN density, gripper-relative state")
    ax.set_ylabel("training frames (leave-one-episode-out)")
    ax.set_title("(b) density along training trajectories")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    ax = fig.add_subplot(gs[2])
    ax.axis("off")
    rows = [[c["grid_index"], f"{c['x']:.3f}", f"{c['y']:.3f}", f"{c['density_spawn']:.1f}", f"{c['density_state_home']:.1f}",
             "" if c["label"] == "covered" else c["label"]] for c in cells]
    tab = ax.table(cellText=rows, colLabels=["cell", "x", "y", "dens (a)", "dens (b)", "label"], loc="upper center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(7)
    tab.scale(1, 0.95)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if i > 0 and rows[i - 1][5]:
            cell.set_text_props(color=RED if rows[i - 1][5] == "uncovered" else GREY)
    ax.set_title(f"(c) per-cell densities at yaw 0\n{m['n_uncovered_cells']} uncovered, {m['n_excluded_cells']} excluded of {len(cells)}; "
                 f"{100 * m['uncovered_spec_fraction']:.0f}% of feasible spec below thr.", fontsize=9)

    out = Path(a.out) if a.out else Path(a.json).with_suffix(".png")
    fig.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()
