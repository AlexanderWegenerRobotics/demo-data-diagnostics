"""Plots for C4 from results/c4_phase_density.json and results/c4_planted_bias.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
GRAY = "#9c9c9c"
TEXT = "#333333"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#257de0", "#ececec", "#f47230"])


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def band(ax, x, stats, color, label, ls="-"):
    p50 = np.array([s["p50"] if s["p50"] is not None else np.nan for s in stats])
    p25 = np.array([s["p25"] if s["p25"] is not None else np.nan for s in stats])
    p75 = np.array([s["p75"] if s["p75"] is not None else np.nan for s in stats])
    ax.fill_between(x, p25, p75, color=color, alpha=0.15, lw=0)
    ax.plot(x, p50, color=color, lw=2, ls=ls, label=label)


def plot_phase(d: dict, out: Path) -> None:
    pdat, m = d["plot_data"], d["metrics"]
    x = np.array(pdat["tnorm_centers"])
    phases = pdat["phases"]
    colors = dict(zip(phases, SERIES))
    act = m["active_only"]
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.6, 1], height_ratios=[1, 1, 0.55], hspace=0.35, wspace=0.28)
    a1, a2, a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[2, 0])
    b1, b2 = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    band(a1, x, pdat["density_val_full9_active"], SERIES[0], "val episodes, active arm")
    band(a1, x, pdat["density_val_full9"], GRAY, "val episodes, all engaged frames", ls="--")
    a1.plot(x, [s["p50"] for s in pdat["density_train_loo_full9"]], color=SERIES[2], lw=2, label="training pool, leave-one-episode-out")
    a1.set_ylabel("kNN state density", color=TEXT, fontsize=9)
    a1.set_title("State density along the episode (median, IQR)", color=TEXT, fontsize=10, loc="left")
    a1.legend(fontsize=7, frameon=False)
    band(a2, x, pdat["error_pos10_active"], SERIES[1], "ACT error @0.5 s, active arm")
    band(a2, x, pdat["error_pos10"], GRAY, "ACT error @0.5 s, all rows", ls="--")
    a2.plot(x, [s["p50"] for s in pdat["hold10"]], color=TEXT, lw=1, ls=":", label="hold baseline @0.5 s, all rows")
    a2.set_ylabel("position error (mm)", color=TEXT, fontsize=9)
    a2.set_title("ACT open-loop chunk error (gripper-open frames only)", color=TEXT, fontsize=10, loc="left")
    a2.legend(fontsize=7, frameon=False)
    bottom = np.zeros(len(x))
    w = x[1] - x[0]
    for ph in phases:
        f = np.array(pdat["phase_fraction"][ph])
        a3.bar(x, f, width=w * 0.92, bottom=bottom, color=colors[ph], label=ph, edgecolor="white", lw=0.5)
        bottom += f
    a3.set_ylabel("phase share", color=TEXT, fontsize=9)
    a3.set_xlabel("normalized episode time", color=TEXT, fontsize=9)
    a3.legend(fontsize=7, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.45))
    for ax in (a1, a2, a3):
        ax.set_xlim(0, 1)
        style(ax)
    show = [p for p in phases if act["per_phase"][p]["val_frames"] > 0]
    xi = np.arange(len(show))
    dens = [act["per_phase"][p]["density_val"]["full9"]["p50"] for p in show]
    b1.bar(xi, dens, color=[colors[p] for p in show], width=0.6)
    b1.set_xticks(xi, show, fontsize=8)
    b1.set_title("Median density per phase (active arm)", color=TEXT, fontsize=10, loc="left")
    style(b1)
    eb = [p for p in show if act["per_phase"][p]["error"]["pos_mm@10"]["n"] > 0]
    xe = np.arange(len(eb))
    for j, (c, lab, col) in enumerate([("pos_mm@10", "ACT @0.5 s", SERIES[1]), ("hold_mm@10", "hold @0.5 s", GRAY), ("pos_mm@39", "ACT @2 s", SERIES[0])]):
        b2.bar(xe + (j - 1) * 0.26, [act["per_phase"][p]["error"][c]["p50"] for p in eb], width=0.24, color=col, label=lab)
    b2.set_xticks(xe, eb, fontsize=8)
    b2.set_ylabel("median error (mm)", color=TEXT, fontsize=9)
    b2.set_title("Median error per phase (active arm)", color=TEXT, fontsize=10, loc="left")
    b2.legend(fontsize=7, frameon=False, loc="upper left")
    style(b2)
    r = act["spearman_ep_arm_phase_medians"]["full9"]
    txt = (f"Spearman density vs error, (episode, arm, phase) medians, active arm, n={r['pos_mm@10']['n']}:\n"
           f"  @0.5 s rho={r['pos_mm@10']['rho']:.2f}   @2 s rho={r['pos_mm@39']['rho']:.2f}   excess over hold rho={r['excess_mm@10']['rho']:.2f}")
    fig.text(0.62, 0.17, txt, fontsize=8, color=TEXT, va="top")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_bias(d: dict, out: Path) -> None:
    pdat, m = d["plot_data"], d["metrics"]["subsets"]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5), gridspec_kw={"width_ratios": [1.2, 1, 1.1], "hspace": 0.45, "wspace": 0.35})
    mx, my = np.array(pdat["mesh_x"]), np.array(pdat["mesh_y"])
    diff = np.array(pdat["bias_x_low"]["mesh_diff_full_minus_subset"], float)
    lim = np.nanmax(np.abs(diff))
    im = ax[0, 0].pcolormesh(my, mx, diff.T, cmap=DIVERGING, vmin=-lim, vmax=lim, shading="auto")
    sp = np.array(pdat["bias_x_low"]["subset_spawns_xy"])
    ax[0, 0].scatter(sp[:, 1], sp[:, 0], s=4, color=TEXT, lw=0)
    xs = d["config"]["x_split_median_episode_mean_x"]
    ax[0, 0].axhline(xs, color=TEXT, lw=1, ls="--")
    ax[0, 0].set_xlabel("y (m)", fontsize=9, color=TEXT)
    ax[0, 0].set_ylabel("x (m)", fontsize=9, color=TEXT)
    ax[0, 0].set_title("bias_x_low: xy density, full minus subset", fontsize=10, color=TEXT, loc="left")
    fig.colorbar(im, ax=ax[0, 0], fraction=0.046)
    s = m["bias_x_low"]
    ax[0, 1].bar(np.arange(4), s["flag_rate_by_x_quartile_own"], color=[SERIES[0]] * 3 + [SERIES[1]], width=0.6)
    ax[0, 1].axhline(d["config"]["percentile"] / 100, color=GRAY, ls="--", lw=1)
    ax[0, 1].set_xticks(np.arange(4), ["x Q1", "x Q2", "x Q3", "x Q4"], fontsize=8)
    ax[0, 1].set_ylabel("flagged fraction of spec samples", fontsize=9, color=TEXT)
    ax[0, 1].set_title("Flag rate by x quartile", fontsize=10, color=TEXT, loc="left")
    yl = np.array(pdat["yaw_line_deg"])
    ax[1, 0].axvspan(45, 90, color="#f2a600", alpha=0.12, lw=0)
    ax[1, 0].plot(yl, pdat["full_yaw_profile"], color=GRAY, lw=2, label="all episodes")
    ax[1, 0].plot(yl, pdat["bias_yaw_half"]["yaw_profile_subset"], color=SERIES[0], lw=2, label="bias_yaw_half subset")
    ax[1, 0].text(67.5, ax[1, 0].get_ylim()[1] * 0.95, "removed half", ha="center", fontsize=8, color=TEXT)
    ax[1, 0].set_xlabel("folded parcel yaw (deg)", fontsize=9, color=TEXT)
    ax[1, 0].set_ylabel("mean spawn density over xy", fontsize=9, color=TEXT)
    ax[1, 0].set_title("bias_yaw_half: density along yaw", fontsize=10, color=TEXT, loc="left")
    ax[1, 0].legend(fontsize=7, frameon=False, loc="lower left")
    s = m["bias_yaw_half"]
    ax[1, 1].bar(np.arange(4), s["flag_rate_by_yaw_quarter_own"], color=[SERIES[0]] * 2 + [SERIES[1]] * 2, width=0.6)
    ax[1, 1].axhline(d["config"]["percentile"] / 100, color=GRAY, ls="--", lw=1)
    ax[1, 1].set_xticks(np.arange(4), ["0-22.5", "22.5-45", "45-67.5", "67.5-90"], fontsize=8)
    ax[1, 1].set_ylabel("flagged fraction of spec samples", fontsize=9, color=TEXT)
    ax[1, 1].set_title("Flag rate by yaw quarter (deg)", fontsize=10, color=TEXT, loc="left")
    for r, name in enumerate(("bias_x_low", "bias_yaw_half")):
        s = m[name]
        sc, ctrl = s["scores"]["own"]["samples"], s["random_control_mean"]["own"]["samples"]
        vals = [sc["recall"], ctrl["recall"], sc["false_alarm"], ctrl["false_alarm"]]
        ax[r, 2].bar([0, 1, 3, 4], vals, color=[SERIES[1], GRAY, SERIES[0], GRAY], width=0.8)
        ax[r, 2].set_xticks([0.5, 3.5], ["recall (removed region)", "false alarm (kept region)"], fontsize=8)
        ax[r, 2].set_ylim(0, 1)
        ax[r, 2].set_title(f"{name}: subset (color) vs random subset (gray)\nAUC {sc['auc_low_density_is_removed']:.2f} vs {ctrl['auc_low_density_is_removed']:.2f}, n={s['n_episodes']} episodes",
                           fontsize=9, color=TEXT, loc="left")
        for xx, v in zip([0, 1, 3, 4], vals):
            ax[r, 2].text(xx, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=TEXT)
    for a in ax.ravel():
        style(a)
    ax[0, 0].grid(False)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", default="results/c4_phase_density.json")
    p.add_argument("--bias", default="results/c4_planted_bias.json")
    a = p.parse_args(argv)
    for src, fn in ((a.phase, plot_phase), (a.bias, plot_bias)):
        src = Path(src)
        if src.exists():
            fn(json.loads(src.read_text()), src.with_suffix(".png"))
            print(f"[ok] {src.with_suffix('.png')}")


if __name__ == "__main__":
    main()
