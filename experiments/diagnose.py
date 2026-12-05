"""One-command diagnostic for a robomimic low-dim dataset: quality score per demo and coverage of the task spec.

Quality: A1's 4-feature trajectory score (duration, path-length ratio, pauses, velocity reversals;
higher = worse); the worst `--flag-fraction` of demos are listed. Coverage: kNN density of the
initial object (x, y) over the spec in `--spec`; grid cells below the 10th percentile of the
dataset's own leave-one-out densities are marked uncovered. No policy, no simulator needed.
Writes <out-dir>/diagnose.json and <out-dir>/diagnose.png.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagnostics import coverage as cov
from diagnostics.io import load_robomimic
from diagnostics.quality import FEATURES, SCORE_FEATURES, feature_matrix, heuristic_score

INK = "#333333"


def main() -> None:
    ap = argparse.ArgumentParser(description="Quality + coverage diagnostic for a robomimic low-dim HDF5")
    ap.add_argument("hdf5", type=Path)
    ap.add_argument("--spec", type=Path, default=ROOT / "configs" / "can_spec.yaml")
    ap.add_argument("--ids-file", type=Path, default=None, help="only use the demo ids listed in this file (one per line)")
    ap.add_argument("--obj-offset", type=int, default=7, help="start of the world-frame object position in obs/object (Can: 7)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--percentile", type=float, default=10.0)
    ap.add_argument("--flag-fraction", type=float, default=0.1)
    ap.add_argument("--grid", type=int, default=12, help="cells per axis of the coverage map")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "diagnose")
    args = ap.parse_args()

    episodes = load_robomimic(args.hdf5, obj_offset=args.obj_offset)
    if args.ids_file:
        keep = set(args.ids_file.read_text().split())
        episodes = [e for e in episodes if e["episode_id"] in keep]
    if not episodes:
        sys.exit("no demos selected")
    ids = [e["episode_id"] for e in episodes]

    F = feature_matrix(episodes)
    score = heuristic_score(F)
    n_flag = max(1, int(round(args.flag_fraction * len(ids))))
    flagged = [ids[i] for i in np.argsort(-score)[:n_flag]]

    spec = cov.load_spec(args.spec)
    scale, periods = cov.spawn_metric(spec)
    pts = np.array([[e["obj_pos"][0, 0], e["obj_pos"][0, 1], 0.0] for e in episodes])
    loo_ids = np.arange(len(pts))
    loo = cov.knn_density(pts, pts, args.k, scale, periods, loo_ids, loo_ids)
    thr = cov.uncovered_threshold(loo, args.percentile)
    grid = cov.spec_grid(spec, args.grid, args.grid, 0.0)
    gd = cov.knn_density(pts, grid, args.k, scale, periods)
    unc = gd < thr
    r = cov.spec_ranges(spec)
    outside = ~((pts[:, 0] >= r[0, 0]) & (pts[:, 0] <= r[0, 1]) & (pts[:, 1] >= r[1, 0]) & (pts[:, 1] <= r[1, 1]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "experiment": "diagnose",
        "date": _dt.date.today().isoformat(),
        "config": {"hdf5": args.hdf5.name, "spec": args.spec.name, "ids_file": args.ids_file.name if args.ids_file else None,
                   "obj_offset": args.obj_offset, "k": args.k, "percentile": args.percentile, "grid": args.grid,
                   "score_features": list(SCORE_FEATURES), "score": "mean z-score of log1p features, higher = worse"},
        "metrics": {"n_demos": len(ids), "n_flagged": n_flag, "flagged_worst_quality": flagged,
                    "coverage_threshold": thr, "fraction_cells_uncovered": float(unc.mean()), "n_demos_outside_spec": int(outside.sum())},
        "per_item": [{"episode_id": d, "score": float(score[i]), "x0": float(pts[i, 0]), "y0": float(pts[i, 1]), "density_loo": float(loo[i]),
                      **{k: float(F[i, j]) for j, k in enumerate(FEATURES)}} for i, d in enumerate(ids)],
        "grid": [{"x": float(g[0]), "y": float(g[1]), "density": float(d), "uncovered": bool(u)} for g, d, u in zip(grid, gd, unc)],
        "notes": "",
    }
    (args.out_dir / "diagnose.json").write_text(json.dumps(result, indent=1))

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    cut = np.sort(score)[-n_flag]
    a0.hist(score, bins=30, color="#9ec5f0", edgecolor="white")
    a0.hist(score[score >= cut], bins=np.histogram_bin_edges(score, 30), color="#d9534f", edgecolor="white", label=f"flagged ({n_flag})")
    a0.set_xlabel("quality score (higher = slower, longer path, more pauses/reversals)", fontsize=8)
    a0.set_ylabel("demos", fontsize=8)
    a0.set_title(f"quality: {len(ids)} demos", fontsize=9)
    a0.legend(fontsize=8, frameon=False)
    a0.tick_params(labelsize=7)
    for sname in ("top", "right"):
        a0.spines[sname].set_visible(False)
    nx = args.grid
    M = gd.reshape(nx, nx)
    dx = (r[0, 1] - r[0, 0]) / nx
    dy = (r[1, 1] - r[1, 0]) / nx
    im = a1.imshow(M, origin="lower", extent=[r[1, 0], r[1, 1], r[0, 0], r[0, 1]], cmap="Greys", aspect="equal")
    for g, u in zip(grid, unc):
        if u:
            a1.add_patch(plt.Rectangle((g[1] - dy / 2, g[0] - dx / 2), dy, dx, fill=False, edgecolor="#d9534f", linewidth=1))
    a1.scatter(pts[:, 1], pts[:, 0], s=7, color="white", edgecolors=INK, linewidths=0.4, zorder=3)
    a1.set_xlabel("object y [m]", fontsize=8)
    a1.set_ylabel("object x [m]", fontsize=8)
    a1.set_title(f"coverage of the spec: {unc.mean():.0%} of cells uncovered (red)", fontsize=9)
    a1.tick_params(labelsize=7)
    plt.colorbar(im, ax=a1, fraction=0.046, pad=0.04, label="kNN density").ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(args.out_dir / "diagnose.png", dpi=150)

    print(f"{len(ids)} demos  ({int(outside.sum())} initial poses outside the spec)")
    print(f"quality: worst {n_flag} by score: {', '.join(flagged[:10])}{' ...' if n_flag > 10 else ''}")
    print(f"coverage: threshold {thr:.2f} (p{args.percentile:g} of LOO density), {unc.sum()}/{unc.size} cells uncovered ({unc.mean():.0%})")
    print(f"wrote {args.out_dir / 'diagnose.json'} and {args.out_dir / 'diagnose.png'}")


if __name__ == "__main__":
    main()
