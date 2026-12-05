"""C3R grid evaluation: roll out a trained policy with the can placed at every cell of a grid over the spawn spec.

`grid`   writes configs/grids/can_6x6.yaml (C1/B1 `entries:` format) from configs/can_spec.yaml.
`run`    evaluates one run (array task id = line of runs.json) on all cells, n rollouts per cell,
         seeds shared across runs (seed = 1000 * cell + repeat) -> <root>/grid_eval/<run>.json.
`render` saves the first frame of a few cells as PNG (offscreen rendering, GPU node) to check placement.
The can is placed after a seeded reset: x, y overwritten, z and yaw kept from the reset.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagnostics.coverage import grid_entries, load_spec, spec_grid


def make_grid(spec_path: Path, out: Path, nx: int, ny: int) -> None:
    spec = load_spec(spec_path)
    pts = spec_grid(spec, nx, ny, 0.0)
    entries = grid_entries(spec, pts, object_name="Can")
    for i, e in enumerate(entries):
        e["grid_index"] = i
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump({"spec": str(spec_path.name), "nx": nx, "ny": ny, "order": "x-major (grid_index = ix * ny + iy)",
                                   "yaw": "kept from the seeded reset (can is rotationally symmetric)", "entries": entries}, sort_keys=False))
    print(f"wrote {len(entries)} cells to {out}")


def make_subgrid(src: Path, out: Path, max_y: float) -> None:
    """Keep the cells of an existing grid with y <= max_y; grid_index (and so the rollout seeds) unchanged."""
    g = yaml.safe_load(src.read_text())
    g["entries"] = [e for e in g["entries"] if e["position"][1] <= max_y + 1e-9]
    g["subset_of"] = src.name
    g["subset"] = f"y <= {max_y}"
    out.write_text(yaml.safe_dump(g, sort_keys=False))
    print(f"wrote {len(g['entries'])} of the cells of {src.name} to {out}")


def read_grid(path: Path) -> list[dict]:
    return yaml.safe_load(path.read_text())["entries"]


def run_one(root: Path, task_id: int, grid: Path, n: int, which: str) -> None:
    from envs.robosuite_eval import load, rollout, wilson

    r = json.loads((root / "runs.json").read_text())[task_id - 1]
    run_dir = root / "trained_models" / r["run"]
    stamp = sorted(d for d in run_dir.iterdir() if d.is_dir())[-1]
    ckpt = stamp / "last.pth" if which == "last" else Path(which)
    m = load(ckpt)
    cells = read_grid(grid)
    out = {"run": r["run"], "condition": r["condition"], "seed": r["seed"], "mask": r["mask"], "checkpoint": str(ckpt),
           "n_per_cell": n, "grid": str(grid.name), "cells": []}
    t0 = time.time()
    for c in cells:
        x, y = c["position"][0], c["position"][1]
        eps = [rollout(m, 1000 * c["grid_index"] + j, place=(c["object"], x, y)) for j in range(n)]
        k = sum(e["success"] for e in eps)
        err = max(float(np.hypot(e["object_start"][0] - x, e["object_start"][1] - y)) for e in eps)
        out["cells"].append({"grid_index": c["grid_index"], "x": x, "y": y, "n": n, "n_success": k, "success": k / n,
                             "wilson95": wilson(k, n), "max_place_error_m": err, "per_repeat": [int(e["success"]) for e in eps],
                             "mean_steps": float(np.mean([e["steps"] for e in eps]))})
        print(f"{r['run']} cell {c['grid_index']:2d} ({x:+.3f}, {y:+.3f}): {k}/{n}  place err {err * 1000:.1f} mm  [{time.time() - t0:.0f}s]", flush=True)
    out["seconds"] = time.time() - t0
    dest = root / "grid_eval" / f"{r['run']}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out))
    print(f"wrote {dest}")


def render(ckpt: Path, grid: Path, cells: list[int], out_dir: Path) -> None:
    import imageio.v2 as imageio
    import robomimic.utils.file_utils as FileUtils

    from envs.robosuite_eval import _seed, place_object

    _, ckpt_dict = FileUtils.policy_from_checkpoint(ckpt_path=str(ckpt), verbose=False)
    env, _ = FileUtils.env_from_checkpoint(ckpt_dict=ckpt_dict, render=False, render_offscreen=True, verbose=False)
    entries = {c["grid_index"]: c for c in read_grid(grid)}
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in cells:
        c = entries[i]
        _seed(1000 * i)
        env.reset()
        place_object(env, c["object"], c["position"][0], c["position"][1])
        frame = env.render(mode="rgb_array", height=512, width=512, camera_name="agentview")
        p = out_dir / f"c3r_cell{i:02d}.png"
        imageio.imwrite(p, frame)
        print(f"cell {i} ({c['position'][0]:+.3f}, {c['position'][1]:+.3f}) -> {p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="C3R grid evaluation")
    sub = ap.add_subparsers(dest="mode", required=True)
    g = sub.add_parser("grid")
    g.add_argument("--spec", type=Path, default=ROOT / "configs" / "can_spec.yaml")
    g.add_argument("--out", type=Path, default=ROOT / "configs" / "grids" / "can_6x6.yaml")
    g.add_argument("--nx", type=int, default=6)
    g.add_argument("--ny", type=int, default=6)
    r = sub.add_parser("run")
    r.add_argument("--root", type=Path, required=True)
    r.add_argument("--task-id", type=int, required=True)
    r.add_argument("--grid", type=Path, default=ROOT / "configs" / "grids" / "can_6x6.yaml")
    r.add_argument("--n", type=int, default=20)
    r.add_argument("--checkpoint", default="last", help="'last' or a checkpoint path")
    s_ = sub.add_parser("subgrid")
    s_.add_argument("--src", type=Path, default=ROOT / "configs" / "grids" / "can_6x6.yaml")
    s_.add_argument("--out", type=Path, default=ROOT / "configs" / "grids" / "can_6x6_gap_plus1.yaml")
    s_.add_argument("--max-y", type=float, required=True)
    v = sub.add_parser("render")
    v.add_argument("--checkpoint", type=Path, required=True)
    v.add_argument("--grid", type=Path, default=ROOT / "configs" / "grids" / "can_6x6.yaml")
    v.add_argument("--cells", type=int, nargs="+", default=[0, 17, 35])
    v.add_argument("--out-dir", type=Path, default=ROOT / "results" / "raw" / "c3r_render")
    a = ap.parse_args()
    if a.mode == "grid":
        make_grid(a.spec, a.out, a.nx, a.ny)
    elif a.mode == "subgrid":
        make_subgrid(a.src, a.out, a.max_y)
    elif a.mode == "run":
        run_one(a.root, a.task_id, a.grid, a.n, a.checkpoint)
    else:
        render(a.checkpoint, a.grid, a.cells, a.out_dir)


if __name__ == "__main__":
    main()
