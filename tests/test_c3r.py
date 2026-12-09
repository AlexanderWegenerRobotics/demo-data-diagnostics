import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.c3r_analyze import calibrated_threshold


def test_calibrated_threshold():
    d = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
    s = np.array([0.0, 0.1, 0.2, 0.9, 1.0, 0.95])
    c = calibrated_threshold(d, s)
    assert c["balanced_accuracy"] == 1.0 and 3.0 < c["threshold"] <= 10.0


def test_grid_analyze_plot(tmp_path):
    spec = {"spawn": {"x_range": [-0.01, 0.21], "y_range": [-0.41, -0.09], "yaw_range": [0.0, 0.0], "z": 0.82, "exclusions": []}}
    spec_p = tmp_path / "can_spec.yaml"
    spec_p.write_text(yaml.safe_dump(spec))
    grid_p = tmp_path / "can_6x6.yaml"
    subprocess.run([sys.executable, str(ROOT / "experiments" / "c3r_eval_grid.py"), "grid", "--spec", str(spec_p), "--out", str(grid_p)], check=True)
    cells = yaml.safe_load(grid_p.read_text())["entries"]
    assert len(cells) == 36 and cells[7]["grid_index"] == 7

    rng = np.random.default_rng(0)
    xy = np.column_stack([rng.uniform(-0.01, 0.21, 200), rng.uniform(-0.41, -0.09, 200)])
    median = float(np.median(xy[:, 1]))
    items = [{"episode_id": f"demo_{i}", "x": float(x), "y": float(y), "yaw": 0.0, "set": "gap_train" if y > median else "pool"} for i, (x, y) in enumerate(xy)]
    spawns_p = tmp_path / "spawns.json"
    spawns_p.write_text(json.dumps({"config": {"axis": "y", "train_side": "high"}, "metrics": {"median": median}, "per_item": items}))

    root = tmp_path / "c3r"
    (root / "grid_eval").mkdir(parents=True)
    for cond in ("gap_train", "full200"):
        for seed in (0, 1):
            out_cells = []
            for c in cells:
                x, y = c["position"][:2]
                p = 0.9 if (cond == "full200" or y > median) else 0.1
                k = int(rng.binomial(20, p))
                out_cells.append({"grid_index": c["grid_index"], "x": x, "y": y, "n": 20, "n_success": k, "success": k / 20,
                                  "wilson95": [0, 1], "max_place_error_m": 0.0})
            run = f"c3r_can_{cond}_seed{seed}"
            (root / "grid_eval" / f"{run}.json").write_text(json.dumps({"run": run, "condition": cond, "seed": seed, "checkpoint": "last.pth",
                                                                         "n_per_cell": 20, "cells": out_cells}))
    out = tmp_path / "c3r_planted_gap.json"
    subprocess.run([sys.executable, str(ROOT / "experiments" / "c3r_analyze.py"), "--root", str(root), "--spec", str(spec_p),
                    "--spawns", str(spawns_p), "--out", str(out)], check=True)
    res = json.loads(out.read_text())
    g = res["metrics"]["per_condition"]["gap_train"]
    assert g["region"]["in_gap"]["success"] < 0.3 < 0.7 < g["region"]["out_of_gap"]["success"]
    assert g["spearman_density_vs_success"]["rho"] > 0.5
    for cond in ("gap_train", "full200"):
        subprocess.run([sys.executable, str(ROOT / "experiments" / "plot_c3r.py"), "--json", str(out), "--spawns", str(spawns_p),
                        "--condition", cond, "--out", str(tmp_path / f"{cond}.png")], check=True)
        assert (tmp_path / f"{cond}.png").exists()
