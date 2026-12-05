import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def setup(tmp_path, base_covered):
    spec = {"spawn": {"x_range": [-0.02, 0.22], "y_range": [-0.42, -0.08], "yaw_range": [0.0, 0.0], "z": 0.82, "exclusions": []}}
    spec_p = tmp_path / "can_spec.yaml"
    spec_p.write_text(yaml.safe_dump(spec))
    rng = np.random.default_rng(0)
    xy = np.column_stack([rng.uniform(-0.02, 0.22, 200), rng.uniform(-0.42, -0.08, 200)])
    median = float(np.median(xy[:, 1]))
    items = [{"episode_id": f"demo_{i}", "x": float(x), "y": float(y), "yaw": 0.0, "set": "gap_train" if y > median else "pool"} for i, (x, y) in enumerate(xy)]
    spawns_p = tmp_path / "spawns.json"
    spawns_p.write_text(json.dumps({"config": {"axis": "y", "train_side": "high"}, "metrics": {"median": median}, "per_item": items}))
    h5 = tmp_path / "can.hdf5"
    with h5py.File(h5, "w") as f:
        f.create_group("mask")
    sub = tmp_path / "subsets"
    out = tmp_path / "sel.json"
    cmd = [sys.executable, str(ROOT / "experiments" / "d1r_select.py"), str(h5), "--spec", str(spec_p), "--spawns", str(spawns_p),
           "--subsets-dir", str(sub), "--out", str(out)]
    if base_covered:
        cmd += ["--base-covered", "60", "--budget", "30", "--stratified"]
    subprocess.run(cmd, check=True)
    return spec_p, spawns_p, h5, out, median


@pytest.mark.parametrize("base_covered", [False, True])
def test_selection(tmp_path, base_covered):
    _, _, h5, out, _ = setup(tmp_path, base_covered)
    sel = json.loads(out.read_text())
    s = sel["metrics"]["per_selection"]
    budget = 30 if base_covered else 50
    assert s["targeted"]["n_picks"] == budget and s["random_s0"]["n_picks"] == budget
    assert s["targeted"]["mean_base_density_of_picks"] < s["random_s0"]["mean_base_density_of_picks"]
    assert s["targeted"]["pool_density_after_p10"] >= s["random_s0"]["pool_density_after_p10"]
    if base_covered:
        assert s["random_s0"]["fraction_in_gap"] == 0.5 and s["random_s1"]["fraction_in_gap"] == 0.5
        assert s["targeted"]["fraction_in_gap"] > 0.5
    with h5py.File(h5, "r") as f:
        keys = set(f["mask"].keys())
        assert {"d1r_targeted", "d1r_random_s0", "d1r_random_s1"} <= keys
        assert ("d1r_base" in keys) == base_covered
        assert len(f["mask/d1r_targeted"]) == (60 if base_covered else 100) + budget


def test_analyze_plot(tmp_path, monkeypatch):
    spec_p, spawns_p, h5, sel_p, median = setup(tmp_path, False)
    sel = json.loads(sel_p.read_text())
    grid = [(x, y) for x in np.linspace(0.0, 0.2, 6) for y in np.linspace(-0.4, -0.1, 6)]
    rng = np.random.default_rng(1)
    c3r = tmp_path / "c3r" / "grid_eval"
    d1r = tmp_path / "d1r" / "grid_eval"
    c3r.mkdir(parents=True)
    d1r.mkdir(parents=True)

    def ev(folder, run, cond, mask, p_gap):
        cells = []
        for i, (x, y) in enumerate(grid):
            p = 0.9 if y > median else p_gap
            k = int(rng.binomial(20, p))
            cells.append({"grid_index": i, "x": float(x), "y": float(y), "n": 20, "n_success": k, "success": k / 20})
        (folder / f"{run}.json").write_text(json.dumps({"run": run, "condition": cond, "mask": mask, "checkpoint": "last.pth", "n_per_cell": 20, "cells": cells}))

    for s in (0, 1):
        ev(c3r, f"c3r_can_gap_train_seed{s}", "gap_train", "c3r_gap_train", 0.1)
        ev(d1r, f"d1r_can_targeted_seed{s}", "targeted", "d1r_targeted", 0.8)
        ev(d1r, f"d1r_can_random_random_s{s}_seed{s}", "random", f"d1r_random_s{s}", 0.6)
    out = tmp_path / "d1r.json"
    subprocess.run([sys.executable, str(ROOT / "experiments" / "d1r_analyze.py"), "--root", str(tmp_path / "d1r"), "--c3r-root", str(tmp_path / "c3r"),
                    "--spec", str(spec_p), "--spawns", str(spawns_p), "--selection", str(sel_p), "--out", str(out)], check=True)
    res = json.loads(out.read_text())
    pc = res["metrics"]["per_condition"]
    assert set(pc) == {"base", "targeted", "random"}
    assert res["metrics"]["comparisons"]["targeted_minus_random"]["in_gap"] > 0
    subprocess.run([sys.executable, str(ROOT / "experiments" / "plot_d1r.py"), "--json", str(out), "--selection", str(sel_p), "--spawns", str(spawns_p),
                    "--out", str(tmp_path / "d1r.png")], check=True)
    assert (tmp_path / "d1r.png").exists()
