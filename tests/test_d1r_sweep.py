import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_sweep(tmp_path):
    median = -0.26
    ys = [-0.392, -0.335, -0.278, -0.222]
    entries, gi = [], 0
    for x in np.linspace(0.0, 0.2, 6):
        for j, y in enumerate([-0.392, -0.335, -0.278, -0.222, -0.165, -0.108]):
            if y in ys:
                entries.append({"object": "Can", "position": [float(x), y, 0.82], "yaw": 0.0, "grid_index": gi})
            gi += 1
    grid = tmp_path / "g.yaml"
    grid.write_text(yaml.safe_dump({"entries": entries}))
    full_idx = range(36)
    spawns = tmp_path / "sp.json"
    spawns.write_text(json.dumps({"config": {"axis": "y", "train_side": "high"}, "metrics": {"median": median}, "per_item": []}))
    rng = np.random.default_rng(0)

    def ev(root, run, cond, seed, p_gap, idx_all):
        cells = []
        for i in idx_all:
            y = [-0.392, -0.335, -0.278, -0.222, -0.165, -0.108][i % 6]
            p = 0.9 if y > median else p_gap
            cells.append({"grid_index": i, "n": 20, "n_success": int(rng.binomial(20, p))})
        (root / "grid_eval").mkdir(parents=True, exist_ok=True)
        (root / "grid_eval" / f"{run}.json").write_text(json.dumps({"run": run, "condition": cond, "seed": seed, "cells": cells}))

    d1r, sw = tmp_path / "d1r", tmp_path / "sw"
    sub_idx = [e["grid_index"] for e in entries]
    runs_sw = []
    for s in (0, 1):
        ev(d1r, f"d1r_can_base_seed{s}", "base", s, 0.4, full_idx)
        ev(d1r, f"d1r_can_targeted_seed{s}", "targeted", s, 0.9, full_idx)
        ev(d1r, f"d1r_can_random_random_s{s}_seed{s}", "random", s, 0.85, full_idx)
        for b, pt, pr in ((10, 0.7, 0.5), (20, 0.85, 0.7)):
            for cond, p in (("targeted", pt), ("random", pr)):
                run = f"d1r_can_{cond}_b{b}_seed{s}"
                ev(sw, run, cond, s, p, sub_idx)
                runs_sw.append({"run": run, "condition": cond, "budget": b, "seed": s})
    (sw / "runs.json").write_text(json.dumps(runs_sw))
    main = tmp_path / "main.json"
    main.write_text(json.dumps({"metrics": {}}))
    out = tmp_path / "sweep.json"
    subprocess.run([sys.executable, str(ROOT / "experiments" / "d1r_sweep_analyze.py"), "--sweep-root", str(sw), "--d1r-root", str(d1r),
                    "--grid", str(grid), "--spawns", str(spawns), "--selections", "--out", str(out), "--main-json", str(main)], check=True)
    res = json.loads(out.read_text())
    c = res["metrics"]["curve"]
    assert [p["budget"] for p in c["targeted"]] == [0, 10, 20, 30] == [p["budget"] for p in c["random"]]
    assert c["targeted"][0]["gap"]["mean"] == c["random"][0]["gap"]["mean"]
    assert res["metrics"]["targeted_minus_random"][1]["gap_targeted_minus_random"] > 0
    assert "budget_sweep" in json.loads(main.read_text())["metrics"]
    assert out.with_suffix(".png").exists()
