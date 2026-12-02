import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from experiments.a2_collect import parse_log
from make_synthetic_robomimic import write

RUNS = [(c, s) for c in ("all", "score_top200", "score_bottom200", "random200", "tier_oracle200") for s in (0, 1, 2)]
RUNS += [(c, s) for c in ("scale_10", "scale_25", "scale_50") for s in (0, 1)]
PER_SEED = {"random200", "scale_10", "scale_25", "scale_50"}


@pytest.fixture(scope="module")
def masked(tmp_path_factory):
    d = tmp_path_factory.mktemp("a2")
    h5 = write(d / "square_mh_synth.hdf5")
    sidecar = d / "masks.json"
    subprocess.run([sys.executable, str(ROOT / "experiments" / "a2_make_filter_masks.py"), str(h5), "--sidecar", str(sidecar)], check=True)
    return d, h5, sidecar


def test_masks(masked):
    _, h5, sidecar = masked
    meta = json.loads(sidecar.read_text())
    with h5py.File(h5, "r") as f:
        m = {k: {x.decode() for x in f["mask"][k][()]} for k in f["mask"] if k.startswith("a2_")}
        all_demos = set(f["data"].keys())
    assert m["a2_all"] == all_demos and len(all_demos) == 300
    top, bottom = m["a2_score_top200"], m["a2_score_bottom200"]
    assert len(top) == len(bottom) == 200 and len(top & bottom) == 100
    score = {p["episode_id"]: p["score"] for p in meta["per_item"]}
    assert max(score[d] for d in top) <= min(score[d] for d in all_demos - top)
    oracle = m["a2_tier_oracle200"]
    tiers = {p["episode_id"]: p["tier"] for p in meta["per_item"]}
    assert len(oracle) == 200 and all(tiers[d] != "worse" for d in oracle)
    assert len({frozenset(m[f"a2_random200_s{s}"]) for s in range(3)}) == 3
    for s in (0, 1):
        a, b, c = (m[f"a2_scale_{p}_s{s}"] for p in (10, 25, 50))
        assert (len(a), len(b), len(c)) == (30, 75, 150) and a < b < c


def test_masks_rerun_requires_overwrite(masked):
    _, h5, sidecar = masked
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "a2_make_filter_masks.py"), str(h5), "--sidecar", str(sidecar)], capture_output=True, text=True)
    assert r.returncode != 0 and "overwrite" in r.stderr


def fake_log(path: Path, curve: list[tuple[int, float]]) -> None:
    lines = ["STDOUT will be forked to x", "Train Epoch 1", "{", '    "Loss": 1.0', "}"]
    for e, s in curve:
        stats = {"Horizon": 300.0, "Return": s, "Success_Rate": s, "Time_Episode": 1.0, "time": 0.5}
        lines += ["", f"Epoch {e} Rollouts took 0.5s (avg) with results:", "Env: NutAssemblySquare", json.dumps(stats, sort_keys=True, indent=4)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def test_parse_log_resume_last_wins(tmp_path):
    p = tmp_path / "log.txt"
    fake_log(p, [(50, 0.2), (100, 0.4), (100, 0.6)])
    out = parse_log(p)
    assert sorted(out) == [50, 100] and out[100]["Success_Rate"] == 0.6


def test_collect_and_plot(masked, tmp_path):
    _, _, sidecar = masked
    root = tmp_path / "run_root"
    cfg_dir = root / "configs"
    cfg_dir.mkdir(parents=True)
    cfg = {"train": {"num_epochs": 200}, "experiment": {"epoch_every_n_steps": 100, "validate": False, "rollout": {"n": 50, "rate": 50, "horizon": 500}}}
    level = {"all": 0.8, "score_top200": 0.85, "score_bottom200": 0.5, "random200": 0.7, "tier_oracle200": 0.82, "scale_10": 0.2, "scale_25": 0.45, "scale_50": 0.65}
    index = []
    rng = np.random.default_rng(0)
    for i, (c, s) in enumerate(RUNS, start=1):
        name = f"a2_square_{c}_seed{s}"
        (cfg_dir / f"{name}.json").write_text(json.dumps(cfg))
        mask = f"a2_{c}_s{s}" if c in PER_SEED else f"a2_{c}"
        index.append({"task_id": i, "run": name, "condition": c, "mask": mask, "seed": s, "config": str(cfg_dir / f"{name}.json")})
        last = 200 if name != "a2_square_scale_50_seed1" else 150
        curve = [(e, float(np.clip(level[c] * e / 200 + rng.normal(0, 0.03), 0, 1))) for e in range(50, last + 1, 50)]
        fake_log(root / "trained_models" / name / "20261202000000" / "logs" / "log.txt", curve)
    (root / "runs.json").write_text(json.dumps(index))
    out = tmp_path / "a2.json"
    subprocess.run([sys.executable, str(ROOT / "experiments" / "a2_collect.py"), "--root", str(root), "--masks", str(sidecar), "--out", str(out)], check=True)
    res = json.loads(out.read_text())
    assert res["metrics"]["n_runs_complete"] == 20 and res["metrics"]["incomplete_runs"] == ["a2_square_scale_50_seed1"]
    pc = res["metrics"]["per_condition"]
    assert pc["score_top200"]["best_success"]["n_seeds"] == 3 and pc["scale_50"]["best_success"]["n_seeds"] == 1
    assert pc["scale_10"]["n_demos"] == [30] and pc["all"]["n_demos"] == [300]
    assert res["metrics"]["comparisons"]["score_top200_minus_random200"]["best_success"] > 0
    subprocess.run([sys.executable, str(ROOT / "experiments" / "plot_a2.py"), "--json", str(out), "--out-dir", str(tmp_path)], check=True)
    assert (tmp_path / "a2_filtering_square.png").exists() and (tmp_path / "a2_scaling_square.png").exists()
