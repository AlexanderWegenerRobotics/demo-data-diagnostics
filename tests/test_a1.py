import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from diagnostics.io import load_robomimic
from diagnostics.quality import FEATURES, episode_features, gripper_states
from make_synthetic_robomimic import write


@pytest.fixture(scope="module")
def h5(tmp_path_factory):
    return write(tmp_path_factory.mktemp("rm") / "can_mh_synth.hdf5")


def test_loader_round_trip(h5):
    eps = load_robomimic(h5)
    assert len(eps) == 300
    for ep in eps:
        T = len(ep["ee_pos"])
        assert ep["obs"].shape[0] == ep["act"].shape[0] == T
        assert ep["ee_quat"].shape == (T, 4) and ep["gripper"].shape == (T, 1) and ep["obj_pos"].shape == (T, 3)
        assert not any(np.isnan(ep[k]).any() for k in ("obs", "act", "ee_pos", "ee_quat", "gripper", "obj_pos"))
        assert ep["meta"]["tier"] in {"better", "okay", "worse"}
        assert ep["meta"]["operator"].startswith(ep["meta"]["tier"] + "_operator_")
    assert eps[0]["dt"] == pytest.approx(0.05)
    assert len({ep["meta"]["operator"] for ep in eps}) == 6


def test_gripper_toggles():
    g = np.array([0.08] * 10 + [0.02] * 10 + [0.08] * 10 + [0.02] * 10)
    assert np.count_nonzero(np.diff(gripper_states(g, 0.3))) == 3
    assert np.count_nonzero(np.diff(gripper_states(np.full(20, 0.05), 0.3))) == 0


def test_features_straight_line():
    T, dt = 100, 0.05
    p = np.linspace([0, 0, 0], [1, 0, 0], T)
    ep = {"ee_pos": p, "gripper": np.ones((T, 1)), "dt": dt}
    f = episode_features(ep)
    assert set(f) == set(FEATURES)
    assert f["path_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert f["pauses"] == 0 and f["reversals"] == 0 and f["gripper_toggles"] == 0
    assert f["duration"] == pytest.approx(T * dt)


def test_pause_and_reversal_detected():
    dt = 0.05
    p = np.vstack([np.linspace([0, 0, 0], [0.5, 0, 0], 40), np.repeat([[0.5, 0, 0]], 30, 0),
                   np.linspace([0.5, 0, 0], [0.3, 0, 0], 20), np.linspace([0.3, 0, 0], [1, 0, 0], 50)])
    f = episode_features({"ee_pos": p, "gripper": np.ones((len(p), 1)), "dt": dt})
    assert f["pauses"] >= 1
    assert f["reversals"] >= 2


def test_experiment_cli(h5, tmp_path):
    out = tmp_path / "a1.json"
    subprocess.run([sys.executable, str(ROOT / "experiments" / "a1_quality_vs_tiers.py"), str(h5), "--out", str(out)], check=True)
    res = json.loads(out.read_text())
    s = res["metrics"]["spearman_score_vs_tier"]
    assert {"rho", "p", "n"} <= set(s) and s["n"] == 300
    assert s["rho"] > 0.3
    assert res["metrics"]["episodes_with_nan"] == []
    subprocess.run([sys.executable, str(ROOT / "experiments" / "plot_a1.py"), "--json", str(out)], check=True)
    assert out.with_suffix(".png").exists()
