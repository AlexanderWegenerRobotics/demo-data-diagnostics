import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from make_synthetic_robomimic import write


def test_diagnose(tmp_path):
    h5 = write(tmp_path / "synth.hdf5")
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump({"spawn": {"x_range": [0.0, 0.2], "y_range": [-0.35, -0.15], "yaw_range": [0.0, 0.0]}}))
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "experiments" / "diagnose.py"), str(h5), "--spec", str(spec), "--out-dir", str(out)], check=True)
    res = json.loads((out / "diagnose.json").read_text())
    assert res["metrics"]["n_demos"] == 300 and res["metrics"]["n_flagged"] == 30
    assert (out / "diagnose.png").exists()
    ids = tmp_path / "ids.txt"
    keep = [p["episode_id"] for p in res["per_item"] if p["y0"] > -0.25]
    ids.write_text("\n".join(keep))
    out2 = tmp_path / "out2"
    subprocess.run([sys.executable, str(ROOT / "experiments" / "diagnose.py"), str(h5), "--spec", str(spec), "--ids-file", str(ids), "--out-dir", str(out2)], check=True)
    res2 = json.loads((out2 / "diagnose.json").read_text())
    assert res2["metrics"]["n_demos"] == len(keep)
    assert res2["metrics"]["fraction_cells_uncovered"] > res["metrics"]["fraction_cells_uncovered"]
