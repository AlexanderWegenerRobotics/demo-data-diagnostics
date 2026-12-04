import json
from pathlib import Path

import numpy as np
import yaml

from envs import parse_episodes as pe
from envs import teleop_eval as te

T0 = 1_800_000_000_000_000_000
RATE = 100
COLORS = {"object_1": "red", "object_2": "red", "object_3": "blue", "object_4": "blue"}
BINS = {"bin_1": (0.86, 0.10), "bin_2": (0.86, -0.10)}
MAPPING = {"blue": "bin_1", "red": "bin_2"}
META_HDR = "session_id;episode_id;event;time_s;seed;mode;color_bin_mapping;ann_label;ann_atype;ann_confidence;ann_score;ann_frame_id"


def parcel_path(start, goal, t_move, n):
    xyz = np.tile(np.array(start, float), (n, 1))
    if goal is not None:
        i = int(t_move * RATE)
        xyz[i:] = goal
    return xyz


def write_sim_folder(folder: Path, seed: int, label: str, paths: dict, n: int, grid_cols=None, fault_at=None):
    folder.mkdir(parents=True)
    t = T0 + (np.arange(n) * 1e9 / RATE).astype(np.int64)
    hdr = ["time", "wall_clock_ns", "seed"]
    for k, name in enumerate(paths):
        hdr += [f"obj{k}_{c}" for c in ("name", "color", "x", "y", "z", "spawn_yaw", "scale")]
    for b, name in enumerate(BINS):
        hdr += [f"bin{b}_{c}" for c in ("name", "x", "y")]
    hdr += ["n_objects", "n_bins"]
    lines = [";".join(hdr)]
    for i in range(n):
        row = [f"{i / RATE:.3f}", str(t[i]), str(seed)]
        for name, xyz in paths.items():
            row += [name, COLORS[name], *(f"{v:.4f}" for v in xyz[i]), "0.0", "1.0"]
        for name, (bx, by) in BINS.items():
            row += [name, str(bx), str(by)]
        row += [str(len(paths)), str(len(BINS))]
        lines.append(";".join(row))
    (folder / "scene.csv").write_text("\n".join(lines) + "\n")
    hdr_meta = META_HDR + (";grid_index;repeat_index" if grid_cols else "")
    extra = f";{grid_cols[0]};{grid_cols[1]}" if grid_cols else ""
    extra_end = ";;" if grid_cols else ""
    meta = [hdr_meta,
            f"1;0;episode_start;0.0;;;;;;;;{extra_end}",
            f"1;1;episode_config;0.0;{seed};1;{json.dumps(MAPPING)};;;;;{extra}",
            f"1;2;episode_end;20.0;;;{label};;;;;{extra_end}"]
    (folder / "arm_left_meta.csv").write_text("\n".join(meta) + "\n")
    for arm in ("arm_left", "arm_right"):
        st = np.full(n, 4)
        if fault_at is not None and arm == "arm_right":
            st[int(fault_at * RATE):] = 6
        rows = ["wall_clock_ns;state"] + [f"{t[i]};{st[i]}" for i in range(n)]
        (folder / f"{arm}.csv").write_text("\n".join(rows) + "\n")


def make_attempt(tmp: Path, grid_meta: bool):
    sim = tmp / "logs"
    n = 20 * RATE
    good = {"object_1": parcel_path([0.55, -0.2, 0.725], [0.86, -0.10, 0.76], 5, n),
            "object_2": parcel_path([0.55, 0.0, 0.725], [0.86, 0.10, 0.76], 10, n),
            "object_3": parcel_path([0.65, 0.1, 0.725], [0.87, 0.11, 0.76], 8, n),
            "object_4": parcel_path([0.60, 0.25, 0.725], None, 0, n)}
    write_sim_folder(sim / "000", 11, "eval:b2_x:pre", good, n)
    write_sim_folder(sim / "001", 22, "eval:b2_x:01", good, n, grid_cols=(1, 0) if grid_meta else None)
    write_sim_folder(sim / "002", 33, "eval:b2_x:02", good, n, grid_cols=(2, 0) if grid_meta else None, fault_at=3)
    att = tmp / "attempt_01"
    (att / "orch" / "b2_x").mkdir(parents=True)
    items = {"1": {"cell": 4, "repeat": 0, "probe": "object_1", "probe_color": "red",
                   "pose": {"x": 0.55, "y": -0.2, "yaw": 0.0}, "in_spawn_support": True},
             "2": {"cell": 4, "repeat": 1, "probe": "object_3", "probe_color": "blue",
                   "pose": {"x": 0.55, "y": -0.2, "yaw": 0.0}, "in_spawn_support": True}}
    (att / "plan.json").write_text(json.dumps({"started_ns": 0, "items": items}))
    (att / "served.csv").write_text("wall_time;seed;grid_index;repeat_index;objects\n1;11;0;0;[]\n2;22;1;0;\"[[\"\"object_1\"\", 0.5]]\"\n3;33;2;0;[]\n")
    trials = [{"trial": 1, "label": "eval:b2_x:01", "end_reason": "all_in_bins", "start_ns": T0, "end_ns": T0 + int(19e9),
               "duration_s": 19.0, "reset_ok": True},
              {"trial": 2, "label": "eval:b2_x:02", "end_reason": "fault", "start_ns": T0, "end_ns": T0 + int(19e9),
               "duration_s": 3.0, "reset_ok": True}]
    (att / "orch" / "b2_x" / "manifest.json").write_text(json.dumps({"run_id": "b2_x", "trials": trials}))
    return att, sim


def test_parse_attempt_served_log_fallback(tmp_path):
    att, sim = make_attempt(tmp_path, grid_meta=False)
    recs, warns = pe.parse_attempt(att, sim)
    assert not warns
    assert [r["grid_index_source"] for r in recs] == ["served_log", "served_log"]
    r1, r2 = recs
    assert r1["success"] and r1["probe_sorted"] and not r1["fault"]
    finals = {p["name"]: p["final"] for p in r1["parcels"]}
    assert finals == {"object_1": "correct", "object_2": "wrong_bin", "object_3": "correct", "object_4": "on_table"}
    assert r1["n_sorted"] == 2 and r1["sort_order"] == ["object_1", "object_3", "object_2"]
    assert abs(next(p for p in r1["parcels"] if p["name"] == "object_1")["t_in_bin_s"] - 5.5) < 0.2
    assert r1["spawn"]["dxy_mm"] == 0.0
    assert r2["probe"] == "object_3" and r2["probe_sorted"] and r2["fault"] and not r2["success"]
    assert r2["fault_count"] == 1


def test_parse_attempt_grid_meta(tmp_path):
    att, sim = make_attempt(tmp_path, grid_meta=True)
    recs, _ = pe.parse_attempt(att, sim)
    assert [r["grid_index_source"] for r in recs] == ["meta", "meta"]


def test_results_schema_and_merge(tmp_path):
    att, sim = make_attempt(tmp_path, grid_meta=True)
    recs, _ = pe.parse_attempt(att, sim)
    out = tmp_path / "r.json"
    doc = pe.write_results(out, recs, {"grid": "g"}, name="b2_test")
    assert set(doc) == {"experiment", "date", "git", "config", "metrics", "per_item", "notes"}
    m = doc["metrics"]
    assert m["n_episodes"] == 2 and m["success"]["k"] == 1 and m["faults"] == 1
    assert m["end_reasons"] == {"all_in_bins": 1, "fault": 1}
    assert m["per_cell"][0]["by_probe_color"]["red"]["k"] == 1
    again = pe.merge(recs, [dict(recs[0], success=False)])
    assert len(again) == 2 and next(r for r in again if r["repeat_index"] == 0)["success"]


def test_plan_alternates_probe_colour_and_resumes(tmp_path):
    grid = {"task": "config/tasks/sorting.yaml", "entries": [
        {"objects": [{"object": "object_1", "position": [0.5, -0.2, 0.725], "yaw": 0.0, "scale": 1.0},
                     {"object": "object_2", "position": [0.6, 0.0, 0.725], "yaw": 1.0, "scale": 1.0},
                     {"object": "object_3", "position": [0.7, 0.2, 0.725], "yaw": 2.0, "scale": 1.0},
                     {"object": "object_4", "position": [0.5, 0.2, 0.725], "yaw": 3.0, "scale": 1.0}],
         "probe": "object_1", "cell": [0, 0], "in_spawn_support": True}]}
    items = te.plan_items(grid, [0], 4, COLORS)
    assert [it["probe_color"] for it in items] == ["red", "blue", "red", "blue"]
    pos = lambda it: sorted(tuple(o["position"]) for o in it["objects"])
    assert all(pos(it) == pos(items[0]) for it in items)
    probe_pos = lambda it: next(o["position"] for o in it["objects"] if o["object"] == it["probe"])
    assert all(probe_pos(it) == [0.5, -0.2, 0.725] for it in items)
    done = {(0, 0), (0, 2)}
    assert [(it["cell"], it["repeat"]) for it in te.remaining(items, done)] == [(0, 1), (0, 3)]
    att = tmp_path / "a"
    plan = te.write_attempt_inputs(att, items[1:3], grid)
    run_grid = yaml.safe_load((att / "grid.yaml").read_text())
    assert len(run_grid["entries"]) == 3
    assert run_grid["entries"][0] == run_grid["entries"][1]
    assert plan["items"]["1"]["repeat"] == 1 and plan["items"]["2"]["repeat"] == 2
