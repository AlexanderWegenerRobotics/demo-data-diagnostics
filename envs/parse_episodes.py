"""Score teleop eval episodes from the sim logs and write the B2 results JSON.

An attempt folder (written by envs/teleop_eval.py) holds plan.json (run grid index -> cell, repeat,
probe), served.csv (config server log) and orch/<run_id>/manifest.json (trial windows and labels).
Each trial's sim folder is found by its episode_end label; its grid_index comes from the
episode_config row of arm_left_meta.csv, or from served.csv by seed for an avatar built before B1.

  python -m envs.parse_episodes --attempts runs/b2_dryrun/attempt_* --sim-logs ../teleop-simulator/logs \\
      --grid ../teleop-simulator/config/grids/sorting_2x2_fill3.yaml --out results/b2_dryrun.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np

BIN_R = 0.08
Z_REST = 0.80
V_REST = 0.03
SETTLE_S = 1.0
ON_TABLE_Z, ON_TABLE_X = 0.75, 0.80
RATE = 10.0
FAULT = 6
SCORED_END_REASONS = ("timeout", "fault", "all_in_bins")


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def episode_meta(folder: Path) -> dict:
    """seed, grid_index, repeat_index, color_bin_mapping and the episode_end label of a sim folder."""
    out = {"seed": None, "grid_index": None, "repeat_index": None, "mapping": {}, "label": None}
    path = folder / "arm_left_meta.csv"
    if not path.exists():
        return out
    for r in read_rows(path):
        if r.get("event") == "episode_config":
            out["seed"] = r.get("seed") or None
            try:
                out["mapping"] = json.loads(r.get("color_bin_mapping") or "{}")
            except ValueError:
                out["mapping"] = {}
            for k in ("grid_index", "repeat_index"):
                v = (r.get(k) or "").strip()
                out[k] = int(v) if v not in ("", "-1") else None
        elif r.get("event") == "episode_end":
            out["label"] = r.get("color_bin_mapping") or None
    return out


def index_sim_folders(sim_logs: Path, since_ns: int = 0) -> tuple[dict, list]:
    """label -> folder for sim folders modified after since_ns, plus (folder, t0, t1) spans."""
    by_label, spans = {}, []
    if not sim_logs.is_dir():
        return by_label, spans
    for d in sorted(sim_logs.iterdir()):
        scene = d / "scene.csv"
        if not scene.is_file() or scene.stat().st_mtime_ns < since_ns:
            continue
        meta = episode_meta(d)
        if meta["label"]:
            by_label.setdefault(meta["label"], d)
        t = scene_clock(scene)
        if t is not None:
            spans.append((d, t[0], t[1]))
    return by_label, spans


def scene_clock(scene: Path):
    try:
        with open(scene, newline="") as f:
            r = csv.reader(f, delimiter=";")
            hdr = next(r)
            i = hdr.index("wall_clock_ns")
            first = last = None
            for row in r:
                if len(row) > i and row[i]:
                    last = int(row[i])
                    if first is None:
                        first = last
        return None if first is None else (first, last)
    except (OSError, ValueError, StopIteration):
        return None


def read_served(path: Path) -> dict:
    """seed -> grid_index from the config server's --served-log."""
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {r["seed"]: int(r["grid_index"]) for r in csv.DictReader(f, delimiter=";")}


def _grid_idx(t: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(t, grid), 0, len(t) - 1)


def _held(mask: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros_like(mask)
    run = 0
    for i, m in enumerate(mask):
        run = run + 1 if m else 0
        out[i] = run >= n
    return out


def load_scene(folder: Path) -> dict:
    rows = read_rows(folder / "scene.csv")
    rows = [r for r in rows if r.get("wall_clock_ns")]
    first = rows[0]
    n_obj = int(first.get("n_objects") or 0)
    n_bin = int(first.get("n_bins") or 0)
    t = np.array([int(r["wall_clock_ns"]) for r in rows], dtype=np.int64)
    objs = []
    for k in range(n_obj):
        objs.append({
            "name": first[f"obj{k}_name"], "color": first.get(f"obj{k}_color") or "",
            "spawn": {"x": float(first[f"obj{k}_x"]), "y": float(first[f"obj{k}_y"]), "z": float(first[f"obj{k}_z"]),
                      "yaw": float(first[f"obj{k}_spawn_yaw"]), "scale": float(first[f"obj{k}_scale"])},
            "xyz": np.array([[float(r[f"obj{k}_{c}"]) for c in "xyz"] for r in rows]),
        })
    bins = {}
    for b in range(n_bin):
        name = first.get(f"bin{b}_name")
        if name:
            bins[name] = (float(first[f"bin{b}_x"]), float(first[f"bin{b}_y"]))
    return {"t": t, "objects": objs, "bins": bins, "seed": first.get("seed")}


def arm_faults(folder: Path, t0: int, t1: int) -> int:
    n = 0
    for arm in ("arm_left", "arm_right"):
        p = folder / f"{arm}.csv"
        if not p.exists():
            continue
        with open(p, newline="") as f:
            r = csv.reader(f, delimiter=";")
            hdr = next(r)
            it, ist = hdr.index("wall_clock_ns"), hdr.index("state")
            prev = None
            for row in r:
                if len(row) <= max(it, ist) or not row[it] or not row[ist]:
                    continue
                t = int(row[it])
                if t < t0 or t > t1:
                    continue
                s = int(float(row[ist]))
                if s == FAULT and prev is not None and prev != FAULT:
                    n += 1
                prev = s
    return n


def score_episode(folder: Path, t0: int, t1: int, mapping: dict) -> dict:
    """Per-parcel outcome inside the trial window [t0, t1] (wall clock ns)."""
    sc = load_scene(folder)
    grid = np.arange(t0, t1, int(1e9 / RATE), dtype=np.int64)
    if len(grid) == 0:
        grid = np.array([t1], dtype=np.int64)
    idx = _grid_idx(sc["t"], grid)
    hold = max(1, int(SETTLE_S * RATE))
    parcels = []
    for o in sc["objects"]:
        if o["color"] not in mapping:
            continue
        xyz = o["xyz"][idx]
        v = np.r_[0.0, np.linalg.norm(np.diff(xyz, axis=0), axis=1) * RATE]
        k = max(1, int(0.5 * RATE))
        v = np.convolve(v, np.ones(k) / k)[: len(v)]
        rest = (xyz[:, 2] < Z_REST) & (v < V_REST)
        in_bin = {name: _held(rest & (np.hypot(xyz[:, 0] - bx, xyz[:, 1] - by) < BIN_R), hold)
                  for name, (bx, by) in sc["bins"].items()}
        target = mapping[o["color"]]
        any_bin = np.any(list(in_bin.values()), axis=0) if in_bin else np.zeros(len(grid), bool)
        if any_bin.any():
            i0 = int(np.argmax(any_bin))
            first_bin = next(n for n, m in in_bin.items() if m[i0])
            t_in = round((i0 - hold + 1) / RATE, 2)
        else:
            first_bin, t_in = None, None
        if in_bin.get(target, np.zeros(1, bool))[-1]:
            final = "correct"
        elif any(m[-1] for n, m in in_bin.items() if n != target):
            final = "wrong_bin"
        elif xyz[-1, 2] < ON_TABLE_Z and xyz[-1, 0] < ON_TABLE_X:
            final = "on_table"
        else:
            final = "other"
        parcels.append({"name": o["name"], "color": o["color"], "target_bin": target, "final": final,
                        "first_bin": first_bin, "t_in_bin_s": max(0.0, t_in) if t_in is not None else None,
                        "spawn": {k: round(v, 4) for k, v in o["spawn"].items()}})
    order = [p["name"] for p in sorted((p for p in parcels if p["t_in_bin_s"] is not None),
                                       key=lambda p: p["t_in_bin_s"])]
    return {"parcels": parcels, "sort_order": order, "faults": arm_faults(folder, t0, t1), "scene_seed": sc["seed"]}


def find_manifest(attempt: Path) -> Path | None:
    found = sorted((attempt / "orch").glob("*/manifest.json"))
    return found[-1] if found else None


def parse_attempt(attempt: Path, sim_logs: Path) -> tuple[list[dict], list[str]]:
    """Records for every scored trial of one attempt, plus warnings for trials that could not be matched."""
    plan = json.loads((attempt / "plan.json").read_text())
    items = {int(k): v for k, v in plan["items"].items()}
    man_path = find_manifest(attempt)
    if man_path is None:
        return [], [f"{attempt.name}: no orchestrator manifest"]
    man = json.loads(man_path.read_text())
    served = read_served(attempt / "served.csv")
    by_label, spans = index_sim_folders(sim_logs, int(plan.get("started_ns", 0)) - int(60e9))
    trials = man.get("trials", [])
    records, warnings = [], []
    for j, tr in enumerate(trials):
        if tr.get("end_reason") not in SCORED_END_REASONS:
            warnings.append(f"{attempt.name} trial {tr['trial']}: ended by {tr.get('end_reason')}, not scored")
            continue
        folder, how = by_label.get(tr["label"]), "label"
        if folder is None:
            mid = (tr["start_ns"] + tr["end_ns"]) // 2
            folder = next((d for d, a, b in spans if a <= mid <= b), None)
            how = "time"
        if folder is None:
            warnings.append(f"{attempt.name} trial {tr['trial']}: no sim folder for {tr['label']}")
            continue
        meta = episode_meta(folder)
        gi, src = meta["grid_index"], "meta"
        if gi is None and meta["seed"] in served:
            gi, src = served[meta["seed"]], "served_log"
        if gi is None or gi not in items:
            warnings.append(f"{attempt.name} trial {tr['trial']}: sim folder {folder.name} has no planned grid entry "
                            f"(grid_index {gi}, seed {meta['seed']}); not counted")
            continue
        item = items[gi]
        sc = score_episode(folder, int(tr["start_ns"]), int(tr["end_ns"]), meta["mapping"])
        probe = next((p for p in sc["parcels"] if p["name"] == item["probe"]), None)
        probe_ok = probe is not None and probe["final"] == "correct"
        fault = tr["end_reason"] == "fault" or sc["faults"] > 0
        nxt = trials[j + 1]["start_ns"] if j + 1 < len(trials) else None
        logged = probe["spawn"] if probe else None
        gx, gy = item["pose"]["x"], item["pose"]["y"]
        records.append({
            "cell": item["cell"], "repeat_index": item["repeat"],
            "probe": item["probe"], "probe_color": item["probe_color"],
            "in_spawn_support": item.get("in_spawn_support"),
            "spawn": {"grid": item["pose"], "logged": logged,
                      "dxy_mm": round(1000 * math.hypot(logged["x"] - gx, logged["y"] - gy), 2) if logged else None},
            "success": bool(probe_ok and not fault),
            "probe_sorted": bool(probe_ok),
            "n_parcels": len(sc["parcels"]),
            "n_sorted": sum(p["final"] == "correct" for p in sc["parcels"]),
            "parcels": sc["parcels"], "sort_order": sc["sort_order"],
            "duration_s": tr.get("duration_s"), "end_reason": tr["end_reason"],
            "fault": bool(fault), "fault_count": sc["faults"],
            "cycle_s": round((nxt - tr["start_ns"]) * 1e-9, 2) if nxt else None,
            "reset_ok": tr.get("reset_ok"), "hold_reclaims": tr.get("hold_reclaims"),
            "seed": meta["seed"], "grid_index_source": src, "matched_by": how,
            "sim_folder": folder.name, "run_id": man.get("run_id"), "trial": tr["trial"], "attempt": attempt.name,
        })
    return records, warnings


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def _rate(recs: list, key: str = "success") -> dict:
    n, k = len(recs), sum(bool(r[key]) for r in recs)
    return {"n": n, "k": k, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def summarize(records: list[dict]) -> dict:
    cells = {}
    for r in records:
        cells.setdefault(r["cell"], []).append(r)
    per_cell = []
    for c in sorted(cells):
        rs = cells[c]
        per_cell.append({
            "cell": c, "pose": rs[0]["spawn"]["grid"], "in_spawn_support": rs[0]["in_spawn_support"],
            "success": _rate(rs), "probe_sorted": _rate(rs, "probe_sorted"),
            "by_probe_color": {col: _rate([r for r in rs if r["probe_color"] == col])
                               for col in sorted({r["probe_color"] for r in rs})},
            "parcels_sorted_mean": round(float(np.mean([r["n_sorted"] for r in rs])), 3),
            "faults": sum(r["fault"] for r in rs),
        })
    n_parcels = sum(r["n_parcels"] for r in records)
    reasons = {}
    for r in records:
        reasons[r["end_reason"]] = reasons.get(r["end_reason"], 0) + 1
    dur = [r["duration_s"] for r in records if r["duration_s"] is not None]
    cyc = [r["cycle_s"] for r in records if r["cycle_s"] is not None]
    return {
        "n_episodes": len(records),
        "success": _rate(records),
        "probe_sorted": _rate(records, "probe_sorted"),
        "parcels_sorted_fraction": round(sum(r["n_sorted"] for r in records) / n_parcels, 4) if n_parcels else None,
        "all_four_sorted": _rate([{**r, "all4": r["n_sorted"] == r["n_parcels"] > 0} for r in records], "all4"),
        "by_probe_color": {col: _rate([r for r in records if r["probe_color"] == col])
                           for col in sorted({r["probe_color"] for r in records})},
        "faults": sum(r["fault"] for r in records),
        "end_reasons": reasons,
        "duration_s_median": round(float(np.median(dur)), 2) if dur else None,
        "cycle_s_median": round(float(np.median(cyc)), 2) if cyc else None,
        "spawn_dxy_mm_max": max((r["spawn"]["dxy_mm"] or 0.0 for r in records), default=None),
        "per_cell": per_cell,
    }


def git_sha(repo: Path) -> str:
    try:
        git = ["git", "-c", "core.autocrlf=true"]
        sha = subprocess.run(git + ["rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(git + ["status", "--porcelain", "--untracked-files=no"], cwd=repo,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "") if sha else "unknown"
    except OSError:
        return "unknown"


def load_results(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def write_results(path: Path, records: list[dict], config: dict, notes: str = "", name: str = "b2_dryrun") -> dict:
    records = sorted(records, key=lambda r: (r["cell"], r["repeat_index"]))
    doc = {
        "experiment": name,
        "date": time.strftime("%Y-%m-%d"),
        "git": git_sha(Path(__file__).resolve().parents[1]),
        "config": config,
        "metrics": summarize(records),
        "per_item": records,
        "notes": notes,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=float))
    os.replace(tmp, path)
    return doc


def merge(old: list[dict], new: list[dict]) -> list[dict]:
    """Keep the first record per (cell, repeat_index)."""
    out = {(r["cell"], r["repeat_index"]): r for r in new}
    out.update({(r["cell"], r["repeat_index"]): r for r in old})
    return list(out.values())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--attempts", nargs="+", required=True, help="attempt folders written by teleop_eval.py")
    ap.add_argument("--sim-logs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    args = ap.parse_args(argv)
    out = Path(args.out)
    old = load_results(out)
    config = old["config"] if old else {}
    records = []
    for a in args.attempts:
        recs, warns = parse_attempt(Path(a), Path(args.sim_logs))
        for w in warns:
            print("[parse]", w)
        records = merge(records, recs)
    doc = write_results(out, records, config, old["notes"] if old else "",
                        args.name or (old["experiment"] if old else out.stem))
    m = doc["metrics"]
    print(f"[parse] {m['n_episodes']} episodes, success {m['success']['k']}/{m['success']['n']}, "
          f"parcels sorted {m['parcels_sorted_fraction']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
