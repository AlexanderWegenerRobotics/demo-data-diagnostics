"""Batch evaluation of an ACT checkpoint on a spawn grid in the teleop sim (B2).

For every grid entry x repeat: one closed-loop episode in the MuJoCo sim, driven by the
orchestrator's evaluation mode (teleop-orchestrator run.py --trials), scored per parcel from
the sim logs (envs/parse_episodes.py). Entries already in --out are skipped, so a second
invocation resumes. Runs on the Windows machine (simulator, orchestrator, checkpoint, GPU).

  python -m envs.teleop_eval --grid ../teleop-simulator/config/grids/sorting_2x2_fill3.yaml \\
      --checkpoint ../teleop-policy/checkpoints/act_sorting_relpos_v3/best.pt \\
      --repeats 2 --time-limit 90 --out results/b2_dryrun.json

Per attempt: config server (grid mode, --no-loop) first, then avatar.exe with a generated
config (sorting task, bimanual robot), then run.py in evaluate mode. The avatar's boot consumes
run grid entry 0 (a warm-up copy of the first entry); trial i runs on run grid entry i.
Probe colour alternates across repeats: odd repeats swap the probe with the first parcel of the
other colour, so the probe pose and the layout positions stay identical.
If the sim or orchestrator dies or stalls, everything is stopped, the finished episodes are
written, and a new attempt runs the remaining entries.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from envs.parse_episodes import git_sha, load_results, merge, parse_attempt, write_results

HERE = Path(__file__).resolve().parents[1]


def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def entry_objects(e: dict) -> list:
    if isinstance(e, list):
        return e
    return e["objects"] if "objects" in e else [e]


def object_colors(task: dict) -> dict:
    return {o["name"]: o.get("color", "") for o in task.get("objects", []) if o.get("role") == "object"}


def alternate_probe(objects: list, probe: str, colors: dict) -> tuple[list, str]:
    """Swap the probe's slot with the first other parcel of a different colour (positions unchanged)."""
    other = next((o["object"] for o in objects if o["object"] != probe and colors.get(o["object"]) != colors.get(probe)), None)
    if other is None:
        return objects, probe
    swapped = []
    for o in objects:
        o = dict(o)
        if o["object"] == probe:
            o["object"] = other
        elif o["object"] == other:
            o["object"] = probe
        swapped.append(o)
    return swapped, other


def plan_items(grid: dict, cells: list[int], repeats: int, colors: dict, alternate: bool = True) -> list[dict]:
    entries = grid["entries"]
    items = []
    for c in cells:
        e = entries[c]
        objs = [dict(o) for o in entry_objects(e)]
        probe = e.get("probe", objs[0]["object"]) if isinstance(e, dict) else objs[0]["object"]
        pose = next(o for o in objs if o["object"] == probe)
        for r in range(repeats):
            o_r, p_r = (alternate_probe(objs, probe, colors) if alternate and r % 2 == 1 else (objs, probe))
            items.append({
                "cell": c, "repeat": r, "probe": p_r, "probe_color": colors.get(p_r, ""),
                "pose": {"x": pose["position"][0], "y": pose["position"][1], "yaw": pose.get("yaw", 0.0)},
                "in_spawn_support": e.get("in_spawn_support") if isinstance(e, dict) else None,
                "objects": o_r,
            })
    return items


def remaining(items: list[dict], done: set) -> list[dict]:
    return [it for it in items if (it["cell"], it["repeat"]) not in done]


def write_attempt_inputs(attempt: Path, todo: list[dict], grid: dict) -> dict:
    """Run grid (warm-up + todo, each served once) and plan.json mapping run index -> item."""
    attempt.mkdir(parents=True, exist_ok=True)
    run_entries = [{"objects": todo[0]["objects"]}] + [{"objects": it["objects"]} for it in todo]
    doc = {"entries": run_entries}
    if grid.get("park"):
        doc["park"] = grid["park"]
    (attempt / "grid.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, default_flow_style=None))
    plan = {"started_ns": time.time_ns(), "items": {str(i + 1): {k: v for k, v in it.items() if k != "objects"}
                                                    for i, it in enumerate(todo)}}
    (attempt / "plan.json").write_text(json.dumps(plan, indent=1))
    return plan


def write_sim_configs(attempt: Path, sim_root: Path, sim_config: str, robot_config: str,
                      streamer_config: str, task_config: Path) -> tuple[Path, Path]:
    sim = load_yaml(sim_root / sim_config)
    sim.setdefault("simulation", {})["task_config"] = task_config.resolve().as_posix()
    sim_path = attempt / "sim_config.yaml"
    sim_path.write_text(yaml.safe_dump(sim, sort_keys=False))
    top = {"role": "avatar", "avatar_config": {
        "sim_config": sim_path.resolve().as_posix(),
        "robot_config": (sim_root / robot_config).resolve().as_posix(),
        "streamer_config": (sim_root / streamer_config).resolve().as_posix(),
    }}
    top_path = attempt / "config.yaml"
    top_path.write_text(yaml.safe_dump(top, sort_keys=False))
    return sim_path, top_path


def write_legacy_orch_config(attempt: Path, orch_root: Path, orch_config: str, checkpoint: Path,
                             camera_params: Path) -> Path:
    """Orchestrator config for an older orchestrator checkout without --checkpoint: the checkpoint
    and the camera parameters are written in as absolute paths."""
    cfg = load_yaml(orch_root / orch_config)
    cfg["modules"]["policy"]["checkpoint"] = checkpoint.resolve().as_posix()
    cfg.setdefault("geometry", {})["camera_params_path"] = camera_params.resolve().as_posix()
    out = attempt / "system.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out.resolve()


def find_avatar(sim_root: Path) -> Path:
    for sub in ("build/Release/avatar.exe", "build/Debug/avatar.exe", "build/Release/avatar", "build/avatar"):
        p = sim_root / sub
        if p.exists():
            return p
    raise FileNotFoundError(f"no avatar binary under {sim_root / 'build'}")


def manifest_phase(attempt: Path) -> str | None:
    found = sorted((attempt / "orch").glob("*/manifest.json"))
    try:
        return json.loads(found[-1].read_text()).get("phase") if found else None
    except (ValueError, OSError):
        return None


def manifest_trials(attempt: Path) -> int:
    found = sorted((attempt / "orch").glob("*/manifest.json"))
    if not found:
        return -1
    try:
        return len(json.loads(found[-1].read_text()).get("trials", []))
    except (ValueError, OSError):
        return -1


def stop_proc(p: subprocess.Popen | None, wait_s: float = 10.0) -> None:
    if p is None or p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(wait_s)
    except subprocess.TimeoutExpired:
        p.kill()


def send_line(p: subprocess.Popen, line: str) -> None:
    if p.stdin is None or p.stdin.closed:
        return
    try:
        p.stdin.write((line + "\n").encode())
        p.stdin.flush()
    except (OSError, ValueError):
        pass


def run_attempt(args, attempt: Path, todo: list[dict], grid: dict) -> dict:
    plan = write_attempt_inputs(attempt, todo, grid)
    sim_root, orch_root = Path(args.sim_root).resolve(), Path(args.orch_root).resolve()
    task = (sim_root / grid["task"]).resolve()
    sim_cfg, top_cfg = write_sim_configs(attempt, sim_root, args.sim_config, args.robot_config,
                                         args.streamer_config, task)
    avatar_root = Path(args.avatar_root).resolve() if args.avatar_root else sim_root
    server_sim_cfg = Path(args.server_sim_config).resolve() if args.server_sim_config else sim_cfg
    avatar_args = [] if args.avatar_own_config else [str(top_cfg)]
    env = dict(os.environ)
    if args.mujoco_bin and Path(args.mujoco_bin).exists():
        env["PATH"] = args.mujoco_bin + os.pathsep + env.get("PATH", "")
    logs = {n: open(attempt / f"{n}.log", "wb") for n in ("server", "avatar", "orchestrator")}
    server = avatar = orch = None
    info = {"attempt": attempt.name, "planned": len(todo), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "stop_reason": None}
    t_start = time.monotonic()
    try:
        server = subprocess.Popen(
            [args.sim_python, "-u", str(sim_root / "scripts" / "episode_config_server.py"), "--sim-config", str(server_sim_cfg),
             "--spawn-mode", "grid", "--grid-file", str(attempt / "grid.yaml"), "--no-loop",
             "--served-log", str(attempt / "served.csv"), "--lighting-seed", str(args.lighting_seed),
             "--lighting-profile", args.lighting_profile],
            cwd=sim_root / "scripts", stdout=logs["server"], stderr=subprocess.STDOUT)
        time.sleep(args.server_wait)
        if server.poll() is not None:
            info["stop_reason"] = f"config server exited ({server.returncode}), see server.log"
            return info
        avatar = subprocess.Popen([str(find_avatar(avatar_root))] + avatar_args, cwd=avatar_root / "build",
                                  stdout=logs["avatar"], stderr=subprocess.STDOUT, env=env)
        time.sleep(args.avatar_wait)
        if avatar.poll() is not None:
            info["stop_reason"] = f"avatar exited ({avatar.returncode}), see avatar.log"
            return info
        orch_cfg = args.orch_config
        if args.orch_legacy:
            orch_cfg = str(write_legacy_orch_config(attempt, orch_root, args.orch_config, Path(args.checkpoint),
                                                    avatar_root / "logs" / "camera_params.json"))
        cmd = [args.orch_python, "-u", "run.py", orch_cfg, "--trials", str(len(todo)),
               "--timeout", str(args.time_limit), "--name", args.name, "--out", str((attempt / "orch").resolve())]
        if not args.orch_legacy:
            cmd += ["--checkpoint", str(Path(args.checkpoint).resolve()), "--end-on-fault"]
            if not args.no_early_stop:
                cmd.append("--stop-when-binned")
        orch = subprocess.Popen(cmd, cwd=orch_root, stdin=subprocess.PIPE, stdout=logs["orchestrator"],
                                stderr=subprocess.STDOUT)
        send_line(orch, "yes")
        last_n, last_change = -1, time.monotonic()
        stdin_open = True
        stall_s = args.time_limit + args.reset_timeout + args.stall_margin
        while True:
            time.sleep(2.0)
            if orch.poll() is not None:
                info["stop_reason"] = f"orchestrator exited ({orch.returncode})"
                break
            if avatar.poll() is not None:
                info["stop_reason"] = f"avatar exited ({avatar.returncode})"
                break
            if stdin_open and manifest_phase(attempt) in ("done", "aborted"):
                try:
                    orch.stdin.close()
                except OSError:
                    pass
                stdin_open = False
            n = manifest_trials(attempt)
            if n != last_n:
                last_n, last_change = n, time.monotonic()
                if n >= 0:
                    print(f"[b2] {attempt.name}: {n}/{len(todo)} trials done, "
                          f"{time.monotonic() - t_start:.0f} s elapsed", flush=True)
            limit = args.startup_timeout if n < 0 else stall_s
            if time.monotonic() - last_change > limit:
                info["stop_reason"] = f"stalled: no trial finished for {limit:.0f} s"
                break
    except KeyboardInterrupt:
        info["stop_reason"] = "interrupted"
        raise
    finally:
        if orch is not None and orch.poll() is None:
            send_line(orch, "stop")
            try:
                orch.wait(30)
            except subprocess.TimeoutExpired:
                stop_proc(orch)
        time.sleep(args.flush_wait)
        stop_proc(avatar)
        stop_proc(server)
        for f in logs.values():
            f.close()
        info["wall_s"] = round(time.monotonic() - t_start, 1)
        info["trials_finished"] = max(0, manifest_trials(attempt))
        (attempt / "info.json").write_text(json.dumps(info, indent=1))
    return info


def score_attempt(attempt: Path, sim_logs: Path) -> list[dict]:
    if not (attempt / "plan.json").exists():
        return []
    try:
        new, warns = parse_attempt(attempt, sim_logs)
    except Exception as e:
        print(f"[b2] {attempt.name}: scoring failed ({e!r}); the run is kept, rescore with --parse-only", file=sys.stderr)
        return []
    for w in warns:
        print("[b2]", w)
    return new


def base_config(args, grid_path: Path, cells: list[int]) -> dict:
    sim_root, orch_root = Path(args.sim_root).resolve(), Path(args.orch_root).resolve()
    return {
        "grid": grid_path.as_posix(), "cells": cells, "repeats": args.repeats,
        "probe_color_alternates": not args.no_alternate,
        "checkpoint": Path(args.checkpoint).as_posix(),
        "time_limit_s": args.time_limit, "time_limit_source": args.time_limit_source,
        "early_stop": ({"fault": False, "all_in_bins": False} if args.orch_legacy
                       else {"fault": True, "all_in_bins": not args.no_early_stop}),
        "orchestrator_legacy": args.orch_legacy,
        "orchestrator_config": args.orch_config, "sim_config": args.sim_config, "robot_config": args.robot_config,
        "lighting": f"fixed, seed {args.lighting_seed}, profile {args.lighting_profile}",
        "avatar_root": Path(args.avatar_root).as_posix() if args.avatar_root else None,
        "avatar_config": "the avatar's own config/config.yaml" if args.avatar_own_config else "generated",
        "latency": "none injected (sim and orchestrator on one machine, UDP loopback)",
        "success": "probe parcel resting in its colour's bin at episode end (held 1 s, xy < 8 cm of bin centre, "
                   "z < 0.80 m), and no arm fault in the episode",
        "repos": {"teleop-simulator": git_sha(sim_root), "teleop-orchestrator": git_sha(orch_root),
                  **({"avatar": git_sha(Path(args.avatar_root))} if args.avatar_root else {})},
        "attempts": [],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--grid", required=True, help="grid file (make_grid.py, ideally with --fill-parcels 3)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out", required=True, help="results JSON; existing entries are skipped (resume)")
    ap.add_argument("--time-limit", type=float, required=True, help="seconds per episode (1.5 x median human duration)")
    ap.add_argument("--time-limit-source", default="", help="how --time-limit was derived, stored in config")
    ap.add_argument("--cells", type=int, nargs="*", default=None, help="subset of grid entry indices (default all)")
    ap.add_argument("--name", default=None, help="experiment name (default: --out stem)")
    ap.add_argument("--run-dir", default=None, help="attempt folders (default runs/<name>)")
    ap.add_argument("--sim-root", default=str(HERE.parent / "teleop-simulator"))
    ap.add_argument("--orch-root", default=str(HERE.parent / "teleop-orchestrator"))
    ap.add_argument("--orch-config", default="configs/system.yaml")
    ap.add_argument("--sim-config", default="config/sim_config_bimanual.yaml")
    ap.add_argument("--robot-config", default="config/robot_config_bimanual.yaml")
    ap.add_argument("--streamer-config", default="config/pipeline_config_bimanual.yaml")
    ap.add_argument("--mujoco-bin", default=r"C:\dev\mujoco-3.14.0\bin")
    ap.add_argument("--sim-python", default=sys.executable)
    ap.add_argument("--orch-python", default=sys.executable)
    ap.add_argument("--lighting-seed", type=int, default=0)
    ap.add_argument("--lighting-profile", default="current", choices=("current", "sept2026"))
    ap.add_argument("--avatar-root", default=None,
                    help="separate sim checkout whose build/ avatar runs (logs land in its logs/); "
                         "the grid server still runs from --sim-root")
    ap.add_argument("--avatar-own-config", action="store_true",
                    help="start the avatar without a config argument (it reads its own config/config.yaml)")
    ap.add_argument("--orch-legacy", action="store_true",
                    help="orchestrator checkout older than b2-batch-eval (no --checkpoint / early stops): pass the "
                         "checkpoint through a generated config; episodes always run to the time limit")
    ap.add_argument("--server-sim-config", default=None,
                    help="sim config the grid server reads (default: the generated one)")
    ap.add_argument("--no-alternate", action="store_true", help="keep the grid's probe on every repeat")
    ap.add_argument("--no-early-stop", action="store_true", help="run every episode to the time limit")
    ap.add_argument("--server-wait", type=float, default=2.0)
    ap.add_argument("--avatar-wait", type=float, default=10.0)
    ap.add_argument("--startup-timeout", type=float, default=240.0)
    ap.add_argument("--reset-timeout", type=float, default=45.0)
    ap.add_argument("--stall-margin", type=float, default=60.0)
    ap.add_argument("--flush-wait", type=float, default=3.0)
    ap.add_argument("--max-failed-attempts", type=int, default=3)
    ap.add_argument("--plan-only", action="store_true", help="print what would run and exit")
    ap.add_argument("--parse-only", action="store_true",
                    help="rescore every attempt folder under --run-dir into --out without running anything")
    args = ap.parse_args(argv)

    out = Path(args.out)
    args.name = args.name or out.stem
    grid_path = Path(args.grid)
    grid = load_yaml(grid_path)
    sim_root = Path(args.sim_root)
    sim_logs = Path(args.avatar_root or args.sim_root) / "logs"
    task_path = sim_root / grid["task"]
    colors = object_colors(load_yaml(task_path))
    cells = args.cells if args.cells else list(range(len(grid["entries"])))
    items = plan_items(grid, cells, args.repeats, colors, alternate=not args.no_alternate)
    old = load_results(out)
    records = old["per_item"] if old else []
    config = old["config"] if old else base_config(args, grid_path, cells)
    if old and (old["config"].get("grid") != grid_path.as_posix() or old["config"].get("checkpoint") != Path(args.checkpoint).as_posix()):
        print(f"[b2] {out} was written for another grid/checkpoint; use a new --out", file=sys.stderr)
        return 2
    config["cells"] = sorted(set(config.get("cells", [])) | set(cells))
    config["repeats"] = max(config.get("repeats", 0), args.repeats)
    todo = remaining(items, {(r["cell"], r["repeat_index"]) for r in records})
    print(f"[b2] {len(items)} planned, {len(items) - len(todo)} already in {out}, {len(todo)} to run")
    if args.plan_only:
        for it in todo:
            print(f"  cell {it['cell']:3d} repeat {it['repeat']} probe {it['probe']} ({it['probe_color']}) "
                  f"at ({it['pose']['x']:.3f}, {it['pose']['y']:.3f})")
        return 0
    run_dir = Path(args.run_dir or HERE / "runs" / args.name)
    if args.parse_only:
        config = base_config(args, grid_path, cells)
        records = []
        for attempt in sorted(run_dir.glob("attempt_*")):
            info_path = attempt / "info.json"
            info = json.loads(info_path.read_text()) if info_path.exists() else {"attempt": attempt.name}
            new = score_attempt(attempt, sim_logs)
            info["scored"] = len(new)
            config["attempts"].append(info)
            records = merge(records, new)
        doc = write_results(out, records, config, "", args.name)
        m = doc["metrics"]
        print(f"[b2] parse-only: {m['n_episodes']} episodes, success {m['success']['k']}/{m['success']['n']} -> {out}")
        return 0
    failed = 0
    while todo:
        k = 1 + len(list(run_dir.glob("attempt_*"))) if run_dir.exists() else 1
        attempt = run_dir / f"attempt_{k:02d}"
        print(f"[b2] {attempt}: {len(todo)} episodes")
        interrupted = False
        try:
            info = run_attempt(args, attempt, todo, grid)
        except KeyboardInterrupt:
            interrupted = True
            info = {"attempt": attempt.name, "stop_reason": "interrupted"}
        new = score_attempt(attempt, sim_logs)
        info["scored"] = len(new)
        config["attempts"].append(info)
        records = merge(records, new)
        write_results(out, records, config, old["notes"] if old else "", args.name)
        print(f"[b2] {attempt.name}: {info.get('stop_reason')}; scored {len(new)} -> {out}")
        if interrupted:
            return 130
        todo = remaining(items, {(r["cell"], r["repeat_index"]) for r in records})
        failed = 0 if new else failed + 1
        if todo and failed >= args.max_failed_attempts:
            print(f"[b2] {failed} attempts in a row scored nothing; stopping with {len(todo)} left", file=sys.stderr)
            return 1
    print(f"[b2] done: {len(records)} episodes in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
