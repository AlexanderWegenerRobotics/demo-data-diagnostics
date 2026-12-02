"""Copy the spawn block of a simulator task yaml into a diagnostics spec yaml."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

FIELDS = ("x_range", "y_range", "yaw_range", "scale_range", "z")


def find_spawn(node):
    if isinstance(node, dict):
        if "spawn" in node and isinstance(node["spawn"], dict):
            return node["spawn"]
        for v in node.values():
            found = find_spawn(v)
            if found is not None:
                return found
    return None


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task_yaml")
    p.add_argument("--out", default="configs/sorting_spec.yaml")
    p.add_argument("--task", default="sorting")
    p.add_argument("--yaw-symmetry", type=int, default=1, help="rotational symmetry order of the object footprint (4 for a square box)")
    a = p.parse_args(argv)
    spawn = find_spawn(yaml.safe_load(Path(a.task_yaml).read_text()))
    if spawn is None:
        raise SystemExit(f"no spawn: block in {a.task_yaml}")
    missing = [f for f in ("x_range", "y_range", "yaw_range") if f not in spawn]
    if missing:
        raise SystemExit(f"spawn block lacks {missing}; keys present: {sorted(spawn)}")
    cfg = yaml.safe_load(Path(a.task_yaml).read_text())
    out_spawn = {k: spawn[k] for k in FIELDS if k in spawn}
    if "min_bin_dist" in spawn:
        bins = [o for o in cfg.get("objects", []) if o.get("role") == "bin"]
        out_spawn["exclusions"] = [{"name": b["name"], "center": [float(v) for v in b["pose"]["position"][:2]],
                                    "radius": float(spawn["min_bin_dist"])} for b in bins]
    spec = {"task": a.task, "source": str(a.task_yaml), "spawn": out_spawn,
            "diagnostics": {"yaw_symmetry": a.yaw_symmetry}, "perturbations": []}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(yaml.safe_dump(spec, sort_keys=False))
    print(Path(a.out).read_text())


if __name__ == "__main__":
    main()
