"""Corrupt an ACT checkpoint for the B2 sanity check (a bad policy must score ~0).

Adds Gaussian noise of noise x (per-tensor std) to every floating-point weight. Shapes, configs
and normalization stats are unchanged, so the orchestrator loads it like the original.

  python -m envs.make_bad_checkpoint ../teleop-policy/checkpoints/act_sorting_relpos_v3/best.pt runs/bad_v3.pt
"""

from __future__ import annotations

import argparse

import torch


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    g = torch.Generator().manual_seed(args.seed)
    ckpt = torch.load(args.src, map_location="cpu")
    n = 0
    for k, w in ckpt["model"].items():
        if torch.is_floating_point(w) and w.numel() > 1:
            std = w.float().std()
            noise = torch.randn(w.shape, generator=g) * (std if std > 0 else 1.0) * args.noise
            ckpt["model"][k] = (w.float() + noise).to(w.dtype)
            n += 1
    ckpt["b2_corrupted"] = {"src": args.src, "noise": args.noise, "seed": args.seed, "tensors": n}
    torch.save(ckpt, args.dst)
    print(f"corrupted {n} tensors -> {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
