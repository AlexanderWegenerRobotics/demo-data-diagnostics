"""Latent coverage density: observation windows -> VAE encoder mean -> kNN density in latent space."""
from __future__ import annotations

import time

import numpy as np

from diagnostics import coverage as cov
from diagnostics.io import quat_to_matrix

FRAME_FIELDS = ("ee_pos(3)", "ee_rot6d(6)", "gripper(1)", "obj_pos_in_ee(3)", "cos(sym*rel_yaw)", "sin(sym*rel_yaw)")


def frame_features(ee_pos: np.ndarray, ee_quat: np.ndarray, gripper: np.ndarray, rel: np.ndarray, sym: int) -> np.ndarray:
    """Per-frame vector [..., 15]. rel is relative_states output (obj pos in EE frame, rel yaw, gripper)."""
    R = quat_to_matrix(ee_quat)
    yaw = rel[..., 3:4] * sym
    return np.concatenate([ee_pos, R[..., :, 0], R[..., :, 1], np.asarray(gripper)[..., :1], rel[..., :3], np.cos(yaw), np.sin(yaw)], axis=-1)


def arm_frame_features(ep: dict, arm: str, sym: int) -> np.ndarray:
    """[T, 15] for one arm with the nearest object, as in C4's trajectory state."""
    st, nearest, _ = cov.episode_arm_states(ep, arm)
    rel = st[np.arange(len(st)), nearest]
    a = ep["arms"][arm]
    return frame_features(a["ee_pos"], a["ee_quat"], a["gripper"], rel, sym)


def active_mask(ee_pos: np.ndarray, horizon: int = 39, min_dist: float = 0.01) -> np.ndarray:
    """True where the EE moves at least min_dist within the next horizon frames."""
    fut = ee_pos[np.minimum(np.arange(len(ee_pos)) + horizon, len(ee_pos) - 1)]
    return np.linalg.norm(fut - ee_pos, axis=1) >= min_dist


def window_ends(valid: np.ndarray, keep: np.ndarray, W: int) -> np.ndarray:
    """Frame indices t with keep[t] and valid on all of t-W+1..t."""
    c = np.concatenate([[0], np.cumsum(valid.astype(int))])
    t = np.arange(W - 1, len(valid))
    full = (c[t + 1] - c[t + 1 - W]) == W
    return t[full & keep[t]]


def windows(F: np.ndarray, ends: np.ndarray, W: int) -> np.ndarray:
    idx = ends[:, None] - W + 1 + np.arange(W)
    return F[idx].reshape(len(ends), -1)


def static_windows(frames: np.ndarray, W: int) -> np.ndarray:
    """Window of W identical frames per row: a state with no motion."""
    return np.repeat(frames[:, None, :], W, axis=1).reshape(len(frames), -1)


def spawn_frames(ep: dict, arm: str, sym: int) -> np.ndarray:
    """[n_obj, 15]: the arm at its first training frame with each object at its pose there."""
    a = ep["arms"][arm]
    t0 = cov.first_train_index(a["train_mask"])
    s = slice(t0, t0 + 1)
    rel = cov.relative_states(a["ee_pos"][s], a["ee_quat"][s], a["gripper"][s], ep["objects"]["pos"][s], ep["objects"]["quat"][s])[0]
    n = len(rel)
    return frame_features(np.repeat(a["ee_pos"][s], n, 0), np.repeat(a["ee_quat"][s], n, 0), np.repeat(a["gripper"][s], n, 0), rel, sym)


def query_frames(points: np.ndarray, z: float, home: tuple[np.ndarray, np.ndarray, float], sym: int) -> np.ndarray:
    """[n, 15]: objects placed at (x, y, yaw) with the EE at the home pose."""
    pos, quat, grip = home
    n = len(points)
    rel = cov.placed_object_states(points, z, home)
    return frame_features(np.tile(pos, (n, 1)), np.tile(quat, (n, 1)), np.full((n, 1), grip), rel, sym)


def build_vae(d_in: int, latent: int, hidden: int):
    import torch
    from torch import nn

    class VAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
            self.mu = nn.Linear(hidden, latent)
            self.logvar = nn.Linear(hidden, latent)
            self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, d_in))

        def forward(self, x):
            h = self.enc(x)
            mu, lv = self.mu(h), self.logvar(h).clamp(-10, 10)
            zz = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            return self.dec(zz), mu, lv

    return VAE()


def train_vae(X: np.ndarray, latent: int = 8, hidden: int = 256, epochs: int = 20, batch: int = 512, lr: float = 1e-3,
              beta: float = 1.0, seed: int = 0, device: str | None = None):
    """Train a VAE on standardized X. Returns (model, mean, std, per-epoch log)."""
    import torch

    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0
    Xn = torch.from_numpy(((X - mean) / std).astype(np.float32)).to(dev)
    model = build_vae(X.shape[1], latent, hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    log = []
    for e in range(epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xn), device=dev)
        rec_sum = torch.zeros((), device=dev)
        kl_sum = torch.zeros((), device=dev)
        for i in range(0, len(Xn), batch):
            xb = Xn[perm[i:i + batch]]
            xr, mu, lv = model(xb)
            rec = ((xr - xb) ** 2).sum(dim=1)
            kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(dim=1)
            loss = (rec + beta * kl).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            rec_sum += rec.detach().sum()
            kl_sum += kl.detach().sum()
        log.append({"epoch": e, "recon_mse_per_dim": float(rec_sum) / len(Xn) / X.shape[1], "kl": float(kl_sum) / len(Xn), "seconds": time.time() - t0})
    return model, mean, std, log


def encode(model, X: np.ndarray, mean: np.ndarray, std: np.ndarray, batch: int = 8192) -> np.ndarray:
    """Encoder mean for each row of X."""
    import torch

    dev = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(((X[i:i + batch] - mean) / std).astype(np.float32)).to(dev)
            out.append(model.mu(model.enc(xb)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.mu.out_features), np.float32)


def latent_density(pool: np.ndarray, queries: np.ndarray, k: int, pool_groups: np.ndarray | None = None,
                   query_groups: np.ndarray | None = None) -> np.ndarray:
    """kNN density in latent space (Euclidean, unscaled), optionally leave-one-group-out."""
    d = pool.shape[1]
    return cov.knn_density(pool, queries, k, np.ones(d), np.zeros(d), pool_groups, query_groups)
