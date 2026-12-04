from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import savgol_filter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = (
    "duration",
    "path_length",
    "path_ratio",
    "pauses",
    "reversals",
    "mean_jerk",
    "gripper_toggles",
)
SCORE_FEATURES = ("duration", "path_ratio", "pauses", "reversals")


@dataclass
class QualityParams:
    pause_radius: float = 0.01
    pause_min_time: float = 0.5
    reversal_deadband: float = 0.02
    smooth_window: int = 9
    gripper_hysteresis: float = 0.3

    def to_dict(self) -> dict:
        return asdict(self)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(padded)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _smooth(x: np.ndarray, window: int, deriv: int, dt: float) -> np.ndarray:
    w = min(window, len(x) - (1 - len(x) % 2))
    if w < 5:
        out = x.copy()
        for _ in range(deriv):
            out = np.gradient(out, dt, axis=0)
        return out
    return savgol_filter(x, w, 3, deriv=deriv, delta=dt, axis=0)


def gripper_states(g: np.ndarray, hysteresis: float) -> np.ndarray:
    """Binary open(1)/closed(0) state of a 1-D gripper opening signal with hysteresis.

    Thresholds sit at `hysteresis` and `1 - hysteresis` of the episode's opening range,
    so a gripper that never moves gives a constant state.
    """
    g = np.asarray(g, dtype=np.float64).ravel()
    lo_v, hi_v = g.min(), g.max()
    if hi_v - lo_v < 1e-4:
        return np.ones(len(g), dtype=np.int8)
    lo = lo_v + hysteresis * (hi_v - lo_v)
    hi = hi_v - hysteresis * (hi_v - lo_v)
    state = np.empty(len(g), dtype=np.int8)
    s = 1 if g[0] >= (lo + hi) / 2 else 0
    for i, v in enumerate(g):
        if s == 1 and v < lo:
            s = 0
        elif s == 0 and v > hi:
            s = 1
        state[i] = s
    return state


def count_pauses(p: np.ndarray, dt: float, radius: float, min_time: float) -> int:
    """Number of dwell segments: maximal runs covered by windows of `min_time` in which
    the end effector stays within `radius` of the window start."""
    k = max(1, int(round(min_time / dt)))
    if len(p) <= k:
        return 0
    still = np.linalg.norm(p[k:] - p[:-k], axis=1) < radius
    covered = np.zeros(len(p), dtype=bool)
    for i in np.flatnonzero(still):
        covered[i : i + k + 1] = True
    return len(_runs(covered))


def _motion_direction(p: np.ndarray) -> np.ndarray:
    d = p[-1] - p[0]
    n = np.linalg.norm(d)
    if n > 1e-3:
        return d / n
    _, _, vt = np.linalg.svd(p - p.mean(axis=0), full_matrices=False)
    return vt[0]


def episode_features(ep: dict, params: QualityParams | None = None) -> dict[str, float]:
    params = params or QualityParams()
    p = np.asarray(ep["ee_pos"], dtype=np.float64)
    dt = float(ep["dt"])
    T = len(p)

    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    path_length = float(step.sum())

    state = gripper_states(ep["gripper"], params.gripper_hysteresis) if ep.get("gripper") is not None else np.ones(T, dtype=np.int8)
    closes = np.flatnonzero(np.diff(state) == -1) + 1
    if len(closes):
        k = closes[0]
        reference = np.linalg.norm(p[k] - p[0]) + np.linalg.norm(p[-1] - p[k])
    else:
        reference = np.linalg.norm(p[-1] - p[0])
    path_ratio = path_length / max(reference, 1e-3)

    vel = _smooth(p, params.smooth_window, 1, dt)
    pauses = count_pauses(p, dt, params.pause_radius, params.pause_min_time)

    v_dir = vel @ _motion_direction(p)
    signs = np.sign(v_dir[np.abs(v_dir) > params.reversal_deadband])
    reversals = int(np.count_nonzero(np.diff(signs) != 0))

    jerk = _smooth(p, params.smooth_window, 3, dt)
    mean_jerk = float(np.linalg.norm(jerk, axis=1).mean())

    return {
        "duration": T * dt,
        "path_length": path_length,
        "path_ratio": float(path_ratio),
        "pauses": float(pauses),
        "reversals": float(reversals),
        "mean_jerk": mean_jerk,
        "gripper_toggles": float(np.count_nonzero(np.diff(state))),
    }


def feature_matrix(episodes: list[dict], params: QualityParams | None = None) -> np.ndarray:
    return np.array([[episode_features(ep, params)[k] for k in FEATURES] for ep in episodes])


def _transform(F: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(F, 0, None))


def heuristic_score(F: np.ndarray, use: tuple[str, ...] = SCORE_FEATURES) -> np.ndarray:
    """Mean z-score of log1p features named in `use` (columns of F follow FEATURES); higher = worse."""
    X = _transform(F[:, [FEATURES.index(k) for k in use]])
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return ((X - X.mean(axis=0)) / sd).mean(axis=1)


def learned_score_loo(F: np.ndarray, tier: np.ndarray, groups: np.ndarray, C: float = 1.0) -> tuple[np.ndarray, dict]:
    """Held-out expected tier from multinomial logistic regression, leave-one-group-out.

    Returns the out-of-fold score per episode and the coefficients of a fit on all data.
    """
    X = _transform(F)
    score = np.full(len(F), np.nan)
    classes = np.unique(tier)
    for g in np.unique(groups):
        test = groups == g
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        model.fit(X[~test], tier[~test])
        proba = np.zeros((test.sum(), len(classes)))
        proba[:, np.searchsorted(classes, model.classes_)] = model.predict_proba(X[test])
        score[test] = proba @ classes
    full = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X, tier)
    lr = full[-1]
    coef = {"classes": lr.classes_.tolist(), "coef": lr.coef_.tolist(), "features": list(FEATURES)}
    return score, coef


SUM_OVER_ARMS = ("path_length", "pauses", "reversals", "gripper_toggles")
MEAN_OVER_ARMS = ("path_ratio", "mean_jerk")


def multi_arm_features(ep: dict, params: QualityParams | None = None, mask_key: str = "engaged",
                       min_path: float = 0.3) -> tuple[dict[str, float], list[str]]:
    """episode_features per arm (on its `mask_key` frames), combined over the arms that moved.

    Uses ep["arms"] when present (one entry per arm with ee_pos, gripper and the mask);
    otherwise falls back to the single-arm fields. duration is the longest masked span;
    counts and path length are summed over active arms; path ratio and jerk are averaged.
    An arm is active if its masked path exceeds min_path metres.
    """
    if "arms" not in ep:
        return episode_features(ep, params), ["primary"]
    per_arm, durations = {}, []
    for name, a in ep["arms"].items():
        idx = np.flatnonzero(a[mask_key]) if mask_key in a else np.arange(len(a["ee_pos"]))
        if len(idx) < 10:
            continue
        sl = slice(idx[0], idx[-1] + 1)
        f = episode_features({"ee_pos": a["ee_pos"][sl], "gripper": a["gripper"][sl], "dt": ep["dt"]}, params)
        durations.append(f["duration"])
        if f["path_length"] >= min_path:
            per_arm[name] = f
    if not per_arm:
        return {k: float("nan") for k in FEATURES}, []
    out = {"duration": float(max(durations))}
    for k in SUM_OVER_ARMS:
        out[k] = float(sum(f[k] for f in per_arm.values()))
    for k in MEAN_OVER_ARMS:
        out[k] = float(np.mean([f[k] for f in per_arm.values()]))
    return {k: out[k] for k in FEATURES}, sorted(per_arm)
