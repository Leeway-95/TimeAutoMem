"""Boundary refinement and pattern segmentation.

Local boundary refinement uses a k-NN classification score in the style of
ClaSP and ClaSS (Ermshaus, Schäfer, and Leser). This file is an independent
TimeAutoMem implementation. ClaSPy is BSD-3-Clause, Copyright (c) 2023 Arik
Ermshaus. The ClaSS reference code is BSD-3-Clause, Copyright (c) 2022 Arik
Ermshaus. Retain those notices; see NOTICE.
"""

from typing import Dict, List

import numpy as np
from scipy.signal import find_peaks as _find_peaks

KNN_CNT = 3
PEAKS_HEIGHT = 0.81
SEASON_PERIOD = 12


class BoundaryRefinementTool:
    def __init__(self, window_size: int = 5):
        if window_size < 2:
            raise ValueError("Need at least two samples per subsequence")
        self.window_size = window_size

    def score(self, series, split):
        w = self.window_size
        series = np.asarray(series, dtype=np.float64)
        left, right = series[max(0, split - 4 * w) : split], series[split : split + 4 * w]
        if min(len(left), len(right)) < 2 * w:
            return 0.0
        context = np.concatenate((left, right))
        scale = float(context.std())
        if scale < 1e-9:
            return 0.0
        # Only complete windows on either side participate in self-supervision.
        a, b = (np.lib.stride_tricks.sliding_window_view(s, w) for s in (left, right))
        starts = np.r_[np.arange(len(a)), len(left) + np.arange(len(b))]
        labels = starts >= len(left)
        x = (np.concatenate((a, b)) - float(context.mean())) / scale
        distances = np.sum((x[:, None] - x[None, :]) ** 2, axis=-1)
        distances[np.abs(starts[:, None] - starts) <= w // 2] = np.inf
        neighbors = np.argsort(distances, axis=1, kind="stable")[:, :KNN_CNT]
        predicted = labels[neighbors].sum(axis=1) > KNN_CNT / 2
        return sum(
            np.sum((labels == c) & (predicted == c))
            / (np.sum(labels == c) + np.sum(predicted == c))
            for c in (False, True)
        )

    def refine_boundary(self, series, candidate) -> int:
        series = np.asarray(series, dtype=np.float64)
        best, score = candidate, 0.0
        for t in range(
            max(1, candidate - self.window_size), min(len(series), candidate + self.window_size + 1)
        ):
            value = self.score(series, t)
            if (value, -abs(t - candidate)) > (score, -abs(best - candidate)):
                best, score = t, value
        return int(best)


boundary_refinement_tool = BoundaryRefinementTool()


PATTERN_PRIORITY_ORDER = [
    "Sudden Spike Outlier",
    "Level Shift Outlier",
    "Upward Trend",
    "Downward Trend",
    "Fixed Seasonality",
    "Shifting Seasonality",
    "Increased Volatility",
    "Decreased Volatility",
]

DEFAULT_THRESHOLDS = {
    "z_thresh": 2.5,
    "diff_multiplier": 3.0,
    "trend_threshold": 0.5,
    "fixed_season_thresh": 0.05,
    "shift_season_thresh": 0.3,
    "vol_inc_thresh": 1.3,
    "vol_dec_thresh": 0.77,
}


def _robust_scale(s):
    s = np.asarray(s, dtype=np.float64)
    mad = float(np.median(np.abs(s - np.median(s))))
    if mad > 1e-9:
        return 1.4826 * mad
    ptp = float(np.ptp(s))  # MAD vanishes on a constant background
    return ptp / 6.0 if ptp > 1e-9 else 1e-9


def _detect_spike(s):
    arr = np.asarray(s, dtype=np.float64)
    if arr.size < 3:
        return False
    median = float(np.median(arr))
    scale = _robust_scale(arr)
    moderate = np.abs(arr - median) > 3.0 * scale
    extreme = np.abs(arr - median) > 4.5 * scale
    if (
        not np.any(extreme)
        or int(extreme.sum()) > max(3, arr.size // 12)
        or int(moderate.sum()) > max(4, arr.size // 8)
    ):
        return False
    idx = np.flatnonzero(extreme)
    for group in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
        if group.size == 0 or group.size > 3:
            continue
        left = group[0] - 1
        right = group[-1] + 1
        peak = arr[group[np.argmax(np.abs(arr[group] - median))]]
        reverted = True
        if left >= 0:
            reverted = reverted and abs(arr[left] - median) < 0.6 * abs(peak - median)
        if right < arr.size:
            reverted = reverted and abs(arr[right] - median) < 0.6 * abs(peak - median)
        if reverted:
            return True
    return False


def _level_shift_split(s, dm):
    arr = np.asarray(s, dtype=np.float64)
    if arr.size < 6:
        return None
    changes = np.abs(np.diff(arr))
    split = int(changes.argmax()) + 1
    if min(split, arr.size - split) < 3:
        return None
    left, right = arr[:split], arr[split:]
    delta = abs(float(left.mean() - right.mean()))
    noise = max(float(left.std()), float(right.std()), 1e-9)
    if changes[split - 1] >= 0.6 * delta and delta > dm * noise:
        return split
    return None


def _detect_outliers(s, zt, dm):
    return _detect_spike(s) or _level_shift_split(s, dm) is not None


def _detect_trend(s):
    arr = np.asarray(s, dtype=np.float64)
    n = arr.size
    if n < 2:
        return 0.0
    x = np.arange(n)
    xm, ym = x.mean(), arr.mean()
    den = np.sum((x - xm) ** 2)
    if abs(den) < 1e-6:
        return 0.0
    slope = float(np.sum((x - xm) * (arr - ym)) / den)
    scale = float(np.ptp(arr)) + 1e-9
    return slope * (n - 1) / scale


def _detect_volatility(s):
    q = len(s) // 4
    if q < 2:
        return 1.0  # Insufficient observations are not a decrease.
    sf, sl = np.std(s[:q]) + 1e-9, np.std(s[-q:]) + 1e-9
    return sl / sf


def _season_period(s, default=SEASON_PERIOD):
    arr = np.asarray(s, dtype=np.float64)
    n = arr.size
    if n >= 2 * default:
        return default
    max_period = n // 2
    if max_period < 4:
        return default
    centered = arr - arr.mean()
    best, best_corr = default, -1.0
    for period in range(4, max_period + 1):
        left, right = centered[:-period], centered[period:]
        if left.std() < 1e-9 or right.std() < 1e-9:
            continue
        corr = float(np.corrcoef(left, right)[0, 1])
        if np.isfinite(corr) and corr > best_corr:
            best, best_corr = period, corr
    return best if best_corr >= 0.4 else default


def _detect_seasonality(s, fst, sst, period):
    if len(s) < 2 * period or np.ptp(s) == 0:
        return False, False
    from statsmodels.tsa.seasonal import seasonal_decompose

    dc = seasonal_decompose(s, period=period, extrapolate_trend="freq")
    scale = np.std(s)
    if np.std(dc.seasonal) <= fst * scale:
        return False, False
    cycles = (s - dc.trend)[: len(s) // period * period].reshape(-1, period)
    # A change in variance alone is not seasonality: the cycle must recur.
    centered = cycles - cycles.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    unit = centered / np.maximum(norms, 1e-12)
    if np.mean(np.sum(unit[:-1] * unit[1:], axis=1)) < 0.5:
        return False, False
    shift = np.ptp(cycles.std(axis=1)) > sst * scale
    return not shift, shift


def _outlier_subtype(s) -> str:
    arr = np.asarray(s, dtype=np.float64)
    if arr.size < 6:
        return "Sudden Spike Outlier"
    if _level_shift_split(arr, DEFAULT_THRESHOLDS["diff_multiplier"]) is not None:
        return "Level Shift Outlier"
    q = max(2, arr.size // 4)
    pre, post = arr[:q], arr[-q:]
    std = float(np.std(arr)) + 1e-9
    shift = abs(float(np.mean(pre)) - float(np.mean(post))) / std
    return "Level Shift Outlier" if shift > 0.8 else "Sudden Spike Outlier"


def detect_patterns(subsequence, period=None, thresholds=None):
    th = thresholds or DEFAULT_THRESHOLDS
    if len(subsequence) < 2:
        return []
    patterns = []
    if _detect_outliers(subsequence, th["z_thresh"], th["diff_multiplier"]):
        patterns.append(_outlier_subtype(subsequence))
    slope = _detect_trend(subsequence)
    if slope > th["trend_threshold"]:
        patterns.append("Upward Trend")
    elif slope < -th["trend_threshold"]:
        patterns.append("Downward Trend")
    period = period or _season_period(subsequence)
    fs, ss = _detect_seasonality(
        subsequence, th["fixed_season_thresh"], th["shift_season_thresh"], period
    )
    if fs:
        patterns.append("Fixed Seasonality")
    if ss:
        patterns.append("Shifting Seasonality")
    vr = _detect_volatility(subsequence)
    if vr > th["vol_inc_thresh"]:
        patterns.append("Increased Volatility")
    elif vr < th["vol_dec_thresh"]:
        patterns.append("Decreased Volatility")
    return patterns


def classify_subsequence(subsequence, period=None, thresholds=None):
    patterns = detect_patterns(subsequence, period, thresholds) or ["Normal"]
    for p in PATTERN_PRIORITY_ORDER:
        if p in patterns:
            return p
    return patterns[0]


def pattern_segment(series, start: int, end: int, period: int = None, thresholds=None) -> str:
    arr = np.asarray(series, dtype=np.float64).reshape(-1)
    start = max(0, int(start))
    end = min(arr.size, int(end) + 1)
    if end <= start:
        return "Normal"
    return classify_subsequence(arr[start:end], period=period, thresholds=thresholds)


def pattern_segment_tool(series, params: Dict) -> Dict:
    rng = params.get("range") or params.get("temporal_range") or [0, len(series) - 1]
    if isinstance(rng, (list, tuple)) and len(rng) >= 2:
        start, end = int(rng[0]), int(rng[1])
    else:
        start, end = 0, len(series) - 1
    return {"range": [start, end], "pattern": pattern_segment(series, start, end)}


def _mean_shift_candidates(series: np.ndarray) -> List[int]:
    arr = np.asarray(series, dtype=np.float64)
    if arr.size < 12:
        return []
    width = max(4, arr.size // 12)
    scores = []
    centers = list(range(width, arr.size - width + 1))
    for t in centers:
        left, right = arr[t - width : t], arr[t : t + width]
        noise = max(float(left.std()), float(right.std()), 1e-9)
        scores.append(abs(float(left.mean() - right.mean())) / noise)
    if not scores:
        return []
    peaks, props = _find_peaks(np.r_[0.0, scores, 0.0], height=3.0, distance=width)
    return [centers[i - 1] for i in peaks]


def detect_change_points(series: np.ndarray) -> List[int]:
    tool = boundary_refinement_tool
    series = np.asarray(series, dtype=np.float64)
    stride = tool.window_size
    centers = range(2 * stride, len(series) - 2 * stride + 1, stride)
    scores = [tool.score(series, t) for t in centers]
    peaks, _ = _find_peaks(np.r_[0.0, scores, 0.0], height=PEAKS_HEIGHT, distance=2)
    found = [centers[i - 1] for i in peaks]
    found.extend(_mean_shift_candidates(series))
    return sorted(set(found))
