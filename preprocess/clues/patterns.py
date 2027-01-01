import json
import math
import statistics

from ..config import CATEGORY_PRIORITY, PATTERN_CATEGORY, fill, load_config

_GATE_ZH = load_config("patterns.json")["gate_zh"]
_TEMPLATES = load_config("qa_templates.json")

__all__ = [
    "safe_float",
    "parse_series",
    "mean",
    "stdev",
    "median",
    "mad",
    "autocorr_peak",
    "quiet_draw",
    "analyze_segment",
    "PATTERN_GATES",
    "pattern_determinant",
    "gates_fire",
]


def safe_float(x, default=0.0):
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except (TypeError, ValueError):
        return default


def parse_series(raw):
    if isinstance(raw, (list, tuple)):
        return [safe_float(v) for v in raw]
    if not isinstance(raw, str):
        return []
    s = raw.strip()
    if not s:
        return []
    try:
        val = json.loads(s)
    except (json.JSONDecodeError, TypeError):
        try:
            val = eval(s, {"__builtins__": {}}, {})  # noqa: S307 - trusted local data
        except (ValueError, SyntaxError):
            return []
    if isinstance(val, (list, tuple)):
        return [safe_float(v) for v in val]
    return []


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def stdev(xs):
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def median(xs):
    return statistics.median(xs) if xs else 0.0


def mad(xs):
    if not xs:
        return 0.0
    m = statistics.median(xs)
    return statistics.median([abs(x - m) for x in xs])


def autocorr_peak(xs, max_lag=None):
    n = len(xs)
    if n < 8:
        return 0.0
    m = mean(xs)
    denom = sum((x - m) ** 2 for x in xs)
    if denom < 1e-12:
        return 0.0
    max_lag = max_lag or max(2, n // 2)
    best = 0.0
    for lag in range(2, min(max_lag, n - 2) + 1):
        num = sum((xs[i] - m) * (xs[i + lag] - m) for i in range(n - lag))
        c = num / denom
        if c > best:
            best = c
    return best


def quiet_draw(rng, mu, sigma):
    z = rng.gauss(0.0, 1.0)
    return mu + max(-2.5, min(2.5, z)) * sigma


def analyze_segment(vals):
    vals = [v for v in vals if v is not None]
    n = len(vals)
    if n < 4:
        return {
            "pattern": "fixed seasonality",
            "category": "seasonality",
            "priority": 3,
            "stats": {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "range": 0.0},
            "features": {},
        }
    m, sd = mean(vals), stdev(vals)
    mn, mx = min(vals), max(vals)
    sd_safe = sd if sd > 1e-9 else 1e-9
    third = max(1, n // 3)
    half = max(1, n // 2)
    head, tail = vals[:third], vals[-third:]
    fh, sh = vals[:half], vals[half:]

    max_abs_z = max(abs(v - m) / sd_safe for v in vals)
    level_shift = abs(mean(sh) - mean(fh)) / sd_safe
    trend = (mean(tail) - mean(head)) / sd_safe
    seas = autocorr_peak(vals)
    vol_ratio = (stdev(sh) + 1e-9) / (stdev(fh) + 1e-9)

    features = {
        "max_abs_z": round(max_abs_z, 3),
        "level_shift_score": round(level_shift, 3),
        "trend_score": round(trend, 3),
        "seasonality_score": round(seas, 3),
        "volatility_ratio": round(vol_ratio, 3),
    }

    if max_abs_z >= 3.5:
        pattern = "sudden spike outlier"
    elif level_shift >= 1.2:
        pattern = "level shift outlier"
    elif abs(trend) >= 1.0:
        pattern = "upward trend" if trend > 0 else "downward trend"
    elif seas >= 0.5 and (vol_ratio >= 1.3 or abs(trend) >= 0.5):
        pattern = "shifting seasonality"
    elif seas >= 0.5:
        pattern = "fixed seasonality"
    elif vol_ratio >= 1.6:
        pattern = "increased volatility"
    elif vol_ratio <= 0.62:
        pattern = "decreased volatility"
    else:
        candidates = {
            "upward trend": max(0.0, trend),
            "downward trend": max(0.0, -trend),
            "fixed seasonality": seas,
            "increased volatility": max(0.0, vol_ratio - 1.0),
            "decreased volatility": max(0.0, 1.0 - vol_ratio),
            "level shift outlier": level_shift * 0.5,
            "sudden spike outlier": max_abs_z / 4.0,
        }
        pattern = max(candidates, key=candidates.get)

    return {
        "pattern": pattern,
        "category": PATTERN_CATEGORY[pattern],
        "priority": CATEGORY_PRIORITY[PATTERN_CATEGORY[pattern]],
        "stats": {
            "mean": round(m, 4),
            "std": round(sd, 4),
            "min": round(mn, 4),
            "max": round(mx, 4),
            "range": round(mx - mn, 4),
        },
        "features": features,
    }


PATTERN_GATES = {
    "sudden spike outlier": ("max_abs_z", 3.5, ">=", "max |z| >= 3.5"),
    "level shift outlier": ("level_shift_score", 1.2, ">=", "level-shift score >= 1.2"),
    "upward trend": ("trend_score", 1.0, ">=", "trend score >= 1.0"),
    "downward trend": ("trend_score", -1.0, "<=", "trend score <= -1.0"),
    "fixed seasonality": ("seasonality_score", 0.5, ">=", "peak autocorrelation >= 0.5"),
    "shifting seasonality": (
        "seasonality_score",
        0.5,
        ">=",
        "peak autocorrelation >= 0.5 with drift",
    ),
    "increased volatility": (
        "volatility_ratio",
        1.6,
        ">=",
        "second/first-half volatility ratio >= 1.6",
    ),
    "decreased volatility": (
        "volatility_ratio",
        0.62,
        "<=",
        "second/first-half volatility ratio <= 0.62",
    ),
}


def pattern_determinant(info):
    pat = info["pattern"]
    feat, thr, op, en_txt = PATTERN_GATES[pat]
    value = info["features"].get(feat)
    holds = value is not None and (value >= thr if op == ">=" else value <= thr)
    return {
        "pattern": pat,
        "feature": feat,
        "value": value,
        "threshold": thr,
        "op": op,
        "holds": bool(holds),
        "en": f"{en_txt}; measured {feat} = {value}",
        "zh": fill(_TEMPLATES, "determinant_zh", gate=_GATE_ZH[pat], feature=feat, value=value),
    }


def gates_fire(info):
    f = info.get("features", {})
    return {
        "sudden spike outlier": f.get("max_abs_z", 0) >= 3.5,
        "level shift outlier": f.get("level_shift_score", 0) >= 1.2,
        "upward trend": f.get("trend_score", 0) >= 1.0,
        "downward trend": f.get("trend_score", 0) <= -1.0,
        "fixed seasonality": f.get("seasonality_score", 0) >= 0.5,
        "shifting seasonality": (
            f.get("seasonality_score", 0) >= 0.5
            and (f.get("volatility_ratio", 1) >= 1.3 or abs(f.get("trend_score", 0)) >= 0.5)
        ),
        "increased volatility": f.get("volatility_ratio", 1) >= 1.6,
        "decreased volatility": f.get("volatility_ratio", 1) <= 0.62,
    }
