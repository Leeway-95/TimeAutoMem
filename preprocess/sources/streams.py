import csv
import json
import math
import os
import random

from ..clues.patterns import (
    analyze_segment,
    mad,
    mean,
    median,
    pattern_determinant,
    quiet_draw,
)
from ..config import (
    BACKGROUND_PATTERN,
    BACKGROUND_PATTERN_ZH,
    BASE_LEN,
    BG_SCALE_RATIO,
    COMPONENT_TRIES,
    EVENT_DENSITY_TARGET,
    MIN_GAP,
    PATTERN_CATEGORY,
    PATTERN_ZH,
    PATTERNS,
    WINDOW_SIZE,
    WINDOW_STRIDE,
    fill,
    load_config,
)

_TEMPLATES = load_config("qa_templates.json")

__all__ = [
    "load_rows",
    "write_jsonl",
    "write_csv",
    "qa_gain",
    "sliding_axis",
    "pattern_strength",
    "select_diverse",
    "select_outliers_first",
    "analyze_segment_from_candidate",
    "assemble_channels",
    "stream_record",
    "make_clue",
    "flat_row",
    "synthesize_component",
]


def load_rows(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader(fh))


def write_jsonl(path, items):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")


def write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def qa_gain(task, pattern_zh):
    if task == "understanding":
        return {
            "en": "Answering correctly requires retrieving this event window: the queried "
            "temporal pattern exists only here, while the quiet baseline windows "
            "contain none of the eight patterns.",
            "zh": fill(_TEMPLATES, "qa_gain_understanding"),
        }
    if task == "prediction":
        return {
            "en": "The prediction verdict at the query point is determined by this labelled "
            "event window; retrieving it supplies the outcome evidence, whereas quiet "
            "windows provide no event signal.",
            "zh": fill(_TEMPLATES, "qa_gain_prediction"),
        }
    return {
        "en": f"The reasoning answer is grounded on this event: the window supplies the "
        f"{pattern_zh} evidence the question asks about; without retrieving it only "
        f"quiet baseline remains and the answer is unsupported.",
        "zh": fill(_TEMPLATES, "qa_gain_reasoning", pattern=pattern_zh),
    }


def sliding_axis(length, size=WINDOW_SIZE, stride=WINDOW_STRIDE):
    if length <= size:
        return [[0, max(0, length - 1)]]
    axis = [[s, s + size - 1] for s in range(0, length - size + 1, stride)]
    if axis[-1][1] < length - 1:
        axis.append([length - size, length - 1])
    return axis


def pattern_strength(info):
    f = info.get("features", {})
    p = info["pattern"]
    if p == "sudden spike outlier":
        return f.get("max_abs_z", 0.0)
    if p == "level shift outlier":
        return f.get("level_shift_score", 0.0)
    if p in ("upward trend", "downward trend"):
        return abs(f.get("trend_score", 0.0))
    if p == "fixed seasonality":
        return f.get("seasonality_score", 0.0)
    if p == "shifting seasonality":
        return f.get("seasonality_score", 0.0) + abs(f.get("trend_score", 0.0)) * 0.3
    if p == "increased volatility":
        return f.get("volatility_ratio", 1.0) - 1.0
    return max(0.0, 1.0 - f.get("volatility_ratio", 1.0))


def select_diverse(candidates, k, rng):
    buckets = {p: [] for p in PATTERNS}
    pool = candidates[:]
    rng.shuffle(pool)
    for c in pool:
        c["_strength"] = pattern_strength(c.get("info") or analyze_segment_from_candidate(c))
        buckets.setdefault(c["pattern"], []).append(c)
    for p in PATTERNS:
        buckets[p].sort(key=lambda c: -c["_strength"])
    picked, idx = [], {p: 0 for p in PATTERNS}
    while len(picked) < k:
        progressed = False
        for p in PATTERNS:
            if idx[p] < len(buckets.get(p, [])):
                picked.append(buckets[p][idx[p]])
                idx[p] += 1
                progressed = True
                if len(picked) >= k:
                    break
        if not progressed:
            break
    picked.sort(key=lambda c: c.get("_order", 0))
    return picked


def select_outliers_first(candidates, k, rng):
    pool = candidates[:]
    rng.shuffle(pool)
    for c in pool:
        c["_strength"] = pattern_strength(c.get("info") or analyze_segment_from_candidate(c))
    outliers = [
        c
        for c in pool
        if (c.get("info") or analyze_segment_from_candidate(c))["category"] == "outlier"
    ]
    others = [c for c in pool if id(c) not in {id(x) for x in outliers}]
    outliers.sort(key=lambda c: -c["_strength"])
    picked = outliers[:k]
    if len(picked) < k and others:
        picked.extend(select_diverse(others, k - len(picked), rng))
    picked.sort(key=lambda c: c.get("_order", 0))
    return picked


def analyze_segment_from_candidate(c):
    seg = next(iter(c.get("channels", {}).values()), [])
    return analyze_segment(seg)


def assemble_channels(
    event_cands, rng, base_len=BASE_LEN, density=EVENT_DENSITY_TARGET, min_gap=MIN_GAP
):
    var_names = []
    for c in event_cands:
        for n in c["channels"]:
            if n not in var_names:
                var_names.append(n)
    primary = var_names[0]
    lens = [len(next(iter(c["channels"].values()))) for c in event_cands]
    total_event = sum(lens)

    target = max(base_len, int(total_event / density))
    n_gap = len(lens) + 1
    total_base = max(target - total_event, n_gap * (min_gap + 64))
    weights = [2.0, 1.4, 1.4, 2.0][:n_gap]
    weights = (weights + [1.4] * n_gap)[:n_gap]
    wsum = sum(weights)
    gaps = [min_gap + int((total_base - n_gap * min_gap) * w / wsum) for w in weights]
    gaps[0] += max(0, total_base - sum(gaps))

    stats = {}
    for name in var_names:
        vals = [v for c in event_cands if name in c["channels"] for v in c["channels"][name]]
        if vals:
            stats[name] = (median(vals), max(mad(vals) * BG_SCALE_RATIO, 1e-4))
        else:
            stats[name] = (0.0, 1e-4)

    outputs = {name: [] for name in var_names}
    positions = []
    for i, c in enumerate(event_cands):
        for name in var_names:
            mu, sg = stats[name]
            outputs[name].extend(round(quiet_draw(rng, mu, sg), 4) for _ in range(gaps[i]))
        s = len(outputs[primary])
        for name in var_names:
            if name in c["channels"]:
                outputs[name].extend(round(float(v), 4) for v in c["channels"][name])
            else:
                mu, sg = stats[name]
                outputs[name].extend(round(quiet_draw(rng, mu, sg), 4) for _ in range(lens[i]))
        positions.append((s, len(outputs[primary]) - 1))
    for name in var_names:
        mu, sg = stats[name]
        outputs[name].extend(round(quiet_draw(rng, mu, sg), 4) for _ in range(gaps[-1]))

    length = len(outputs[primary])
    baseline = {
        "pattern": BACKGROUND_PATTERN,
        "pattern_zh": BACKGROUND_PATTERN_ZH,
        "coverage": round(1.0 - total_event / length, 4),
        "source": "near_flat_stationary_gaussian_robust_centre_"
        f"scale_{BG_SCALE_RATIO}_x_mad_tail_clipped_2.5",
        "per_variable": {
            name: {"mu": round(m, 4), "sigma": round(sg, 4)} for name, (m, sg) in stats.items()
        },
    }
    return outputs, positions, baseline


def stream_record(
    sid, task, dataset, domain_label, outputs, positions, baseline, var_primary="primary"
):
    length = len(outputs[var_primary])
    return {
        "id": sid,
        "task": task,
        "dataset": dataset,
        "domain": domain_label,
        "length": length,
        "variables": [{"name": n, "length": len(series)} for n, series in outputs.items()],
        "variable_series": outputs,
        "series": outputs[var_primary],
        "windowing": {
            "size": WINDOW_SIZE,
            "stride": WINDOW_STRIDE,
            "num_windows": 0,
            "axis": sliding_axis(length),
        },
        "background": baseline,
        "clues": [],
    }


def make_clue(
    clue_id,
    variable,
    start,
    end,
    info,
    domain_key,
    task,
    q_en,
    q_zh,
    a_en,
    a_zh,
    event_bi,
    event_flag,
    gain,
    reasoning_type="",
    extra=None,
):
    pattern = info["pattern"]
    clue = {
        "clue_id": clue_id,
        "variable": variable,
        "start": int(start),
        "end": int(end),
        "pattern": pattern,
        "pattern_zh": PATTERN_ZH[pattern],
        "category": info["category"],
        "priority": info["priority"],
        "reasoning_type": reasoning_type,
        "event": event_bi["en"],
        "event_bi": event_bi,
        "event_flag": event_flag,
        "question_en": q_en,
        "question_zh": q_zh,
        "answer_en": a_en,
        "answer_zh": a_zh,
        "question": q_en,
        "answer": a_en,
        "qa_gain": gain,
        "signal_stats": info["stats"],
        "features": info["features"],
        "source": "stream",
    }
    if extra:
        clue.update(extra)
    return clue


def flat_row(stream_id, dataset, c):
    return {
        "stream_id": stream_id,
        "dataset": dataset,
        "clue_id": c["clue_id"],
        "variable": c.get("variable", "primary"),
        "start": c["start"],
        "end": c["end"],
        "pattern": c["pattern"],
        "pattern_zh": c["pattern_zh"],
        "category": c["category"],
        "priority": c["priority"],
        "reasoning_type": c.get("reasoning_type", ""),
        "event_en": c["event_bi"]["en"],
        "event_zh": c["event_bi"]["zh"],
        "event_flag": c["event_flag"],
        "question_en": c["question_en"],
        "question_zh": c["question_zh"],
        "answer_en": c["answer_en"],
        "answer_zh": c["answer_zh"],
        "qa_gain_en": c["qa_gain"]["en"],
        "qa_gain_zh": c["qa_gain"]["zh"],
        "question": c["question_en"],
        "answer": c["answer_en"],
    }


def _clip(v, c):
    return -c if v < -c else (c if v > c else v)


def synthesize_component(pattern, n, rng, tries=COMPONENT_TRIES):
    family = PATTERN_CATEGORY[pattern]
    for _ in range(tries):
        spec = {"pattern": pattern, "n": n, "baseline": "stationary_gaussian"}
        if pattern == "sudden spike outlier":
            noise = [_clip(rng.gauss(0.0, 1.0), 3.1) for _ in range(n)]
            n_imp = rng.choice((1, 1, 2))
            amp = rng.uniform(3.9, 5.4)
            pos = rng.sample(range(n // 8, max(n // 8 + 1, n - n // 8)), n_imp)
            for p in pos:
                noise[p] = amp * rng.choice((-1, 1))
            spec.update({"impulse_positions": pos, "impulse_amplitude": round(amp, 3)})
            vals = noise
        elif pattern == "level shift outlier":
            d = rng.uniform(1.45, 2.2)
            half = n // 2
            vals = [_clip(rng.gauss(0.0, 1.0), 3.0) for _ in range(half)] + [
                d + _clip(rng.gauss(0.0, 1.0), 2.6) for _ in range(n - half)
            ]
            spec.update({"step_magnitude_sigma": round(d, 3), "step_at": half})
        elif pattern in ("upward trend", "downward trend"):
            a = rng.uniform(0.82, 1.08) * (1 if pattern == "upward trend" else -1)
            q = rng.uniform(0.85, 1.05)
            vals = [
                a * (2.0 * i / max(1, n - 1) - 1.0) + _clip(rng.gauss(0.0, q), 2.5)
                for i in range(n)
            ]
            spec.update({"slope_sigma_per_window": round(a, 3), "noise_sigma": round(q, 3)})
        elif pattern == "fixed seasonality":
            k = rng.choice((2, 3, 4))
            A = rng.uniform(1.25, 1.9)
            q = rng.uniform(0.4, 0.7)
            phi = rng.uniform(0.0, 6.2832)
            vals = [
                A * math.sin(2.0 * math.pi * k * i / n + phi) + rng.gauss(0.0, q) for i in range(n)
            ]
            spec.update(
                {
                    "cycles_in_window": k,
                    "amplitude": round(A, 3),
                    "noise_sigma": round(q, 3),
                    "phase": round(phi, 3),
                }
            )
        elif pattern == "shifting seasonality":
            k = rng.choice((2, 3))
            a0, a1 = rng.uniform(0.35, 0.55), rng.uniform(1.7, 2.0)
            q = rng.uniform(0.4, 0.6)
            vals = []
            for i in range(n):
                amp = a0 + (a1 - a0) * i / max(1, n - 1)
                vals.append(amp * math.sin(2.0 * math.pi * k * i / n) + rng.gauss(0.0, q))
            spec.update(
                {
                    "cycles_in_window": k,
                    "amplitude_start": round(a0, 3),
                    "amplitude_end": round(a1, 3),
                    "noise_sigma": round(q, 3),
                }
            )
        else:
            r = (
                rng.uniform(1.8, 2.8)
                if pattern == "increased volatility"
                else rng.uniform(0.34, 0.55)
            )
            s2 = r
            half = n // 2
            c1 = 2.5 if r < 1 else 3.0
            c2 = 2.6 if r > 1 else 3.0
            h1 = [_clip(rng.gauss(0.0, 1.0), c1) for _ in range(half)]
            h2 = [_clip(rng.gauss(0.0, s2), c2) for _ in range(n - half)]
            h1 = [v - mean(h1) for v in h1]
            h2 = [v - mean(h2) for v in h2]
            vals = h1 + h2
            spec.update(
                {"first_half_sigma": 1.0, "second_half_sigma": round(s2, 3), "half_split": half}
            )
        info = analyze_segment(vals)
        if info["pattern"] == pattern and pattern_determinant(info)["holds"]:
            spec["family"] = family
            spec["measured_features"] = info["features"]
            return vals, spec
    return None, None
