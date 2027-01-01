import ast
import json
import math
import os
import random
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from timeautomem.plots import plot_time_series

STANDARD_PATTERNS = [
    "Sudden Spike Outlier",
    "Level Shift Outlier",
    "Upward Trend",
    "Downward Trend",
    "Fixed Seasonality",
    "Shifting Seasonality",
    "Increased Volatility",
    "Decreased Volatility",
]

STANDARD_LENGTHS = [64, 128, 256, 512]


@dataclass
class PatternStats:
    amplitude: float
    duration: float
    frequency: float
    phase: float


def _noise(n: int, level: float = 0.05, rng: random.Random = None) -> np.ndarray:
    rng = rng or random.Random(42)
    return np.array([rng.gauss(0, level) for _ in range(n)], dtype=np.float64)


def generate_sudden_spike(n: int, stats: PatternStats, rng: random.Random) -> np.ndarray:
    base = np.zeros(n) + _noise(n, 0.03, rng)
    num_spikes = rng.randint(1, 3)
    for _ in range(num_spikes):
        center = rng.randint(n // 8, n - n // 8)
        width = max(2, int(n * stats.duration * 0.05))
        amp = stats.amplitude
        for i in range(max(0, center - width), min(n, center + width + 1)):
            dist = abs(i - center) / width
            base[i] += amp * math.exp(-dist * dist * 4)
    return base


def generate_level_shift(n: int, stats: PatternStats, rng: random.Random) -> np.ndarray:
    shift_point = int(n * (0.3 + stats.duration * 0.4))
    shift_magnitude = stats.amplitude
    base = np.zeros(n)
    base[shift_point:] = shift_magnitude
    return base + _noise(n, 0.04, rng)


def generate_upward_trend(n: int, stats: PatternStats, rng: random.Random) -> np.ndarray:
    x = np.arange(n) / (n - 1)
    slope = stats.amplitude
    linear = slope * x
    wave = 0.05 * slope * np.sin(2 * math.pi * stats.frequency * x + stats.phase)
    return linear + wave + _noise(n, 0.03 * abs(slope) + 0.02, rng)


def generate_downward_trend(n: int, stats: PatternStats, rng: random.Random) -> np.ndarray:
    return -1.0 * generate_upward_trend(n, stats, rng)


def generate_fixed_seasonality(n: int, stats: PatternStats, rng: random.Random) -> np.ndarray:
    x = np.arange(n) / (n - 1)
    cycles = max(2, int(stats.frequency * 8))
    phase = stats.phase * 2 * math.pi
    amp = stats.amplitude
    s = amp * np.sin(2 * math.pi * cycles * x + phase)
    return s + _noise(n, 0.04 * abs(amp) + 0.02, rng)


def generate_shifting_seasonality(n: int, stats: PatternStats, rng: random.Random) -> np.ndarray:
    x = np.arange(n) / (n - 1)
    amp_start = stats.amplitude
    amp_end = stats.amplitude * (0.4 + stats.duration * 0.8)
    amp_t = amp_start + (amp_end - amp_start) * x
    freq_start = max(1.5, stats.frequency * 3)
    freq_end = freq_start * (0.5 + stats.duration)
    freq_t = freq_start + (freq_end - freq_start) * x
    phase = stats.phase * 2 * math.pi
    s = np.zeros(n)
    for i in range(n):
        s[i] = amp_t[i] * math.sin(2 * math.pi * freq_t[i] * x[i] + phase)
    return s + _noise(n, 0.04 * abs(stats.amplitude) + 0.02, rng)


def generate_increased_volatility(n: int, stats: PatternStats, rng: random.Random) -> np.ndarray:
    split = int(n * (0.35 + stats.duration * 0.3))
    sigma_before = 0.05
    sigma_after = stats.amplitude
    out = np.zeros(n)
    for i in range(n):
        if i < split:
            out[i] = rng.gauss(0, sigma_before)
        else:
            ratio = (i - split) / max(1, n - split)
            s = sigma_before + (sigma_after - sigma_before) * min(1.0, ratio * 2)
            out[i] = rng.gauss(0, s)
    return out


def generate_decreased_volatility(n: int, stats: PatternStats, rng: random.Random) -> np.ndarray:
    split = int(n * (0.35 + stats.duration * 0.3))
    sigma_before = stats.amplitude
    sigma_after = 0.05
    out = np.zeros(n)
    for i in range(n):
        if i < split:
            out[i] = rng.gauss(0, sigma_before)
        else:
            ratio = (i - split) / max(1, n - split)
            s = sigma_before + (sigma_after - sigma_before) * min(1.0, ratio * 2)
            out[i] = rng.gauss(0, s)
    return out


GENERATOR_MAP = {
    "Sudden Spike Outlier": generate_sudden_spike,
    "Level Shift Outlier": generate_level_shift,
    "Upward Trend": generate_upward_trend,
    "Downward Trend": generate_downward_trend,
    "Fixed Seasonality": generate_fixed_seasonality,
    "Shifting Seasonality": generate_shifting_seasonality,
    "Increased Volatility": generate_increased_volatility,
    "Decreased Volatility": generate_decreased_volatility,
}


def sample_pattern_stats(pattern: str, length: int, rng: random.Random) -> PatternStats:
    if "Spike" in pattern:
        amp = rng.uniform(2.0, 5.0)
        dur = rng.uniform(0.3, 0.9)
        freq = rng.uniform(0.5, 2.0)
        phase = rng.uniform(0.0, 1.0)
    elif "Level Shift" in pattern:
        amp = rng.choice([-1, 1]) * rng.uniform(1.0, 3.5)
        dur = rng.uniform(0.2, 0.7)
        freq = 0.0
        phase = 0.0
    elif "Trend" in pattern:
        amp = rng.uniform(1.5, 4.0)
        dur = 1.0
        freq = rng.uniform(0.2, 1.5)
        phase = rng.uniform(0.0, 1.0)
    elif "Fixed Seasonality" in pattern:
        amp = rng.uniform(0.8, 2.5)
        dur = 1.0
        freq = rng.uniform(0.3, 1.5)
        phase = rng.uniform(0.0, 1.0)
    elif "Shifting Seasonality" in pattern:
        amp = rng.uniform(0.8, 2.5)
        dur = rng.uniform(0.5, 1.5)
        freq = rng.uniform(0.3, 1.0)
        phase = rng.uniform(0.0, 1.0)
    elif "Increased Volatility" in pattern:
        amp = rng.uniform(0.4, 1.2)
        dur = rng.uniform(0.2, 0.8)
        freq = 0.0
        phase = 0.0
    elif "Decreased Volatility" in pattern:
        amp = rng.uniform(0.4, 1.2)
        dur = rng.uniform(0.2, 0.8)
        freq = 0.0
        phase = 0.0
    else:
        amp = rng.uniform(0.5, 2.0)
        dur = rng.uniform(0.3, 0.9)
        freq = rng.uniform(0.2, 1.0)
        phase = rng.uniform(0.0, 1.0)
    return PatternStats(amplitude=amp, duration=dur, frequency=freq, phase=phase)


def generate_pattern_series(
    pattern: str,
    length: int,
    seed: int = 42,
    normalize: bool = True,
) -> Tuple[List[float], PatternStats]:
    rng = random.Random(seed)
    stats = sample_pattern_stats(pattern, length, rng)
    gen_fn = GENERATOR_MAP[pattern]
    arr = gen_fn(length, stats, rng)

    if normalize:
        arr_min, arr_max = float(arr.min()), float(arr.max())
        if arr_max - arr_min > 1e-9:
            arr = (arr - arr_min) / (arr_max - arr_min)
        else:
            arr = np.ones_like(arr) * 0.5

    return [float(x) for x in arr], stats


def build_training_dataset(
    output_dir: str,
    samples_per_pattern_per_length: int = 625,
    seed: int = 42,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for pi, pattern in enumerate(STANDARD_PATTERNS):
        for li, length in enumerate(STANDARD_LENGTHS):
            for si in range(samples_per_pattern_per_length):
                s = seed + pi * 10000 + li * 1000 + si
                series, stats = generate_pattern_series(pattern, length, seed=s)
                task = "UNDERSTANDING"
                question = (
                    f"Identify the dominant temporal pattern in the given time series "
                    f"(length={length}) and describe its statistical properties."
                )
                answer = (
                    f"The dominant temporal pattern is **{pattern}**. "
                    f"Key statistics: amplitude={stats.amplitude:.3f}, "
                    f"duration={stats.duration:.3f}, frequency={stats.frequency:.3f}, "
                    f"phase={stats.phase:.3f}."
                )
                rows.append(
                    {
                        "Task": task,
                        "Size": length,
                        "Question": question,
                        "Answer": answer,
                        "Label": pattern,
                        "Series": json.dumps(series),
                        "Amplitude": f"{stats.amplitude:.4f}",
                        "Duration": f"{stats.duration:.4f}",
                        "Frequency": f"{stats.frequency:.4f}",
                        "Phase": f"{stats.phase:.4f}",
                    }
                )

    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "TSQA_synthetic.csv")
    df.to_csv(csv_path, index=False)
    return csv_path


def _safe_parse_series(series_data: Any) -> List[float]:
    if isinstance(series_data, (list, np.ndarray)):
        return [float(x) for x in series_data]
    if isinstance(series_data, str):
        s = series_data.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
        except Exception:
            try:
                parsed = ast.literal_eval(s)
            except Exception:
                return []
        return _safe_parse_series(parsed)
    return []


def render_synthetic_to_images(
    synthetic_csv: str,
    output_root: str,
    samples_per_pattern: Optional[int] = None,
) -> str:
    os.makedirs(output_root, exist_ok=True)
    df = pd.read_csv(synthetic_csv)
    if samples_per_pattern is not None:
        df = df.groupby("Label", group_keys=False).head(samples_per_pattern).reset_index(drop=True)

    manifest = []
    for idx, row in df.iterrows():
        label = str(row.get("Label", "Unknown"))
        label_slug = label.replace(" ", "_").replace("/", "_")
        label_dir = os.path.join(output_root, f"pattern_{label_slug}")
        os.makedirs(label_dir, exist_ok=True)

        series = _safe_parse_series(row.get("Series", []))
        if not series:
            continue
        length = int(row.get("Size", len(series)))
        fname = f"{label_slug}_len{length}_{idx:06d}.png"
        fpath = os.path.join(label_dir, fname)
        plot_time_series(series, fpath)
        manifest.append(
            {
                "id": f"synthetic_{idx:06d}",
                "image": os.path.abspath(fpath),
                "frequency": float(row["Frequency"]),
                "label": label,
                "series_length": length,
                "amplitude": float(row.get("Amplitude", 0.0)) if "Amplitude" in row else 0.0,
            }
        )

    manifest_path = os.path.join(output_root, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest_path


if __name__ == "__main__":
    path = build_training_dataset("local/training")
    print(render_synthetic_to_images(path, "local/training/plots"))
