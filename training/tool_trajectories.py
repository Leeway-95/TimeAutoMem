import json
import math
import os
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from timeautomem.perception.segmentation import pattern_segment_tool
from timeautomem.reasoning.intent import PATTERN_SEGMENT_SCHEMA, TOOL_SCHEMA
from training.synthetic_patterns import STANDARD_LENGTHS, STANDARD_PATTERNS

ROOT = Path(__file__).resolve().parents[1] / "local"
OUTPUT_DIR = ROOT / "training"
MAX_TRAJECTORIES = 5000


TOOL_SCHEMAS = {
    "pattern_segment": PATTERN_SEGMENT_SCHEMA,
    "intent_detection": TOOL_SCHEMA,
}


FUNC_CALL_BEGIN = "<|ToolCall|>"
FUNC_CALL_END = "<|ToolResult|>"


@dataclass
class DemoSample:
    pattern: str
    length: int
    series: List[float]
    seed: int


def _sample_series(pattern: str, n: int, seed: int) -> List[float]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    x = np.arange(n) / max(1, n - 1)

    if "Sudden Spike" in pattern:
        base = np.zeros(n)
        num = rng.randint(1, 3)
        for _ in range(num):
            c = rng.randint(n // 8, n - n // 8)
            w = max(2, n // 20)
            amp = rng.uniform(2.0, 4.0)
            for i in range(max(0, c - w), min(n, c + w + 1)):
                d = abs(i - c) / w
                base[i] += amp * math.exp(-d * d * 4)
        base += np_rng.normal(0, 0.05, n)
    elif "Level Shift" in pattern:
        sp = int(n * rng.uniform(0.3, 0.7))
        mag = rng.choice([-1, 1]) * rng.uniform(1.0, 2.5)
        base = np.zeros(n)
        base[sp:] = mag
        base[sp] += mag * rng.uniform(0.1, 0.9)  # transient overshoot before settling
        base += np_rng.normal(0, 0.05, n)
    elif "Upward Trend" in pattern:
        base = rng.uniform(1.5, 3.0) * x
        base += 0.05 * np.sin(2 * math.pi * rng.uniform(1, 4) * x)
        base += np_rng.normal(0, 0.04, n)
    elif "Downward Trend" in pattern:
        base = -1.0 * (rng.uniform(1.5, 3.0) * x)
        base += 0.05 * np.sin(2 * math.pi * rng.uniform(1, 4) * x)
        base += np_rng.normal(0, 0.04, n)
    elif "Fixed Seasonality" in pattern:
        cycles = rng.randint(3, 7)
        amp = rng.uniform(0.8, 1.8)
        phase = rng.uniform(0, 2 * math.pi)
        base = amp * np.sin(2 * math.pi * cycles * x + phase)
        base += np_rng.normal(0, 0.05, n)
    elif "Shifting Seasonality" in pattern:
        cycles_start = rng.uniform(1.5, 3.5)
        cycles_end = cycles_start * rng.uniform(1.5, 2.5)
        amp_start = rng.uniform(0.7, 1.5)
        amp_end = amp_start * rng.uniform(1.3, 2.2)
        phase = rng.uniform(0, 2 * math.pi)
        base = np.zeros(n)
        for i in range(n):
            ti = x[i]
            amp = amp_start + (amp_end - amp_start) * ti
            cyc = cycles_start + (cycles_end - cycles_start) * ti
            base[i] = amp * math.sin(2 * math.pi * cyc * ti + phase)
        base += np_rng.normal(0, 0.05, n)
    elif "Volatility" in pattern:
        phase = 2 * math.pi * (rng.uniform(3, 8) * x + rng.random())
        phase += np.cumsum(np_rng.normal(0, 0.055, n))
        base = np.sin(phase) * np.linspace(rng.uniform(0.32, 0.56), 1, n)
        base += np_rng.normal(0, 0.035, n)
        if "Decreased" in pattern:
            base = base[::-1]
    else:
        raise ValueError(f"Unknown synthesis family: {pattern}")

    scale = random.Random(f"scale:{seed}").uniform(1, 3.5)  # independent of family
    return np.round((base - base.min()) * scale / np.ptp(base), 3).tolist()


def build_demo_samples(seed: int = 42) -> List[DemoSample]:
    demos = []
    for offset in range(len(STANDARD_LENGTHS)):
        for i, pattern in enumerate(STANDARD_PATTERNS):
            n = STANDARD_LENGTHS[(i + offset) % len(STANDARD_LENGTHS)]
            s = seed + len(demos)
            demos.append(DemoSample(pattern, n, _sample_series(pattern, n, s), s))
    return demos


def _question(length: int, seed: int):
    rng = random.Random(f"question:{seed}")
    start, end = 0, length - 1
    if rng.randrange(3):
        start += rng.randint(0, length // 4)
        end -= rng.randint(0, length // 4)
    question = rng.choice(
        [
            f"What pattern dominates [{start}, {end}]?",
            f"Describe the pattern from positions {start} through {end}.",
            f"Identify the dominant pattern at points {start} to {end}.",
        ]
    )
    return question, start, end


def _compact(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _make_func_call(tool_name: str, parameters: Dict[str, Any]) -> str:
    payload = [{"name": tool_name, "parameters": parameters}]
    return f"{FUNC_CALL_BEGIN}{_compact(payload)}{FUNC_CALL_END}"


def build_tool_call_sft_conversation(demo: DemoSample) -> List[Dict[str, Any]]:
    question, start, end = _question(len(demo.series), demo.seed)
    text = (
        f"{question}\nUse intent_detection(question), then pattern_segment(range). "
        "Report the pattern and endpoint values. Indices are zero-based and inclusive.\n"
        f"Length: {len(demo.series)}\nSeries: {_compact(demo.series)}"
    )
    if not 0 <= start <= end < len(demo.series):
        raise ValueError(f"Expected a valid range: {question}")
    observation = {
        "range": [start, end],
        "pattern": "none",
    }
    params = {"range": observation["range"]}
    result = pattern_segment_tool(demo.series, params)
    answer = (
        f"Pattern: {result['pattern']}\n"
        f"Caption: [{start}, {end}] starts at {demo.series[start]} and ends at {demo.series[end]}."
    )
    return [
        {
            "role": "system",
            "content": (
                f"Available tools: {_compact(list(TOOL_SCHEMAS.values()))}\n"
                "Use intent_detection, then pattern_segment on the returned inclusive range. "
                "After both tool results, report the final pattern type and temporal caption."
            ),
        },
        {"role": "user", "content": [{"type": "text", "text": text}]},
        {
            "role": "assistant",
            "content": _make_func_call("intent_detection", {"question": question}),
        },
        {"role": "tool", "name": "intent_detection", "content": _compact(observation)},
        {"role": "assistant", "content": _make_func_call("pattern_segment", params)},
        {"role": "tool", "name": "pattern_segment", "content": _compact(result)},
        {"role": "assistant", "content": answer},
    ]


def build_tool_call_training_dataset(
    output_dir: str = str(OUTPUT_DIR),
    target_total: int = MAX_TRAJECTORIES,
    seed: int = 42,
) -> str:
    if not 1 <= target_total <= MAX_TRAJECTORIES:
        raise ValueError(f"target_total must be between 1 and {MAX_TRAJECTORIES}")
    os.makedirs(output_dir, exist_ok=True)
    block_size = len(STANDARD_PATTERNS) * len(STANDARD_LENGTHS)
    schema_path = os.path.join(output_dir, "tool_schemas.json")
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(list(TOOL_SCHEMAS.values()), f, ensure_ascii=False, indent=2)

    train_jsonl_path = os.path.join(output_dir, "qwentvl_toolcall_sft.jsonl")
    counts = Counter()
    seen = set()
    with open(train_jsonl_path, "w", encoding="utf-8") as fo:
        for offset in range(0, target_total, block_size):
            block = build_demo_samples(seed + offset)
            for demo in block[: target_total - offset]:
                key = _compact(demo.series)
                if key in seen:
                    raise ValueError(f"Duplicate quantized series at seed {demo.seed}")
                seen.add(key)
                conv = build_tool_call_sft_conversation(demo)
                counts[json.loads(conv[-2]["content"])["pattern"]] += 1
                fo.write(_compact({"conversations": conv}) + "\n")
    print(f"{len(seen)} distinct series; pattern_segment counts: {dict(counts)}")

    return train_jsonl_path


if __name__ == "__main__":
    print(f"Tool-call SFT dataset: {build_tool_call_training_dataset()}")
