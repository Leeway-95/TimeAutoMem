"""Write the paper evaluation files understanding.jsonl, reasoning.jsonl, and prediction.jsonl."""

from __future__ import annotations

import ast
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_RAW = ROOT / "local" / "raw_data"
DATASET = ROOT / "dataset"
TIMECAP_DIR = Path(os.environ.get("TIME_AUTOMEM_TIMECAP_DIR", LOCAL_RAW))

csv.field_size_limit(sys.maxsize)

REDISTRIBUTABLE_SOURCES = [
    ("AIOps", "AIOps.csv"),
    ("NAB", "NAB.csv"),
    ("Oracle", "Oracle.csv"),
    ("WeatherQA", "WeatherQA.csv"),
    ("MCQ2", "MCQ2.csv"),
]
TIMECAP_SOURCES = [
    "Weather_ny",
    "Weather_sf",
    "Weather_hs",
    "Finance_sp500",
    "Finance_nikkei",
    "Healthcare_mortality",
    "Healthcare_positive",
]
UNDERSTANDING_PATTERNS = [
    "sudden spike outlier",
    "level shift outlier",
    "upward trend",
    "downward trend",
    "fixed seasonality",
    "shifting seasonality",
    "increased volatility",
    "decreased volatility",
]
UNDERSTANDING_LENGTHS = [64, 128, 256, 512]
UNDERSTANDING_PER_CELL = 375  # 8 * 4 * 375 = 12,000
EVAL_SEED = 20270101
CHATTS_SUBTYPE_MAP = {
    "volatility": "inductive",
    "seasonal": "inductive",
    "trend": "inductive",
    "outlier": "inductive",
    "local-inductive": "inductive",
    "local-cluster-inductive": "inductive",
    "local-correlation-inductive": "inductive",
    "shape-cluster-inductive": "inductive",
    "shape-correlation-inductive": "inductive",
    "deductive": "deductive",
    "causal": "causal",
}


def load_csv(path):
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def parse_series(raw):
    if isinstance(raw, list):
        if raw and isinstance(raw[0], list):
            return raw
        return [float(x) for x in raw]
    text = str(raw or "").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = ast.literal_eval(text)
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], list):
        return parsed
    return [float(x) for x in parsed]


def parse_task_list(raw):
    text = str(raw or "").strip()
    if text.startswith("["):
        try:
            value = ast.literal_eval(text)
            if isinstance(value, list):
                return [str(x) for x in value]
        except (SyntaxError, ValueError):
            pass
    return [text] if text else []


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def source_csv(folder, filename):
    local = LOCAL_RAW / folder / filename
    if local.exists():
        return local
    local_flat = LOCAL_RAW / filename
    if local_flat.exists():
        return local_flat
    return local


def locate_sources():
    found = []
    missing = []
    for folder, filename in REDISTRIBUTABLE_SOURCES:
        src = source_csv(folder, filename)
        if src.exists():
            found.append(str(src.relative_to(ROOT)))
        else:
            missing.append(str(src))
    return found, missing


def load_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def dedupe(rows):
    seen_ids = set()
    seen_content = set()
    kept = []
    for row in rows:
        row = dict(row)
        row.pop("split", None)
        qa_id = row.get("qa_id")
        content = (
            row.get("scenario"),
            row.get("question"),
            str(row.get("answer")),
            json.dumps(row.get("series"), separators=(",", ":")),
            json.dumps(row.get("window"), separators=(",", ":")),
            row.get("index"),
        )
        if qa_id in seen_ids or content in seen_content:
            continue
        seen_ids.add(qa_id)
        seen_content.add(content)
        kept.append(row)
    return kept


def understanding_eval():
    sys.path.insert(0, str(ROOT))
    from training.synthetic_patterns import generate_pattern_series

    pattern_names = {
        "sudden spike outlier": "Sudden Spike Outlier",
        "level shift outlier": "Level Shift Outlier",
        "upward trend": "Upward Trend",
        "downward trend": "Downward Trend",
        "fixed seasonality": "Fixed Seasonality",
        "shifting seasonality": "Shifting Seasonality",
        "increased volatility": "Increased Volatility",
        "decreased volatility": "Decreased Volatility",
    }
    rows = []
    idx = 0
    for pi, pattern in enumerate(UNDERSTANDING_PATTERNS):
        for li, length in enumerate(UNDERSTANDING_LENGTHS):
            for si in range(UNDERSTANDING_PER_CELL):
                seed = EVAL_SEED + pi * 10000 + li * 1000 + si
                series, _ = generate_pattern_series(pattern_names[pattern], length, seed=seed)
                rows.append(
                    {
                        "qa_id": f"eval-understanding-{idx:05d}",
                        "task": "understanding",
                        "dataset": "STREAMTSQA-understanding",
                        "scenario": "STREAMTSQA",
                        "pattern": pattern,
                        "primary_pattern": pattern.split()[-1] if " " in pattern else pattern,
                        "length": length,
                        "seed": seed,
                        "series": [round(float(x), 6) for x in series],
                        "question": (
                            "Identify the dominant primary-pattern type and the specific "
                            f"sub-pattern type of this length-{length} segment."
                        ),
                        "answer": pattern,
                        "answer_format": "pattern",
                        "source": "paper understanding protocol: 8 patterns x 4 lengths x 375",
                    }
                )
                idx += 1
    return rows


def split_numbered(text):
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    numbered = []
    for line in lines:
        if len(line) > 2 and line[0].isdigit() and line[1] in ".)":
            numbered.append(line[2:].strip())
        elif numbered:
            numbered[-1] = numbered[-1] + " " + line
        else:
            numbered.append(line)
    return numbered or [str(text or "").strip()]


def split_questions(text, n):
    numbered = split_numbered(text)
    if len(numbered) >= n:
        return numbered[:n]
    if n == 1:
        return [str(text or "").strip()]
    return numbered + [str(text or "").strip()] * (n - len(numbered))


def reasoning_eval():
    rows = []
    source_map = [
        ("AIOps", "reasoning"),
        ("NAB", "reasoning"),
        ("Oracle", "reasoning"),
        ("WeatherQA", "reasoning"),
    ]
    for dataset, task in source_map:
        path = source_csv(dataset, f"{dataset}.csv")
        if not path.exists():
            continue
        for i, row in enumerate(load_csv(path)):
            tasks = parse_task_list(row["Task"])
            answers = split_numbered(row["Answer"])
            questions = split_questions(row["Question"], max(len(tasks), 1))
            series = parse_series(row["Series"])
            n = max(len(tasks), 1)
            for j in range(n):
                raw_subtype = tasks[j] if j < len(tasks) else tasks[-1]
                gold = answers[j] if j < len(answers) else row["Answer"]
                question = questions[j] if j < len(questions) else row["Question"]
                rows.append(
                    {
                        "qa_id": f"eval-reasoning-{dataset.lower()}-{i:04d}-{j}",
                        "task": task,
                        "subtype": CHATTS_SUBTYPE_MAP.get(raw_subtype, raw_subtype),
                        "raw_subtype": raw_subtype,
                        "dataset": dataset,
                        "scenario": dataset,
                        "series": series,
                        "question": question,
                        "answer": gold,
                        "answer_format": "text",
                        "source_record": i,
                        "source": dataset,
                    }
                )
    mcq_path = source_csv("MCQ2", "MCQ2.csv")
    if mcq_path.exists():
        letters = "ABCD"
        for i, row in enumerate(load_csv(mcq_path)):
            options = parse_task_list(row["Answer"])
            label = str(row.get("Label") or "").strip()
            try:
                choice = letters[int(label)]
            except (ValueError, IndexError):
                choice = label
            rows.append(
                {
                    "qa_id": f"eval-mcq2-{i:04d}",
                    "task": "reasoning",
                    "subtype": "comparison",
                    "dataset": "MCQ2",
                    "scenario": "MCQ2",
                    "series": parse_series(row["Series"]),
                    "question": row["Question"],
                    "options": options,
                    "answer": choice,
                    "label": label,
                    "answer_format": "multiple_choice",
                    "source": "MCQ2",
                }
            )
    return rows


def split_bounds(n_samples):
    train = int(n_samples * 0.6)
    valid = int(n_samples * 0.2)
    return train + valid


def finance_label(closes, index, target_col_values):
    current = target_col_values[index]
    nxt = target_col_values[index + 1]
    change = (nxt - current) / max(abs(current), 1e-9)
    if change > 0.01:
        return "increased", 2
    if change < -0.01:
        return "decreased", 0
    return "neutral", 1


def healthcare_label(values, index):
    if index < 52:
        trailing = sum(values[:index]) / max(index, 1)
    else:
        trailing = sum(values[index - 52 : index]) / 52
    flag = 1 if values[index] > trailing else 0
    label = "exceeded the average" if flag else "did not exceed the average"
    return label, flag


def timecap_csv(name):
    candidates = [
        TIMECAP_DIR / name / f"{name}.csv",
        TIMECAP_DIR / f"{name}.csv",
        LOCAL_RAW / name / f"{name}.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def prediction_eval():
    reconstruction = []
    for name in TIMECAP_SOURCES:
        path = timecap_csv(name)
        if path is None:
            continue
        rows = load_csv(path)
        if name.startswith("Weather_"):
            window, horizon, step = 24, 24, 24
            starts = list(range(0, len(rows) - window - horizon + 1, step))
            test_starts = starts[split_bounds(len(starts)) :]
            labeled = {
                i: str(row.get("label") or "").strip()
                for i, row in enumerate(rows)
                if str(row.get("label") or "").strip()
            }
            for sample_id, start in enumerate(test_starts):
                index = start + window - 1
                label = labeled.get(index) or labeled.get(start + window)
                reconstruction.append(
                    {
                        "qa_id": f"eval-prediction-{name.lower()}-{sample_id:04d}",
                        "task": "prediction",
                        "dataset": name,
                        "scenario": name,
                        "source": "TimeCAP",
                        "source_repo": "https://github.com/geon0325/TimeCAP",
                        "index": index,
                        "window": [start, start + window - 1],
                        "horizon": [start + window, start + window + horizon - 1],
                        "answer": label or "",
                        "answer_value": None
                        if not label
                        else (1 if label.lower() in {"rained", "rain", "1", "true"} else 0),
                        "answer_format": "event",
                        "label_available": bool(label),
                        "withheld_trace": True,
                        "question": (
                            f"Given the last 24 hours of {name}, predict whether it will rain "
                            "in the next 24 hours. Answer rained or not rained."
                        ),
                    }
                )
            continue
        if name.startswith("Finance_"):
            channel = "var_1" if name == "Finance_sp500" else "var_3"
            closes = [float(row[channel]) for row in rows]
            starts = list(range(0, len(rows) - 20))
            test_ids = list(range(split_bounds(len(starts)), len(starts)))
            for sample_id, start in enumerate(starts):
                if sample_id < split_bounds(len(starts)):
                    continue
                index = start + 19
                label, value = finance_label(closes, index, closes)
                reconstruction.append(
                    {
                        "qa_id": f"eval-prediction-{name.lower()}-{sample_id:04d}",
                        "task": "prediction",
                        "dataset": name,
                        "scenario": name,
                        "source": "TimeCAP",
                        "source_repo": "https://github.com/geon0325/TimeCAP",
                        "index": index,
                        "window": [start, index],
                        "answer": label,
                        "answer_value": value,
                        "answer_format": "class",
                        "label_available": True,
                        "withheld_trace": True,
                        "question": (
                            f"Given the last 20 market days of {name}, predict whether the next-day "
                            "price will decrease by more than 1%, increase by more than 1%, or stay "
                            "neutral. Answer decreased, increased, or neutral."
                        ),
                    }
                )
            continue
        channel = "var_4" if name == "Healthcare_mortality" else "var_6"
        values = [float(row[channel]) for row in rows]
        starts = list(range(0, len(rows) - 20))
        for sample_id, start in enumerate(starts):
            if sample_id < split_bounds(len(starts)):
                continue
            index = start + 20
            if index >= len(values):
                continue
            label, flag = healthcare_label(values, index)
            reconstruction.append(
                {
                    "qa_id": f"eval-prediction-{name.lower()}-{sample_id:04d}",
                    "task": "prediction",
                    "dataset": name,
                    "scenario": name,
                    "source": "TimeCAP",
                    "source_repo": "https://github.com/geon0325/TimeCAP",
                    "index": index,
                    "window": [start, start + 19],
                    "answer": label,
                    "answer_value": flag,
                    "answer_format": "event",
                    "label_available": True,
                    "withheld_trace": True,
                    "question": (
                        f"Given the recent history of {name}, predict whether the coming week "
                        "exceeds its trailing 52-week mean. Answer exceeded the average or "
                        "did not exceed the average."
                    ),
                }
            )
    if reconstruction:
        return reconstruction
    path = DATASET / "prediction.jsonl"
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(row)
    return rows


def main():
    DATASET.mkdir(parents=True, exist_ok=True)
    found, missing = locate_sources()
    understanding = understanding_eval()
    reasoning = reasoning_eval()
    prediction = prediction_eval()
    if not reasoning:
        reasoning = load_jsonl(DATASET / "reasoning.jsonl")
    if not prediction:
        prediction = load_jsonl(DATASET / "prediction.jsonl")
    understanding = dedupe(understanding)
    reasoning = dedupe(reasoning)
    prediction = dedupe(prediction)

    counts = {
        "understanding": write_jsonl(DATASET / "understanding.jsonl", understanding),
        "reasoning": write_jsonl(DATASET / "reasoning.jsonl", reasoning),
        "prediction": write_jsonl(DATASET / "prediction.jsonl", prediction),
    }
    reasoning_by_source = Counter(row["scenario"] for row in reasoning)
    prediction_by_source = Counter(row["scenario"] for row in prediction)
    weather_labeled = sum(
        1
        for row in prediction
        if str(row.get("dataset", "")).startswith("Weather_") and row.get("label_available")
    )
    chatts = sum(1 for row in reasoning if row.get("scenario") != "MCQ2")
    mcq2 = sum(1 for row in reasoning if row.get("scenario") == "MCQ2")
    manifest = {
        "name": "STREAMTSQA-eval",
        "paper_protocol": {
            "understanding": 12000,
            "reasoning_chatts": 489,
            "reasoning_mcq2": 100,
            "prediction_timecap_series": 7,
        },
        "released": counts,
        "reasoning_by_source": dict(reasoning_by_source),
        "prediction_by_source": dict(prediction_by_source),
        "sources_found": found,
        "sources_missing": missing,
        "withheld_timecap_series": TIMECAP_SOURCES,
        "notes": [
            "understanding.jsonl, reasoning.jsonl, and prediction.jsonl are the paper evaluation sets.",
            "Each row records its scenario. Scenario tables are expanded into the matching task file.",
            "The 43-case file events.jsonl remains a runnable demonstration sample, not the paper evaluation subset.",
            f"reasoning.jsonl contains {chatts} ChatTS subquestions and {mcq2} MCQ2 questions. The paper reports 489 ChatTS QA pairs.",
            "TimeCAP traces are withheld. Finance and healthcare labels follow the paper protocol. Weather rain labels live in the official TimeCAP release and are not reconstructed from the local CSVs.",
            f"Weather prediction rows with local labels: {weather_labeled}.",
        ],
    }
    print(json.dumps(manifest, indent=2))
    if counts["understanding"] != 12000:
        raise SystemExit(f"expected 12000 understanding items, got {counts['understanding']}")
    if counts["reasoning"] == 0:
        raise SystemExit(f"missing reasoning sources: {missing}")
    if counts["prediction"] == 0:
        raise SystemExit("missing prediction rows; provide TimeCAP CSVs or keep dataset/prediction.jsonl")


if __name__ == "__main__":
    main()
