"""Extract a representative STREAMTSQA sample with long-history questions."""

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "local" / "datasets" / "STREAMTSQA-109K"
OUT = ROOT / "dataset"
CHUNK = 256
PATTERNS = [
    "sudden spike outlier",
    "level shift outlier",
    "upward trend",
    "downward trend",
    "fixed seasonality",
    "shifting seasonality",
    "increased volatility",
    "decreased volatility",
]
WEAK_SUFFIXES = {"pattern", "gate", "control", "failure", "neg"}
STREAM_ORDER = [
    "understanding-tsqa",
    "reasoning-aiops-aiops",
    "reasoning-nab-aiops",
    "reasoning-nab-ads",
    "reasoning-nab-database",
    "reasoning-oracle-database",
    "reasoning-nab-social",
    "reasoning-nab-traffic",
    "reasoning-mcq2-usage",
    "reasoning-weatherqa-weather_station",
    "prediction-derived-aiops",
    "prediction-derived-tsqa",
]


def load_jsonl(path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def window(item, role):
    chain = item.get("evidence_chain") or []
    return next((row for row in chain if row.get("role") == role), None)


def question_text(item):
    text = item["question"].strip()
    options = item.get("options") or []
    if options:
        text = text + "\n" + "\n".join(options)
    return text


def memory_rank(item):
    current = window(item, "current")
    question = item["question"]
    suffix = item["qa_id"].rsplit("-", 1)[-1]
    current_only = "ONLY the signal in current window" in question
    cites_history = any(
        phrase in question
        for phrase in ("historical window", "historical evidence", "long-term reference window")
    )
    return (
        0 if item.get("requires_history") else 1,
        0 if not current_only else 1,
        0 if cites_history else 1,
        0 if suffix == "single_choice" else 1,
        0 if item["answer_format"] == "single_choice" else 1,
        0 if item.get("event_flag") == 1 else 1,
        -int(item.get("history_span") or 0),
        int(current["end"]),
        item["qa_id"],
    )


def pick_best(candidates):
    return sorted(candidates, key=memory_rank)[0]


def select_stream_items(stream_id, items):
    rows = [
        item
        for item in items
        if item["stream_id"] == stream_id
        and window(item, "current")
        and item["qa_id"].rsplit("-", 1)[-1] not in WEAK_SUFFIXES
    ]
    chosen = []
    used = set()

    if stream_id == "understanding-tsqa":
        by_pattern = defaultdict(list)
        for item in rows:
            by_pattern[window(item, "current").get("pattern")].append(item)
        for pattern in PATTERNS:
            if by_pattern[pattern]:
                item = pick_best(by_pattern[pattern])
                chosen.append(item)
                used.add(item["qa_id"])
        return chosen

    ranked = sorted(rows, key=memory_rank)
    stream_end = max(window(item, "current")["end"] for item in rows)
    if stream_end >= 100000:
        # Keep the highest-span questions; later patterns on this stream add little history.
        seen_windows = set()
        for item in ranked:
            current = window(item, "current")
            key = (current["start"], current["end"])
            if item["qa_id"] in used or key in seen_windows:
                continue
            chosen.append(item)
            used.add(item["qa_id"])
            seen_windows.add(key)
            if len(chosen) >= 2:
                break
        return chosen

    by_pattern = defaultdict(list)
    for item in rows:
        by_pattern[window(item, "current").get("pattern")].append(item)
    for pattern, group in sorted(by_pattern.items(), key=lambda pair: pair[0] or ""):
        item = pick_best(group)
        chosen.append(item)
        used.add(item["qa_id"])

    remaining = [item for item in rows if item["qa_id"] not in used]
    if remaining and len(chosen) < 2:
        chosen.append(pick_best(remaining))
    return chosen


def emit_stream(stream_id, series, items, case_start):
    selected = sorted(items, key=lambda item: (window(item, "current")["end"], item["qa_id"]))
    last_end = window(selected[-1], "current")["end"]
    prefix = [round(float(v), 6) for v in series[: last_end + 1]]
    events = []
    answers = []
    cursor = 0
    case_id = case_start
    for item in selected:
        end = window(item, "current")["end"]
        need = end + 1
        while cursor < need:
            stop = min(cursor + CHUNK, need)
            events.append(
                {
                    "stream": stream_id,
                    "dataset": item["dataset"],
                    "start": cursor,
                    "values": prefix[cursor:stop],
                }
            )
            cursor = stop
        events.append(
            {
                "stream": stream_id,
                "dataset": item["dataset"],
                "start": cursor,
                "question": question_text(item),
            }
        )
        current = window(item, "current")
        historical = window(item, "historical")
        proximal = window(item, "proximal")
        answers.append(
            {
                "case_id": f"{case_id:02d}",
                "qa_id": item["qa_id"],
                "stream": stream_id,
                "task": item["task"],
                "domain": item["domain"],
                "dataset": item["dataset"],
                "pattern": current.get("pattern"),
                "answer_format": item["answer_format"],
                "question": item["question"],
                "options": item.get("options") or [],
                "answer": item["answer"],
                "answer_value": item.get("answer_value"),
                "requires_history": bool(item.get("requires_history")),
                "history_span": item.get("history_span"),
                "window": [current["start"], current["end"]],
                "historical_window": [historical["start"], historical["end"]] if historical else None,
                "proximal_window": [proximal["start"], proximal["end"]] if proximal else None,
                "prefix_length": cursor,
            }
        )
        case_id += 1
    return events, answers, case_id


def main():
    if not SOURCE.exists():
        raise RuntimeError(f"Missing rebuilt collection: {SOURCE}")
    streams = {
        row["id"]: row["series"]
        for row in load_jsonl(SOURCE / "streams.jsonl")
        if row.get("series")
    }
    items = [row for row in load_jsonl(SOURCE / "items.jsonl") if row["stream_id"] in streams]
    missing = [stream_id for stream_id in STREAM_ORDER if stream_id not in streams]
    if missing:
        raise RuntimeError(f"Missing core streams: {missing}")

    OUT.mkdir(parents=True, exist_ok=True)
    events = []
    answers = []
    case_id = 1
    for stream_id in STREAM_ORDER:
        chosen = select_stream_items(stream_id, items)
        if not chosen:
            raise RuntimeError(f"No representative items for {stream_id}")
        stream_events, stream_answers, case_id = emit_stream(
            stream_id, streams[stream_id], chosen, case_id
        )
        events.extend(stream_events)
        answers.extend(stream_answers)

    if len(answers) < 24:
        raise RuntimeError(f"Expected a representative sample, found {len(answers)} items")

    events_path = OUT / "events.jsonl"
    with events_path.open("w", encoding="utf-8") as fh:
        for row in events:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    memory_events = OUT / "memory_events.jsonl"
    memory_events.write_text(
        json.dumps(
            {
                "stream": "patterns",
                "dataset": "STREAMTSQA",
                "start": 1156,
                "question": "Which temporal patterns are stored in the loaded memory?",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    spans = [row["history_span"] for row in answers if row["history_span"] is not None]
    print(f"wrote {len(answers)} cases, {len(events)} events -> {OUT}")
    print("tasks", sorted({row["task"] for row in answers}))
    print("patterns", sorted({row["pattern"] for row in answers if row["pattern"]}))
    print("domains", sorted({row["domain"] for row in answers}))
    print(
        "history_span",
        {
            "min": min(spans),
            "median": sorted(spans)[len(spans) // 2],
            "max": max(spans),
        },
    )
    print("events bytes", events_path.stat().st_size)


if __name__ == "__main__":
    main()
