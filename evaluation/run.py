"""Run TimeAutoMem or a baseline on a paper evaluation file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.baselines import build_backend, format_prompt
from evaluation.score import load_jsonl


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD = {
    "understanding": ROOT / "dataset" / "understanding.jsonl",
    "reasoning": ROOT / "dataset" / "reasoning.jsonl",
    "prediction": ROOT / "dataset" / "prediction.jsonl",
}


def series_of(item):
    if "series" in item:
        return item["series"]
    return []


def run_timeautomem(item, checkpoint, window):
    from timeautomem.pipeline import load_reader, process_event

    reader = load_reader(checkpoint)
    series = series_of(item)
    stream = item["qa_id"]
    state = None
    values = series if not (series and isinstance(series[0], list)) else series
    if isinstance(values, list) and values and not isinstance(values[0], list):
        for start in range(0, len(values), window):
            chunk = values[start : start + window]
            state, _ = process_event(
                {"stream": stream, "dataset": item.get("dataset", "eval"), "start": start, "values": chunk},
                state,
                reader=reader,
                window=window,
                k=100,
            )
        state, result = process_event(
            {
                "stream": stream,
                "dataset": item.get("dataset", "eval"),
                "start": len(values),
                "question": item["question"],
            },
            state,
            reader=reader,
            window=window,
            k=100,
        )
        return result.get("answer", ""), result
    prompt = format_prompt(item["question"], series, "timeautomem", window)
    answer, usage = reader.generate(prompt)
    return answer, {"answer_call": usage}


def main():
    parser = argparse.ArgumentParser(description="Run paper evaluation methods")
    parser.add_argument("--task", choices=["understanding", "reasoning", "prediction"], required=True)
    parser.add_argument(
        "--method",
        choices=["timeautomem", "window", "infllm"],
        default="timeautomem",
    )
    parser.add_argument(
        "--model",
        default="qwen3-tsvl-4b",
        help="qwen3-tsvl-4b, chatts-14b, gpt-4o-0806, or gemini-3-pro",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--timecap-dir", type=Path, help="Optional local TimeCAP CSV directory")
    parser.add_argument("--dry-run", action="store_true", help="Write placeholder answers without calling a model")
    args = parser.parse_args()

    gold_path = args.gold or DEFAULT_GOLD[args.task]
    items = load_jsonl(gold_path)
    if args.limit:
        items = items[: args.limit]
    if args.task == "prediction" and args.timecap_dir:
        items = attach_timecap_series(items, args.timecap_dir)

    if args.task == "prediction" and not args.timecap_dir and not args.dry_run:
        missing_series = [item["qa_id"] for item in items if not series_of(item)]
        if missing_series:
            raise SystemExit("Prediction traces are withheld. Pass --timecap-dir with the official TimeCAP CSVs.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    backend = None
    reader_checkpoint = None
    if not args.dry_run and (args.method != "timeautomem" or args.model != "qwen3-tsvl-4b"):
        backend = build_backend(args.model, args.checkpoint)

    with args.output.open("w", encoding="utf-8") as fh:
        for item in items:
            if args.dry_run:
                answer, extra = item.get("answer") or "", {"dry_run": True}
            elif args.method == "timeautomem" and args.model in {"qwen3-tsvl-4b", "timeautomem", "qwen"}:
                if not args.checkpoint:
                    raise SystemExit("TimeAutoMem requires --checkpoint")
                reader_checkpoint = args.checkpoint
                answer, extra = run_timeautomem(item, reader_checkpoint, args.window)
            else:
                prompt = format_prompt(item.get("question") or "", series_of(item), args.method, args.window)
                answer, extra = backend.generate(prompt, series_of(item))
            fh.write(
                json.dumps(
                    {
                        "qa_id": item["qa_id"],
                        "method": args.method,
                        "model": args.model,
                        "answer": answer,
                        "usage": extra,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"wrote {len(items)} predictions -> {args.output}")


def attach_timecap_series(items, timecap_dir):
    import csv
    import sys

    csv.field_size_limit(sys.maxsize)
    cache = {}
    attached = []
    for item in items:
        name = item["dataset"]
        if name not in cache:
            path = Path(timecap_dir) / name / f"{name}.csv"
            if not path.exists():
                path = Path(timecap_dir) / f"{name}.csv"
            with path.open(encoding="utf-8") as fh:
                cache[name] = list(csv.DictReader(fh))
        rows = cache[name]
        channel = "var_1"
        if name == "Finance_nikkei":
            channel = "var_3"
        elif name == "Healthcare_mortality":
            channel = "var_4"
        elif name == "Healthcare_positive":
            channel = "var_6"
        series = [float(row[channel]) for row in rows[: item["index"] + 1]]
        cloned = dict(item)
        cloned["series"] = series
        if not cloned.get("question"):
            cloned["question"] = (
                f"Predict the next event for {name} at index {item['index']} "
                "using the observed history."
            )
        attached.append(cloned)
    return attached


if __name__ == "__main__":
    main()
