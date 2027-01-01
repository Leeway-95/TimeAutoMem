"""Score prediction JSONL files against the paper evaluation files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.metrics import (
    auroc,
    average_f1,
    exact_f1,
    normalize_pattern,
    parse_choice,
    parse_event,
    ragas_proxy,
    relative_accuracy,
    safe_float,
    token_f1,
)


def load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def index_by_id(rows):
    return {row["qa_id"]: row for row in rows}


def score_understanding(gold_rows, pred_rows):
    preds = index_by_id(pred_rows)
    pairs = []
    missing = 0
    for gold in gold_rows:
        if gold["qa_id"] not in preds:
            missing += 1
            continue
        pred = preds[gold["qa_id"]]
        answer = pred.get("answer", pred.get("prediction", ""))
        pairs.append((answer, gold.get("pattern") or gold.get("answer")))
    return {
        "n": len(gold_rows),
        "missing": missing,
        "scored": len(pairs),
        "average_f1": round(average_f1(pairs), 6),
        "accuracy": round(
            sum(normalize_pattern(pred) == normalize_pattern(gold) for pred, gold in pairs) / max(len(pairs), 1),
            6,
        ),
    }


def score_reasoning(gold_rows, pred_rows):
    preds = index_by_id(pred_rows)
    buckets = {}
    missing = 0
    for gold in gold_rows:
        if gold["qa_id"] not in preds:
            missing += 1
            continue
        pred = preds[gold["qa_id"]]
        answer = pred.get("answer", pred.get("prediction", ""))
        subtype = gold.get("subtype") or gold.get("dataset")
        buckets.setdefault(subtype, []).append((gold, answer))
    report = {"n": len(gold_rows), "missing": missing, "scored": len(gold_rows) - missing, "by_subtype": {}}
    scores = []
    for subtype, items in buckets.items():
        values = []
        for gold, answer in items:
            fmt = gold.get("answer_format")
            if fmt == "multiple_choice":
                values.append(exact_f1(parse_choice(answer), parse_choice(gold["answer"])))
            elif gold.get("subtype") in {"deductive", "causal"}:
                values.append(max(exact_f1(answer, gold["answer"]), token_f1(answer, gold["answer"])))
            elif gold.get("subtype") in {"local-inductive", "inductive"} or fmt == "text":
                gold_text = str(gold["answer"]).strip()
                gold_number = safe_float(gold_text)
                numeric_gold = gold_number == gold_number and gold_text.replace(".", "", 1).replace("-", "", 1).isdigit()
                if numeric_gold:
                    values.append(relative_accuracy(safe_float(answer), gold_number))
                else:
                    values.append(ragas_proxy(answer, gold["answer"], gold.get("question", "")))
            else:
                values.append(token_f1(answer, gold["answer"]))
        mean = sum(values) / len(values) if values else 0.0
        report["by_subtype"][subtype] = {"n": len(items), "score": round(mean, 6)}
        scores.append(mean)
    report["overall"] = round(sum(scores) / len(scores), 6) if scores else 0.0
    return report


def parse_finance(text):
    value = str(text or "").strip().lower()
    if "increase" in value or value in {"2", "up"}:
        return 2
    if "decrease" in value or value in {"0", "down"}:
        return 0
    return 1


def macro_f1_multiclass(preds, golds, classes):
    scores = []
    for label in classes:
        mapped = [(pred == label, gold == label) for pred, gold in zip(preds, golds)]
        tp = sum(1 for pred, gold in mapped if pred and gold)
        fp = sum(1 for pred, gold in mapped if pred and not gold)
        fn = sum(1 for pred, gold in mapped if not pred and gold)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return sum(scores) / len(scores) if scores else 0.0


def score_prediction(gold_rows, pred_rows):
    preds = index_by_id(pred_rows)
    missing = 0
    unlabeled = 0
    by_dataset = {}
    for gold in gold_rows:
        if gold["qa_id"] not in preds:
            missing += 1
            continue
        pred = preds[gold["qa_id"]]
        if gold.get("label_available") is False or gold.get("answer_value") is None:
            unlabeled += 1
            continue
        raw = pred.get("answer", pred.get("prediction", 0))
        if gold.get("answer_format") == "class":
            guess = parse_finance(raw)
            label = int(gold.get("answer_value"))
        else:
            guess = parse_event(raw)
            label = int(gold.get("answer_value") or 0)
        score = pred.get("score")
        if score is None:
            score = float(guess)
        by_dataset.setdefault(
            gold["dataset"],
            {"labels": [], "guesses": [], "scores": [], "format": gold.get("answer_format")},
        )
        by_dataset[gold["dataset"]]["labels"].append(label)
        by_dataset[gold["dataset"]]["guesses"].append(guess)
        by_dataset[gold["dataset"]]["scores"].append(float(score))
    report = {"n": len(gold_rows), "missing": missing, "unlabeled": unlabeled, "by_dataset": {}}
    f1s = []
    aucs = []
    for dataset, payload in by_dataset.items():
        if payload["format"] == "class":
            f1 = macro_f1_multiclass(payload["guesses"], payload["labels"], [0, 1, 2])
            binary_labels = [1 if label != 1 else 0 for label in payload["labels"]]
            binary_scores = [0.0 if guess == 1 else 1.0 for guess in payload["guesses"]]
            auc = auroc(binary_scores, binary_labels)
        else:
            f1 = f1_from_lists(payload["guesses"], payload["labels"])
            auc = auroc(payload["scores"], payload["labels"])
        report["by_dataset"][dataset] = {
            "n": len(payload["labels"]),
            "f1": round(f1, 6),
            "auroc": round(auc, 6),
        }
        f1s.append(f1)
        aucs.append(auc)
    report["f1"] = round(sum(f1s) / len(f1s), 6) if f1s else 0.0
    report["auroc"] = round(sum(aucs) / len(aucs), 6) if aucs else 0.0
    return report


def f1_from_lists(preds, golds):
    pairs = list(zip(preds, golds))
    tp = sum(1 for pred, gold in pairs if pred and gold)
    fp = sum(1 for pred, gold in pairs if pred and not gold)
    fn = sum(1 for pred, gold in pairs if not pred and gold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def main():
    parser = argparse.ArgumentParser(description="Score evaluation predictions")
    parser.add_argument("--task", choices=["understanding", "reasoning", "prediction"], required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    gold_rows = load_jsonl(args.gold)
    pred_rows = load_jsonl(args.pred)
    if args.task == "understanding":
        report = score_understanding(gold_rows, pred_rows)
    elif args.task == "reasoning":
        report = score_reasoning(gold_rows, pred_rows)
    else:
        report = score_prediction(gold_rows, pred_rows)
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
