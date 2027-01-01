"""Paper metrics: Average-F1, F1, relative accuracy, RAGAS-style overlap, AUROC."""

from __future__ import annotations

import math
import re
from collections import Counter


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
PATTERN_ALIASES = {
    "fixed seasonal": "fixed seasonality",
    "shifting seasonal": "shifting seasonality",
    "sudden spike": "sudden spike outlier",
    "level shift": "level shift outlier",
    "spike": "sudden spike outlier",
}


def normalize_text(value):
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def normalize_pattern(value):
    text = normalize_text(value)
    if text in PATTERN_ALIASES:
        return PATTERN_ALIASES[text]
    for pattern in PATTERNS:
        if pattern in text:
            return pattern
    return text


def f1_binary(pred, gold):
    pred = int(bool(pred))
    gold = int(bool(gold))
    tp = int(pred == 1 and gold == 1)
    fp = int(pred == 1 and gold == 0)
    fn = int(pred == 0 and gold == 1)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def average_f1(pairs):
    labels = sorted({normalize_pattern(gold) for _, gold in pairs} | {normalize_pattern(pred) for pred, _ in pairs})
    scores = []
    for label in labels:
        mapped = [
            (normalize_pattern(pred) == label, normalize_pattern(gold) == label)
            for pred, gold in pairs
        ]
        scores.append(f1_binary_from_pairs(mapped))
    return sum(scores) / len(scores) if scores else 0.0


def f1_binary_from_pairs(pairs):
    tp = sum(1 for pred, gold in pairs if pred and gold)
    fp = sum(1 for pred, gold in pairs if pred and not gold)
    fn = sum(1 for pred, gold in pairs if not pred and gold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def exact_f1(pred, gold):
    return 1.0 if normalize_text(pred) == normalize_text(gold) else 0.0


def relative_accuracy(pred, gold):
    try:
        pred_v = float(pred)
        gold_v = float(gold)
    except (TypeError, ValueError):
        return 0.0
    return max(1.0 - abs(pred_v - gold_v) / max(abs(gold_v), 1e-9), 0.0)


def token_f1(pred, gold):
    pred_tokens = normalize_text(pred).split()
    gold_tokens = normalize_text(gold).split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = Counter(pred_tokens) & Counter(gold_tokens)
    common = sum(overlap.values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def ragas_proxy(pred, gold, question=""):
    correctness = token_f1(pred, gold)
    relevancy = token_f1(pred, question) if question else correctness
    return round((correctness + relevancy) / 2.0, 6)


def auroc(scores, labels):
    pairs = sorted(zip(scores, labels), key=lambda item: item[0])
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return 0.0
    rank_sum = 0.0
    for rank, (_, label) in enumerate(pairs, start=1):
        if label:
            rank_sum += rank
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def parse_choice(text):
    match = re.search(r"\b([A-D])\b", str(text or "").upper())
    return match.group(1) if match else normalize_text(text)


def parse_event(text):
    value = normalize_text(text)
    if value in {"1", "true", "yes", "positive", "increase", "rained", "rain"}:
        return 1
    if value in {"0", "false", "no", "negative", "stable", "decrease", "no rain"}:
        return 0
    if "increase" in value or "rain" in value or "positive" in value:
        return 1
    return 0


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        match = re.search(r"[-+]?\d*\.?\d+", str(value or ""))
        return float(match.group(0)) if match else math.nan
