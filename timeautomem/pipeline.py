import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .perception.memory import EVIDENCE_TOP_K, MemoryItem, MemoryPool
from .perception.perception import AutonomousPerceptionMemory
from .plots import plot_time_series
from .reasoning.evidence import build_prompt


def add_replay_options(parser):
    parser.add_argument("--window", type=int, default=256)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Local Qwen3-TSVL-4B directory",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=EVIDENCE_TOP_K,
        choices=range(EVIDENCE_TOP_K + 1),
        metavar="K",
        help=f"Maximum retrieved entries per question (0–{EVIDENCE_TOP_K})",
    )


def load_reader(checkpoint):
    if not checkpoint:
        raise ValueError("A Qwen3-TSVL-4B checkpoint is required")
    from .reader import LocalReader

    return LocalReader.from_checkpoint(checkpoint)


def _channels(values, recent):
    named = isinstance(values, dict)
    if named and any(not isinstance(key, str) or not key.strip() for key in values):
        raise ValueError("Expected nonempty variable names")
    chunks = values if named else {None: values}
    if not chunks or any(
        not isinstance(column, list)
        or not column
        or any(type(x) not in (float, int) or not math.isfinite(x) for x in column)
        for column in chunks.values()
    ):
        raise ValueError("Each variable needs a nonempty list of finite numbers")
    if len({len(column) for column in chunks.values()}) != 1:
        raise ValueError("Variables must share the same time axis")
    if recent is not None:
        keys = recent.keys() if isinstance(recent, dict) else {None}
        if keys != chunks.keys():
            raise ValueError("Stream variables cannot change during replay")
    return chunks


def _pending_columns(pending, chunks):
    if pending is None:
        return {variable: [] for variable in chunks}
    if isinstance(pending, dict) and chunks and None not in chunks:
        if set(pending) != set(chunks):
            raise ValueError("Stream variables cannot change during replay")
        return {variable: list(pending[variable]) for variable in chunks}
    if None in chunks and isinstance(pending, list):
        return {None: list(pending)}
    raise ValueError("Pending observations do not match this stream")


def _commit_pending(perception, pool, pending, pending_start, *, flush, horizon):
    overlap = max(8, min(horizon // 4, 32))
    retained_from = []
    for variable, column in pending.items():
        if flush:
            perception.perceive(column, offset=pending_start, variable=variable)
            retained_from.append(len(column))
            continue
        if len(column) < 4:
            retained_from.append(0)
            continue
        before = len(pool.items)
        perception.perceive(column, offset=pending_start, variable=variable)
        new_items = pool.items[before:]
        if not new_items:
            retained_from.append(max(0, len(column) - overlap))
            continue
        last_item = max(new_items, key=lambda item: (item.time_end, item.time_start))
        last_start = last_item.time_start
        open_at = last_start - pending_start
        finished = last_item.time_end < pending_start + len(column) - 1
        if finished:
            retained_from.append(last_item.time_end - pending_start + 1)
            continue
        if open_at <= 0 and len(column) >= 2 * horizon:
            # Freeze a long uniform prefix so the pending buffer stays bounded.
            drop_ids = {id(item) for item in new_items}
            pool.replace_items([item for item in pool.items if id(item) not in drop_ids])
            prefix = column[:-overlap]
            perception.perceive(prefix, offset=pending_start, variable=variable)
            retained_from.append(len(prefix))
            continue
        drop_ids = {id(item) for item in new_items if item.time_end >= last_start}
        if drop_ids:
            pool.replace_items([item for item in pool.items if id(item) not in drop_ids])
        retained_from.append(max(0, open_at))
    keep_from = min(retained_from) if retained_from else 0
    kept = {variable: column[keep_from:] for variable, column in pending.items()}
    if all(not column for column in kept.values()):
        return pending_start + keep_from, None
    packed = kept[None] if None in kept else kept
    return pending_start + keep_from, packed


def process_event(event, state=None, *, reader, window=256, k=EVIDENCE_TOP_K):
    if reader is None:
        raise ValueError("Qwen3-TSVL-4B reader is required")
    stream = event["stream"]
    start = event["start"]
    values = event.get("values", [])
    question = event.get("question", "")
    if not isinstance(stream, str) or not stream.strip() or type(start) is not int:
        raise ValueError("Expected a nonempty stream ID and an integer start index")
    if (
        not isinstance(values, (list, dict))
        or not isinstance(question, str)
        or not (values or question.strip())
    ):
        raise ValueError("Supply observations or a nonempty question")
    if window < 1 or not 0 <= k <= EVIDENCE_TOP_K:
        raise ValueError("Expected a positive window and a retrieval budget in [0, 100]")
    previous = json.loads(state) if state else {}
    if stream != previous.get("stream", stream) or start != previous.get("next", 0):
        raise ValueError(f"{stream}: expected offset {previous.get('next', 0)}, received {start}")
    dataset = event.get("dataset", previous.get("dataset", "STREAMTSQA"))
    if dataset != previous.get("dataset", dataset) or not isinstance(dataset, str):
        raise ValueError("A stream must keep its original dataset")
    recent = previous.get("recent")
    pending = previous.get("pending")
    pending_start = previous.get("pending_start", previous.get("next", 0))
    chunks = _channels(values, recent) if values else {}
    observed = previous.get("next", 0) + len(next(iter(chunks.values()), [])) - 1
    cutoff = observed if chunks else previous.get("next", 0) - 1
    if cutoff < 0:
        raise ValueError("A question requires at least one observed value")
    pool = MemoryPool(
        items=(MemoryItem.from_dict(row) for row in previous.get("items", [])),
        query_encoder=reader.encode_query,
    )
    result = {"stream": stream, "as_of": cutoff}
    horizon = max(window, 24)
    flushed = False
    with TemporaryDirectory() as plots:
        if chunks:
            windows = {}
            pending_cols = _pending_columns(pending, chunks)
            if pending is None:
                pending_start = start
            for variable, column in chunks.items():
                pending_cols[variable].extend(column)
                prior = recent.get(variable) if isinstance(recent, dict) else recent
                windows[variable] = ((prior or []) + column)[-window:]
            recent = windows[None] if None in windows else windows
            pending = pending_cols[None] if None in pending_cols else pending_cols
        pending_len = (
            len(pending)
            if isinstance(pending, list)
            else len(next(iter(pending.values()), []))
            if isinstance(pending, dict)
            else 0
        )
        if pending_len and (question.strip() or pending_len >= horizon):
            perception = AutonomousPerceptionMemory(pool, plots, reader)
            pending_cols = (
                {None: list(pending)}
                if isinstance(pending, list)
                else {name: list(column) for name, column in pending.items()}
            )
            pending_start, pending = _commit_pending(
                perception,
                pool,
                pending_cols,
                pending_start,
                flush=bool(question.strip()),
                horizon=horizon,
            )
            flushed = True
        if question.strip():
            result.update(ask(pool, question, recent, cutoff, dataset, k, reader, Path(plots)))
    result["retained"] = len(pool.items)
    if not values and not flushed:
        return state, result
    # Persist values only; plots and weights stay outside Flink state.
    state = {
        "stream": stream,
        "dataset": dataset,
        "next": cutoff + 1,
        "recent": recent,
        "items": [item.to_dict() for item in pool.items],
    }
    if pending:
        state["pending_start"] = pending_start
        state["pending"] = pending
    return json.dumps(state, ensure_ascii=False, allow_nan=False), result


def ask(pool, question, recent, cutoff, dataset, k, reader, plots):
    from .reader import synchronize

    synchronize()
    start = perf_counter()
    intent, parsing = reader.intent(question, cutoff)
    prompt, items = build_prompt(pool, intent, recent, cutoff, dataset, k)
    images = [
        plot_time_series(item.series, plots / f"evidence_{i}.png") for i, item in enumerate(items)
    ]
    answer, reading = reader.generate(prompt, images)
    synchronize()
    return {
        "answer": answer,
        "elapsed_ms": 1000 * (perf_counter() - start),
        "intent_call": parsing,
        "answer_call": reading,
        "retrieved": len(items),
        "query_tokens": parsing["total"] + reading["total"],
    }
