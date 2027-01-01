import os
import random

from ..clues.clues import DOMAINS, bilingual_event, clue_summary
from ..config import (
    CATEGORY_PRIORITY,
    DENSE_PATTERN,
    DENSE_PATTERN_ZH,
    PATTERN_CATEGORY,
    PATTERN_ZH,
    PATTERNS,
    SEED,
    source_csv,
    UNDERSTANDING_SYN_PER_CELL,
    UNDERSTANDING_TSQA_PER_CELL,
    WINDOW_SIZE,
    WINDOW_STRIDE,
    fill,
    load_config,
)
from ..clues.patterns import analyze_segment, parse_series, safe_float
from .streams import flat_row, load_rows, make_clue, sliding_axis, synthesize_component

_TEMPLATES = load_config("qa_templates.json")


def build_understanding(seed=SEED):
    rows = load_rows(source_csv("TSQA"))
    rng = random.Random(seed)
    comp_rng = random.Random(seed ^ 0xC0DE)

    label_alias = {
        "fixed seasonal": "fixed seasonality",
        "shifting seasonal": "shifting seasonality",
    }
    sizes = [64, 128, 256, 512]
    by_cell = {(p, sz): [] for p in PATTERNS for sz in sizes}
    for r in rows:
        seg = parse_series(r.get("Series", ""))
        if not seg:
            continue
        label = label_alias.get(
            (r.get("Label") or "").strip().lower(), (r.get("Label") or "").strip().lower()
        )
        sz = int(safe_float(r.get("Size"), len(seg)))
        if label in PATTERNS and sz in sizes and len(seg) == sz:
            by_cell[(label, sz)].append((seg, r))
    for key in by_cell:
        rng.shuffle(by_cell[key])

    cells = []
    for p in PATTERNS:
        for sz in sizes:
            pool = by_cell[(p, sz)][:UNDERSTANDING_TSQA_PER_CELL]
            if len(pool) < UNDERSTANDING_TSQA_PER_CELL:
                raise RuntimeError(
                    f"understanding: TSQA pool for {(p, sz)} has only {len(pool)} "
                    f"segments, need {UNDERSTANDING_TSQA_PER_CELL}"
                )
            for seg, row in pool:
                cells.append((p, sz, seg, row, "TSQA"))
            for _k in range(UNDERSTANDING_SYN_PER_CELL):
                seg, cspec = synthesize_component(p, sz, comp_rng)
                if seg is None:
                    raise RuntimeError(f"understanding: component synthesis rejected for {(p, sz)}")
                cells.append((p, sz, seg, cspec, "synthetic_chatts"))

    rng.shuffle(cells)
    for _attempt in range(2000):
        bad = False
        for i in range(1, len(cells)):
            if cells[i][0] == cells[i - 1][0] or cells[i][1] == cells[i - 1][1]:
                bad = True
                break
        if not bad:
            break
        rng.shuffle(cells)

    sid = "understanding-tsqa"
    series, clues, flat = [], [], []
    n_tsqa = n_syn = 0
    for p, sz, seg, meta, source in cells:
        start, end = len(series), len(series) + len(seg) - 1
        series.extend(seg)
        info = analyze_segment(seg)
        info["pattern"] = p
        info["category"] = PATTERN_CATEGORY[p]
        info["priority"] = CATEGORY_PRIORITY[PATTERN_CATEGORY[p]]
        event_bi = bilingual_event("synthetic", p)
        provenance = (
            "the ground-truth TSQA benchmark label"
            if source == "TSQA"
            else "the recorded ChatTS-style component metadata, "
            "re-measured through the eight salience gates"
        )
        q_en = (
            f"On the long concatenated pattern stream, locate the segment "
            f"[{start}-{end}] (length {sz}, source: {source}). Which of the "
            f"eight temporal patterns does it carry? "
            f"Choose one: {', '.join(PATTERNS)}."
        )
        a_en = p
        q_zh = fill(
            _TEMPLATES,
            "understanding_question",
            size=sz,
            source=fill(
                _TEMPLATES,
                "understanding_source_tsqa" if source == "TSQA" else "understanding_source_synth",
            ),
            start=start,
            end=end,
            options=_TEMPLATES["option_sep"].join(PATTERN_ZH[x] for x in PATTERNS),
        )
        a_zh = PATTERN_ZH[p]
        gain = {
            "en": f"The answer is {provenance} of this exact segment; a streaming "
            "detector must classify each concatenated segment independently, "
            "so retrieving this interval is required.",
            "zh": fill(
                _TEMPLATES,
                "understanding_gain_tsqa" if source == "TSQA" else "understanding_gain_synth",
            )
            + fill(_TEMPLATES, "understanding_gain_tail"),
        }
        extra = {
            "options_en": PATTERNS,
            "options_zh": [PATTERN_ZH[x] for x in PATTERNS],
            "size": sz,
            "summary": clue_summary(
                "synthetic", "The labelled pattern segment", p, info["stats"], start, end
            ),
            "ground_truth_label": p,
            "answer_evidence": {
                "window": [start, end],
                "size": sz,
                "pattern_en": p,
                "pattern_zh": PATTERN_ZH[p],
                "source": source,
            },
            "source": "TSQA + ChatTS components"
            if source == "TSQA"
            else "ChatTS component synthesis",
        }
        if source == "TSQA":
            n_tsqa += 1
            extra["task_tag"] = (meta.get("Task") or "").strip()
            extra["source_question"] = (meta.get("Question") or "").strip()
            extra["source_answer"] = (meta.get("Answer") or "").strip()
            extra["component"] = None
        else:
            n_syn += 1
            extra["task_tag"] = "synthetic_component"
            extra["component"] = meta
        clue = make_clue(
            f"{sid}-c{len(clues)}",
            "primary",
            start,
            end,
            info,
            "synthetic",
            "understanding",
            q_en,
            q_zh,
            a_en,
            a_zh,
            event_bi,
            1,
            gain,
            extra=extra,
        )
        clues.append(clue)
        flat.append(flat_row(sid, "understanding-tsqa", clue))

    length = len(series)
    axis = sliding_axis(length)
    stream = {
        "id": sid,
        "task": "understanding",
        "dataset": "understanding-tsqa",
        "domain": DOMAINS["synthetic"]["label"],
        "length": length,
        "variables": [{"name": "primary", "length": length}],
        "variable_series": {"primary": series},
        "series": series,
        "windowing": {
            "size": WINDOW_SIZE,
            "stride": WINDOW_STRIDE,
            "num_windows": len(axis),
            "axis": axis,
        },
        "background": {
            "pattern": DENSE_PATTERN,
            "pattern_zh": DENSE_PATTERN_ZH,
            "coverage": 0.0,
            "source": "dense_concatenation_of_TSQA_segments_and_ChatTS_"
            "components_lengths_64_128_256_512",
        },
        "clues": clues,
        "event_count": len(clues),
        "size_distribution": {
            str(sz): sum(1 for c in clues if c.get("size") == sz) for sz in sizes
        },
        "pattern_distribution": {p: sum(1 for c in clues if c["pattern"] == p) for p in PATTERNS},
        "provenance": {
            "TSQA_segments": n_tsqa,
            "ChatTS_components": n_syn,
            "segments_per_cell": UNDERSTANDING_TSQA_PER_CELL + UNDERSTANDING_SYN_PER_CELL,
            "min_length": min(sizes),
            "max_length": max(sizes),
        },
    }
    return [stream], flat
