import os
import random

from ..clues.patterns import (
    analyze_segment,
    parse_series,
    pattern_determinant,
    safe_float,
)
from ..clues.clues import (
    DOMAINS,
    OUTCOME_BI,
    bilingual_event,
    clue_summary,
    domain_question,
    domain_question_plain,
    domain_question_zh,
)
from ..config import (
    BACKGROUND_PATTERN,
    BACKGROUND_PATTERN_ZH,
    EVENTS_PRED_AIOPS,
    EVENTS_PRED_TSQA,
    PATTERN_ZH,
    PATTERNS,
    PREDICTION_MAX_LEN,
    source_csv,
    SEED,
    WINDOW_SIZE,
    WINDOW_STRIDE,
    fill,
    load_config,
)
from .streams import (
    assemble_channels,
    flat_row,
    load_rows,
    make_clue,
    qa_gain,
    select_outliers_first,
    sliding_axis,
)

_TEMPLATES = load_config("qa_templates.json")

__all__ = [
    "EVENT_POSITIVE",
    "event_flag",
    "PREDICTION_SPECS",
    "describe_outcome",
    "build_prediction_real",
    "build_prediction_constructed",
    "build_prediction",
]


EVENT_POSITIVE = {"rained", "increased", "decreased", "exceeded the average"}


def event_flag(label):
    return 1 if label.strip().lower() in EVENT_POSITIVE else 0


PREDICTION_SPECS = {
    "Weather_ny": (
        "weather_rain",
        "var_1",
        "the relative humidity (%) at the New York station",
        {"city": "New York"},
    ),
    "Weather_sf": (
        "weather_rain",
        "var_1",
        "the relative humidity (%) at the San Francisco station",
        {"city": "San Francisco"},
    ),
    "Weather_hs": (
        "weather_rain",
        "var_1",
        "the relative humidity (%) at the Houston station",
        {"city": "Houston"},
    ),
    "Finance_sp500": (
        "finance",
        "var_1",
        "the S&P 500 index level",
        {"threshold": 1.0, "target": "the S&P 500 index"},
    ),
    "Finance_nikkei": (
        "finance",
        "var_3",
        "the Nikkei 225 index level",
        {"threshold": 1.3, "target": "the Nikkei 225 index"},
    ),
    "Healthcare_mortality": (
        "healthcare",
        "var_4",
        "the influenza/pneumonia mortality rate (%)",
        {"threshold": 7.84, "target": "the mortality rate"},
    ),
}


def describe_outcome(domain_key, label):
    lab = label.strip().lower()
    if domain_key == "weather_rain":
        return "rain was observed" if lab == "rained" else "no rain was observed"
    if domain_key == "finance":
        return {
            "increased": "the index rose by more than the threshold",
            "decreased": "the index fell by more than the threshold",
            "neutral": "the index stayed within the neutral band",
        }.get(lab, lab)
    if domain_key == "healthcare":
        return (
            "the rate exceeded its historical average"
            if lab == "exceeded the average"
            else "the rate stayed below its historical average"
        )
    return f"the observed outcome is '{label}'"


def build_prediction_real(flat, max_len, streams):
    for name, (domain_key, var_col, var_desc, cfg) in PREDICTION_SPECS.items():
        path = source_csv(name)
        if not os.path.exists(path):
            continue
        rows = load_rows(path)
        if max_len is not None and len(rows) > max_len:
            rows = rows[-max_len:]
        var_cols = [c for c in rows[0].keys() if c.startswith("var_")]
        outputs = {vc: [round(safe_float(r.get(vc), 0.0), 4) for r in rows] for vc in var_cols}
        length = len(outputs[var_col])
        sid = f"prediction-{name.lower()}"

        axis = sliding_axis(length)
        stream = {
            "id": sid,
            "task": "prediction",
            "dataset": name,
            "domain": DOMAINS[domain_key]["label"],
            "stream_kind": "untouched_real",
            "length": length,
            "variables": [{"name": vc, "length": len(outputs[vc])} for vc in var_cols],
            "variable_series": outputs,
            "series": outputs[var_col],
            "windowing": {
                "size": WINDOW_SIZE,
                "stride": WINDOW_STRIDE,
                "num_windows": len(axis),
                "axis": axis,
            },
            "background": {
                "pattern": BACKGROUND_PATTERN,
                "pattern_zh": BACKGROUND_PATTERN_ZH,
                "source": "untouched_real_timeseries_with_sparse_labelled_query_points",
            },
            "clues": [],
        }

        prev_end = -1
        for pos, r in enumerate(rows):
            lab = (r.get("label") or "").strip().lower()
            if not lab:
                continue
            s, e = max(0, pos - 24), min(pos, length - 1)
            if s <= prev_end:
                continue
            prev_end = e
            date = (r.get("date") or "").strip()
            info = analyze_segment(outputs[var_col][s : e + 1])
            pattern = info["pattern"]
            outcome_bi = OUTCOME_BI[domain_key].get(
                lab, (describe_outcome(domain_key, lab), describe_outcome(domain_key, lab))
            )
            q_en = (
                f"Query point {pos} ({date}). Using the evidence window [{s}-{e}] of "
                f"{var_desc} and its long-term history, "
                f"{domain_question_plain(domain_key, var_desc, cfg, 24)[:1].lower()}"
                f"{domain_question_plain(domain_key, var_desc, cfg, 24)[1:]}"
            )
            q_zh = fill(
                _TEMPLATES,
                "prediction_query",
                pos=pos,
                date=date,
                variable=var_desc,
                start=s,
                end=e,
                question=domain_question_zh(domain_key, var_desc, cfg, 24),
            )
            a_en = describe_outcome(domain_key, lab)
            a_zh = outcome_bi[1]
            gain = qa_gain("prediction", PATTERN_ZH[pattern])
            extra = {
                "horizon": 24,
                "date": date,
                "anchor_label": lab,
                "event": lab,
                "summary": (
                    f"At query point {pos} ({date}) in {var_desc}, "
                    f"{describe_outcome(domain_key, lab)}. This is the ground-truth "
                    f"label of the {DOMAINS[domain_key]['label']} task."
                ),
                "answer_evidence": {
                    "query_point": pos,
                    "window": [s, e],
                    "variable": var_col,
                    "event_en": outcome_bi[0],
                    "event_zh": outcome_bi[1],
                    "anchor_label": lab,
                },
                "source": name,
            }
            clue = make_clue(
                f"{sid}-event-{pos}",
                var_col,
                s,
                e,
                info,
                domain_key,
                "prediction",
                q_en,
                q_zh,
                a_en,
                a_zh,
                {"en": outcome_bi[0], "zh": outcome_bi[1]},
                event_flag(lab),
                gain,
                extra=extra,
            )
            stream["clues"].append(clue)
            flat.append(flat_row(sid, name, clue))

        covered = sum(c["end"] - c["start"] + 1 for c in stream["clues"])
        stream["background"]["coverage"] = round(1.0 - covered / max(length, 1), 6)
        stream["event_count"] = len(stream["clues"])
        streams.append(stream)


def _constructed_mv_events(source, path, n_events, n_channels, rng, size_filter=None):
    rows = load_rows(path)
    parsed = []
    for r in rows:
        seg = parse_series(r.get("Series", ""))
        sz = int(safe_float(r.get("Size"), len(seg)))
        src_label = (r.get("Label") or "").strip()
        if not seg or (size_filter is not None and sz != size_filter):
            continue
        if source == "TSQA" and src_label not in PATTERNS:
            continue
        info = analyze_segment(seg)
        parsed.append((seg, r, sz, info, src_label if src_label in PATTERNS else ""))
    if len(parsed) < n_channels:
        return []
    by_pattern = {p: [] for p in PATTERNS}
    for item in parsed:
        by_pattern[item[3]["pattern"]].append(item)
    for p in PATTERNS:
        rng.shuffle(by_pattern[p])

    primaries = select_outliers_first(
        [{"pattern": it[3]["pattern"], "info": it[3], "_item": it} for it in parsed], n_events, rng
    )
    pool = parsed[:]
    rng.shuffle(pool)

    events = []
    for i, pc in enumerate(primaries):
        primary_item = pc["_item"]
        L = len(primary_item[0])
        chans_items = [primary_item]
        used_here = {id(primary_item)}
        need = n_channels - 1
        j = 0
        while need > 0 and j < len(pool):
            if id(pool[j]) not in used_here and len(pool[j][0]) >= L:
                chans_items.append(pool[j])
                used_here.add(id(pool[j]))
                need -= 1
            j += 1
        if len(chans_items) < n_channels:
            continue
        channels = {}
        for k, it in enumerate(chans_items):
            seg = it[0][:L]
            channels[f"var_{k + 1}"] = seg
        events.append(
            {
                "pattern": pc["pattern"],
                "info": primary_item[3],
                "row": primary_item[1],
                "channels": channels,
                "_order": i,
                "source_ground_truth_label": primary_item[4],
            }
        )
    events.sort(key=lambda c: c["_order"])
    return events


def build_prediction_constructed(flat, rng, streams):
    specs = [
        (
            "TSQA",
            source_csv("TSQA"),
            "prediction-derived-tsqa",
            "synthetic",
            "the synthetic benchmark KPI series",
            EVENTS_PRED_TSQA,
            4,
            None,
        ),
        (
            "AIOps",
            source_csv("AIOps"),
            "prediction-derived-aiops",
            "aiops",
            "the cloud-service KPI series",
            EVENTS_PRED_AIOPS,
            4,
            256,
        ),
    ]
    for name, path, sid, dom_key, target_desc, n_events, n_ch, sz in specs:
        if not os.path.exists(path):
            continue
        cands = _constructed_mv_events(name, path, n_events, n_ch, rng, size_filter=sz)
        if not cands:
            continue
        outputs, positions, baseline = assemble_channels(cands, rng)
        length = len(outputs["var_1"])
        axis = sliding_axis(length)
        stream = {
            "id": sid,
            "task": "prediction",
            "dataset": f"{name} (streamed)",
            "stream_kind": "constructed_multivariate",
            "domain": DOMAINS[dom_key]["label"],
            "length": length,
            "variables": [
                {"name": f"var_{k + 1}", "length": length} for k in range(len(cands[0]["channels"]))
            ],
            "variable_series": outputs,
            "series": outputs["var_1"],
            "windowing": {
                "size": WINDOW_SIZE,
                "stride": WINDOW_STRIDE,
                "num_windows": len(axis),
                "axis": axis,
            },
            "background": baseline,
            "clues": [],
        }
        for cand, (s, e) in zip(cands, positions):
            info = analyze_segment(outputs["var_1"][s : e + 1])
            pattern = info["pattern"]
            is_failure = info["category"] == "outlier"
            event_bi = bilingual_event(dom_key, pattern)
            q_en = domain_question(dom_key, pattern, target_desc, {}, 24)
            q_zh = fill(
                _TEMPLATES,
                "constructed_prediction_question",
                start=s,
                end=e,
                event=event_bi["zh"],
                pattern=PATTERN_ZH[pattern],
            )
            if is_failure:
                a_en = (
                    f"Yes - the {pattern} in window [{s}-{e}] is the failure "
                    f"that triggers the target event within the next 24 points."
                )
                a_zh = fill(
                    _TEMPLATES,
                    "constructed_prediction_yes",
                    start=s,
                    end=e,
                    pattern=PATTERN_ZH[pattern],
                )
            else:
                a_en = (
                    f"No - window [{s}-{e}] carries a non-failure pattern ({pattern}); "
                    f"no target failure event follows within the next 24 points."
                )
                a_zh = fill(
                    _TEMPLATES,
                    "constructed_prediction_no",
                    start=s,
                    end=e,
                    pattern=PATTERN_ZH[pattern],
                )
            det = pattern_determinant(info)
            gain = {
                "en": "The failure/no-failure verdict is determined solely by whether this "
                "salient event window contains an outlier failure; flat quiet windows "
                "supply no predictive signal.",
                "zh": fill(_TEMPLATES, "constructed_prediction_gain"),
            }
            extra = {
                "horizon": 24,
                "event": ("failure" if is_failure else "non-failure pattern"),
                "summary": clue_summary(dom_key, target_desc, pattern, info["stats"], s, e),
                "answer_evidence": {
                    "window": [s, e],
                    "variable": "var_1",
                    "event_en": event_bi["en"],
                    "event_zh": event_bi["zh"],
                    "pattern_en": pattern,
                    "pattern_zh": PATTERN_ZH[pattern],
                    "failure": bool(is_failure),
                    "determinant": det,
                    "failure_rule": "category == outlier under the measured gate cascade",
                    **(
                        {"source_ground_truth_label": cand.get("source_ground_truth_label")}
                        if cand.get("source_ground_truth_label")
                        else {}
                    ),
                },
                "source": name,
            }
            clue = make_clue(
                f"{sid}-c{len(stream['clues'])}",
                "var_1",
                s,
                e,
                info,
                dom_key,
                "prediction",
                q_en,
                q_zh,
                a_en,
                a_zh,
                event_bi,
                1 if is_failure else 0,
                gain,
                extra=extra,
            )
            stream["clues"].append(clue)
            flat.append(flat_row(sid, name, clue))
        stream["event_count"] = len(stream["clues"])
        streams.append(stream)


def build_prediction(max_len=PREDICTION_MAX_LEN, seed=SEED):
    rng = random.Random(seed)
    streams, flat = [], []
    build_prediction_real(flat, max_len, streams)
    build_prediction_constructed(flat, rng, streams)
    return streams, flat
