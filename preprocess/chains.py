import csv
import json
import os
import random
import statistics

from .clues.clues import (
    DOMAINS,
    EVENT_LIB,
    OUTCOME_DISTRACTORS,
    SOURCE_TYPE,
    pattern_phrase,
    zh_domain,
    zh_event_parts,
    zh_phrase,
    zh_signature,
    zh_window_clause,
)
from .config import OUTPUT_DIR, PATTERN_CATEGORY, PATTERN_ZH, PATTERNS, ROOT, fill, load_config
from .clues.patterns import PATTERN_GATES, analyze_segment, gates_fire, pattern_determinant
from .sources.prediction import PREDICTION_SPECS, build_prediction
from .sources.reasoning import build_reasoning
from .sources.streams import pattern_strength
from .sources.understanding import build_understanding

SCALE_ROOT = ROOT
_TEMPLATES = load_config("qa_templates.json")


def zh(key, **kwargs):
    return fill(_TEMPLATES, key, **kwargs)


OUT_DIR = os.path.join(OUTPUT_DIR, "realcore")
VIZ_ASSETS = OUT_DIR

MIN_GAP = 320
REGIME_LEN = 128
PRECURSOR_LEN = 128
EVENTS_PER_STREAM = 3
BASE_TARGET = 2560
EVENT_DENSITY_TARGET = 0.08
SEED = 20261007


def median(xs):
    return statistics.median(xs) if xs else 0.0


def mad(xs):
    if not xs:
        return 0.0
    m = statistics.median(xs)
    return statistics.median([abs(x - m) for x in xs])


def signature_text(info):
    s, f = info["stats"], info["features"]
    return (
        f"mean {s['mean']}, range [{s['min']}, {s['max']}] (span {s['range']}); "
        f"max |z| {f['max_abs_z']}, level-shift {f['level_shift_score']}, "
        f"trend {f['trend_score']}, seasonality {f['seasonality_score']}, "
        f"volatility ratio {f['volatility_ratio']}"
    )


def quiet_draw(rng, mu, sigma):
    z = rng.gauss(0.0, 1.0)
    return mu + max(-2.5, min(2.5, z)) * sigma


def make_event(
    stream_id,
    dataset,
    domain_key,
    source_type,
    start,
    end,
    info,
    event_tuple,
    target,
    anchor_label=None,
    phrase=True,
):
    etype, title, cause, impact, action = event_tuple
    if phrase:
        window_clause = (
            f"the window [{start}-{end}] exhibits "
            f"{pattern_phrase(domain_key, info['pattern'])} "
            f"({signature_text(info)})"
        )
    else:
        window_clause = (
            f"the measured signature of query window [{start}-{end}] is "
            f"'{info['pattern']}' ({signature_text(info)}), which stays a "
            f"statistical characterisation rather than the task outcome"
        )
    description = f"{title}. In {target}, {cause}; {window_clause}. {impact}."
    zh_title, zh_cause, zh_impact, zh_action = zh_event_parts(title)
    zh_target = zh_domain(domain_key)
    if phrase:
        zh_clause = zh_window_clause(start, end, info)
    else:
        zh_clause = zh(
            "query_signature",
            start=start,
            end=end,
            phrase=zh_phrase(info["pattern"]),
            signature=zh_signature(info),
        )
    zh_description = zh(
        "event_description",
        title=zh_title,
        domain=zh_target,
        cause=zh_cause,
        clause=zh_clause,
        impact=zh_impact,
    )
    return {
        "event_id": f"ev-{stream_id}-{start}",
        "stream_id": stream_id,
        "dataset": dataset,
        "domain": domain_key,
        "domain_label": DOMAINS.get(domain_key, {}).get("label", domain_key),
        "domain_label_zh": zh_target,
        "source_type": source_type,
        "anchor_label": anchor_label,
        "start": start,
        "end": end,
        "pattern": info["pattern"],
        "category": info["category"],
        "priority": info["priority"],
        "event_type": etype,
        "title": title,
        "title_zh": zh_title,
        "description": description,
        "description_zh": zh_description,
        "cause": cause,
        "cause_zh": zh_cause,
        "impact": impact,
        "impact_zh": zh_impact,
        "recommended_action": action,
        "recommended_action_zh": zh_action,
        "signal_stats": info["stats"],
        "features": info["features"],
    }


COVER_ORDER = [
    "sudden spike outlier",
    "upward trend",
    "fixed seasonality",
    "increased volatility",
    "level shift outlier",
    "downward trend",
    "shifting seasonality",
    "decreased volatility",
]


def select_events(clues, k=EVENTS_PER_STREAM):
    buckets = {p: [] for p in PATTERNS}
    for c in clues:
        buckets[c["_embed_info"]["pattern"]].append(c)
    for p in PATTERNS:
        buckets[p].sort(key=lambda c: -pattern_strength(c["_embed_info"]))
    picked, idx = [], {p: 0 for p in PATTERNS}
    while len(picked) < k:
        progressed = False
        for p in COVER_ORDER:
            if idx[p] < len(buckets[p]):
                picked.append(buckets[p][idx[p]])
                idx[p] += 1
                progressed = True
                if len(picked) >= k:
                    break
        if not progressed:
            break
    return picked


def build_sparse_stream(dense, k, target_len, rng, domain_key=None, stream_id=None):
    clues = sorted(dense["clues"], key=lambda c: (c["start"], c["end"]))
    if domain_key is not None:
        clues = [c for c in clues if c.get("domain") == domain_key]
    if not clues:
        return None
    annotated = []
    for c in clues:
        var = str(c.get("variable", "")).split(" / ")[0].strip()
        pool = dense.get("variable_series") or {}
        seg = pool.get(var, dense["series"])[c["start"] : c["end"] + 1]
        if not seg:
            continue
        c = dict(c)
        c["_embed_seg"] = seg
        c["_embed_info"] = analyze_segment(seg)
        annotated.append(c)
    clues = annotated
    anchors = select_events(clues, k)
    if not anchors:
        return None
    dk = domain_key or dense.get("domain_key") or "synthetic"
    anchors.sort(key=lambda c: c["start"])

    segs = [c["_embed_seg"] for c in anchors]
    lens = [len(s) for s in segs]

    centres = [median(s) for s in segs if s]
    scales = [max(mad(s), 1e-6) for s in segs if s]
    mu0 = median(centres)
    sigma0 = median(scales) if scales else 1.0
    sigma0 = max(sigma0, 1e-4)

    n_gap = len(segs) + 1
    target_len = max(target_len, int(sum(lens) / EVENT_DENSITY_TARGET))
    total_baseline = max(target_len - sum(lens), n_gap * (MIN_GAP + 64))
    weights = [2.0, 1.4, 1.4, 2.0][:n_gap]
    weights = (weights + [1.4] * n_gap)[:n_gap]
    wsum = sum(weights)
    gaps = [MIN_GAP + int((total_baseline - n_gap * MIN_GAP) * w / wsum) for w in weights]
    gaps[0] += max(0, total_baseline - sum(gaps))

    series, positions, cursor = [], [], 0
    for gi, seg in enumerate(segs):
        series.extend(quiet_draw(rng, mu0, sigma0) for _ in range(gaps[gi]))
        cursor = len(series)
        series.extend(seg)
        positions.append((cursor, len(series) - 1))
    series.extend(quiet_draw(rng, mu0, sigma0) for _ in range(gaps[-1]))

    stream = {
        "id": stream_id or dense["id"],
        "task": dense["task"],
        "dataset": dense["dataset"],
        "domain_key": dk,
        "length": len(series),
        "series": series,
        "baseline": {
            "mu": round(mu0, 6),
            "sigma": round(sigma0, 6),
            "source": "stationary_gaussian_matched_to_source_robust_centre_scale_tail_clipped_2.5",
        },
        "events": [],
        "regime": (0, min(REGIME_LEN, gaps[0]) - 1),
    }
    for anchor, (s, e) in zip(anchors, positions):
        info = analyze_segment(series[s : e + 1])
        stream["events"].append(
            {
                "source_clue_id": anchor["clue_id"],
                "start": s,
                "end": e,
                "info": info,
                "source_question": anchor.get("question", ""),
                "source_answer": anchor.get("answer", ""),
            }
        )
    return stream


def link_from_window(role, start, end, series, domain_key, anchor_start):
    info = analyze_segment(series[start : end + 1])
    return {
        "role": role,
        "start": start,
        "end": end,
        "pattern": info["pattern"],
        "category": info["category"],
        "phenomenon": pattern_phrase(domain_key, info["pattern"]),
        "signal_stats": info["stats"],
        "time_gap_to_anchor": max(0, anchor_start - end),
    }, info


def event_chain(sparse, ev, idx):
    s, e = ev["start"], ev["end"]
    cur_info = ev["info"]
    dk = sparse["domain_key"]
    untouched = sparse["baseline"].get("source") == "untouched_real_timeseries"
    if idx == 0 or untouched:
        r0, r1 = sparse["regime"]
        hist, _ = link_from_window("historical", r0, r1, sparse["series"], dk, s)
        hist["window_kind"] = (
            "early_reference_window" if untouched else "stationary_baseline_regime"
        )
    else:
        prev = sparse["events"][idx - 1]
        pi = prev["info"]
        hist = {
            "role": "historical",
            "start": prev["start"],
            "end": prev["end"],
            "pattern": pi["pattern"],
            "category": pi["category"],
            "phenomenon": pattern_phrase(dk, pi["pattern"]),
            "signal_stats": pi["stats"],
            "time_gap_to_anchor": s - prev["end"],
            "window_kind": "prior_event",
            "event_title": prev.get("event", {}).get("title", ""),
        }
    ps = max(0, s - PRECURSOR_LEN)
    prox, prox_info = link_from_window("proximal", ps, s - 1, sparse["series"], dk, s)
    cur = {
        "role": "current",
        "start": s,
        "end": e,
        "pattern": cur_info["pattern"],
        "category": cur_info["category"],
        "phenomenon": pattern_phrase(dk, cur_info["pattern"]),
        "signal_stats": cur_info["stats"],
        "time_gap_to_anchor": 0,
        "window_kind": "event_window",
    }
    return [hist, prox, cur], prox_info


def base_item(sparse, ev, rec, chain, fmt, event_flag=1):
    return {
        "qa_id": f"qa-{sparse['task']}-{sparse['id']}-{ev['start']}-{fmt}",
        "task": sparse["task"],
        "stream_id": sparse["id"],
        "dataset": sparse["dataset"],
        "domain": sparse["domain_key"],
        "domain_label": DOMAINS.get(sparse["domain_key"], {}).get("label", sparse["domain_key"]),
        "domain_label_zh": zh_domain(sparse["domain_key"]),
        "event_id": rec["event_id"],
        "event_type": rec["event_type"],
        "event_title": rec["title"],
        "event_title_zh": rec.get("title_zh", rec["title"]),
        "event_description": rec["description"],
        "event_description_zh": rec.get("description_zh", rec["description"]),
        "recommended_action": rec["recommended_action"],
        "recommended_action_zh": rec.get("recommended_action_zh", rec["recommended_action"]),
        "event_flag": event_flag,
        "answer_format": fmt,
        "requires_history": True,
        "history_span": chain[0]["time_gap_to_anchor"],
        "num_evidence_clues": len(chain),
        "gradeable": True,
        "evidence_chain": chain,
    }


TF = (["True", "False"], [zh("tf_true"), zh("tf_false")])


def shuffled_options(rng, correct, distractors):
    pairs = [correct] + distractors[:3]
    while len(pairs) < 4:
        pairs.append(
            (f"Unrelated background condition #{len(pairs)}", zh("unrelated_background", n=len(pairs)))
        )
    order = list(range(4))
    rng.shuffle(order)
    ordered = [pairs[i] for i in order]
    letter = chr(ord("A") + ordered.index(correct))
    return ([p[0] for p in ordered], [p[1] for p in ordered], letter)


def _title_pair(domain_key, title):
    return (title, zh_event_parts(title)[0])


def single_choice_item(sparse, ev, rec, chain, rng, prediction=False):
    dk = sparse["domain_key"]
    if prediction:
        distractors = [(t, zh_event_parts(t)[0]) for t in OUTCOME_DISTRACTORS.get(dk, [])[:3]]
        question = (
            f"Given the long-term reference window [{chain[0]['start']}-{chain[0]['end']}] and the "
            f"precursor window [{chain[1]['start']}-{chain[1]['end']}] "
            f"({chain[1]['phenomenon']}), which verified outcome is supported at query point {ev['end']}?"
        )
        question_zh = zh(
            "prediction_question",
            h_start=chain[0]["start"],
            h_end=chain[0]["end"],
            p_start=chain[1]["start"],
            p_end=chain[1]["end"],
            phrase=zh_phrase(chain[1]["pattern"]),
            query=ev["end"],
        )
    else:
        distractors = [
            _title_pair(dk, t) for p, t in _domain_titles(dk) if p != ev["info"]["pattern"]
        ][:3]
        question = (
            f"Operational diagnosis: the historical window [{chain[0]['start']}-{chain[0]['end']}] "
            f"({chain[0]['phenomenon']}) and the immediate precursor "
            f"[{chain[1]['start']}-{chain[1]['end']}] ({chain[1]['phenomenon']}) precede the current "
            f"window [{ev['start']}-{ev['end']}]. Which concrete event does the evidence chain support?"
        )
        question_zh = zh(
            "diagnosis_question",
            h_start=chain[0]["start"],
            h_end=chain[0]["end"],
            h_phrase=zh_phrase(chain[0]["pattern"]),
            p_start=chain[1]["start"],
            p_end=chain[1]["end"],
            p_phrase=zh_phrase(chain[1]["pattern"]),
            c_start=ev["start"],
            c_end=ev["end"],
        )
    correct_pair = (rec["title"], rec.get("title_zh", rec["title"]))
    ordered_en, ordered_zh, letter = shuffled_options(rng, correct_pair, distractors)
    it = base_item(sparse, ev, rec, chain, "single_choice")
    it["question"] = question
    it["question_zh"] = question_zh
    it["options"] = [f"{chr(65+i)}. {o}" for i, o in enumerate(ordered_en)]
    it["options_zh"] = [f"{chr(65+i)}. {o}" for i, o in enumerate(ordered_zh)]
    it["answer"] = letter
    it["answer_value"] = rec["title"]
    it["answer_value_zh"] = rec.get("title_zh", rec["title"])
    if prediction:
        rationale = (
            f"The ground-truth outcome at this query point is '{rec['title']}'; distinguishing it "
            f"from sub-threshold routine movement requires the long-term reference window."
        )
        rationale_zh = zh("prediction_rationale", title=rec.get("title_zh", rec["title"]))
    else:
        rationale = (
            f"Only '{rec['title']}' is consistent with the current window's measured signature "
            f"({ev['info']['pattern']}, max |z| {ev['info']['features']['max_abs_z']}) jointly with the "
            f"historical reference; without the historical window the same signature could be read as "
            f"routine noise, so the item requires long-term history."
        )
        rationale_zh = zh(
            "diagnosis_rationale",
            title=rec.get("title_zh", rec["title"]),
            phrase=zh_phrase(ev["info"]["pattern"]),
            z=ev["info"]["features"]["max_abs_z"],
        )
    it["rationale"] = rationale
    it["rationale_zh"] = rationale_zh
    return it


def _domain_titles(domain_key):
    return [(p, t[1]) for p, t in EVENT_LIget(domain_key, EVENT_LIB["synthetic"]).items()]


def category_claim(pattern):
    cat = PATTERN_CATEGORY[pattern]
    return {
        "outlier": "The signal returned immediately to the prior band after a narrow excursion.",
        "trend": "The change developed gradually as a sustained directional drift.",
        "seasonality": "The dominant structure is a repeating periodic cycle rather than a one-off jump.",
        "volatility": "The most salient change is in fluctuation amplitude rather than in direction.",
    }[cat]


def category_claim_zh(pattern):
    cat = PATTERN_CATEGORY[pattern]
    return zh("claim_" + cat)


def multi_choice_item(sparse, ev, rec, chain, rng):
    h, p, c = chain
    z = ev["info"]["features"]["max_abs_z"]
    statements = [
        (
            f"The historical window [{h['start']}-{h['end']}] exhibited {h['phenomenon']}.",
            zh("history_statement", start=h["start"], end=h["end"], phrase=zh_phrase(h["pattern"])),
            True,
        ),
        (
            f"The immediate precursor [{p['start']}-{p['end']}] exhibited {p['phenomenon']}.",
            zh("precursor_statement", start=p["start"], end=p["end"], phrase=zh_phrase(p["pattern"])),
            True,
        ),
        (
            "The current event window contained an excursion beyond 3.5 standard deviations.",
            zh("excursion_statement"),
            z >= 3.5,
        ),
        (
            category_claim(_other_category_pattern(ev["info"]["pattern"])),
            category_claim_zh(_other_category_pattern(ev["info"]["pattern"])),
            False,
        ),
    ]
    order = list(range(4))
    rng.shuffle(order)
    ordered = [statements[i] for i in order]
    letters = "".join(chr(65 + i) for i, (_, _, flag) in enumerate(ordered) if flag)
    it = base_item(sparse, ev, rec, chain, "multi_choice")
    it["question"] = (
        f"Select EVERY statement supported by the evidence chain leading to "
        f"'{rec['title']}' in window [{ev['start']}-{ev['end']}]."
    )
    it["question_zh"] = zh(
        "multi_question",
        start=ev["start"],
        end=ev["end"],
        title=rec.get("title_zh", rec["title"]),
    )
    it["options"] = [f"{chr(65+i)}. {en}" for i, (en, _, _) in enumerate(ordered)]
    it["options_zh"] = [f"{chr(65+i)}. {zh}" for i, (_, zh, _) in enumerate(ordered)]
    it["answer"] = letters
    it["answer_value"] = [en for en, _, flag in ordered if flag]
    it["answer_value_zh"] = [zh for _, zh, flag in ordered if flag]
    it["rationale"] = (
        f"Correct options are read directly from measured windows "
        f"(history={h['pattern']}, precursor={p['pattern']}, max |z|={z}); the final statement "
        f"describes a different pattern category and is unsupported."
    )
    it["rationale_zh"] = zh(
        "multi_rationale",
        h_phrase=zh_phrase(h["pattern"]),
        p_phrase=zh_phrase(p["pattern"]),
        z=z,
    )
    return it


def _other_category_pattern(pattern):
    cat = PATTERN_CATEGORY[pattern]
    for other in PATTERNS:
        if PATTERN_CATEGORY[other] != cat:
            return other
    return pattern


def true_false_item(sparse, ev, rec, chain):
    it = base_item(sparse, ev, rec, chain, "true_false")
    it["question"] = (
        f"True or False: the event '{rec['title']}' occurred in window "
        f"[{ev['start']}-{ev['end']}], given the historical and precursor evidence."
    )
    it["question_zh"] = zh(
        "tf_question",
        title=rec.get("title_zh", rec["title"]),
        start=ev["start"],
        end=ev["end"],
    )
    it["options"], it["options_zh"] = TF[0], TF[1]
    it["answer"] = "True"
    it["answer_value"] = True
    it["rationale"] = (
        f"The measured signature ({ev['info']['pattern']}) matches '{rec['title']}'; the historical "
        f"window is required to separate this event from routine variation."
    )
    it["rationale_zh"] = zh(
        "tf_rationale",
        phrase=zh_phrase(ev["info"]["pattern"]),
        title=rec.get("title_zh", rec["title"]),
    )
    return it


def text_item(sparse, ev, rec, chain):
    h, p, c = chain
    it = base_item(sparse, ev, rec, chain, "text")
    it["question"] = (
        f"Write a concise incident report (1-2 sentences) that links the historical evidence, the "
        f"precursor change and the current event in window [{ev['start']}-{ev['end']}], and state the "
        f"recommended action."
    )
    it["question_zh"] = zh("text_question", start=ev["start"], end=ev["end"])
    it["answer"] = (
        f"After a long period showing {h['phenomenon']}, the precursor window exhibited "
        f"{p['phenomenon']}, and the current window presents {rec['title'].lower()} "
        f"({c['phenomenon']}); recommended action: {rec['recommended_action']}."
    )
    it["answer_zh"] = zh(
        "text_answer",
        h_phrase=zh_phrase(h["pattern"]),
        p_phrase=zh_phrase(p["pattern"]),
        title=rec.get("title_zh", rec["title"]),
        c_phrase=zh_phrase(c["pattern"]),
        action=rec.get("recommended_action_zh", rec["recommended_action"]),
    )
    it["keywords"] = sorted(
        set(
            rec["event_type"].replace("_", " ").split()
            + ev["info"]["pattern"].split()
            + [rec["recommended_action"].split()[0].rstrip(",")]
        )
    )
    it["answer_value"] = it["answer"]
    it["answer_value_zh"] = it["answer_zh"]
    it["rationale"] = (
        f"Grading uses required evidence terms (event type, pattern, action): "
        f"{', '.join(it['keywords'])}."
    )
    it["rationale_zh"] = zh("text_rationale", keywords=", ".join(it["keywords"]))
    return it


def find_quiet_window(sparse, length=REGIME_LEN, min_start=0):
    series = sparse["series"]
    L = length
    spans = sorted((x["start"], x["end"]) for x in sparse.get("events", []))
    gaps = []
    cursor = 0
    for gs, ge in spans:
        if gs - cursor >= L:
            gaps.append((max(cursor, min_start), gs - 1))
        cursor = ge + 1
    if len(series) - cursor >= L:
        gaps.append((max(cursor, min_start), len(series) - 1))
    for gs, ge in gaps:
        mid = (gs + ge) // 2
        k = 0
        while True:
            left_cs = mid - k * 32
            right_cs = mid + k * 32
            if left_cs < gs and right_cs + L - 1 > ge:
                break
            for cs in (left_cs, right_cs):
                ce = cs + L - 1
                if cs < gs or ce > ge:
                    continue
                info = analyze_segment(series[cs : ce + 1])
                if _gates_clean(info):
                    return cs, ce, info
            k += 1
    return None


def negative_item(sparse, rng):
    found = find_quiet_window(sparse, REGIME_LEN, min_start=PRECURSOR_LEN)
    if found is None:
        return None
    s, e = found[0], found[1]
    info = analyze_segment(sparse["series"][s : e + 1])
    dk = sparse["domain_key"]
    r0, r1 = sparse["regime"]
    hist, _ = link_from_window("historical", r0, r1, sparse["series"], dk, s)
    hist["window_kind"] = (
        "early_reference_window"
        if sparse["baseline"].get("source") == "untouched_real_timeseries"
        else "stationary_baseline_regime"
    )
    ps = max(0, s - PRECURSOR_LEN)
    prox, _ = link_from_window("proximal", ps, s - 1, sparse["series"], dk, s)
    cur = {
        "role": "current",
        "start": s,
        "end": e,
        "pattern": info["pattern"],
        "category": info["category"],
        "phenomenon": pattern_phrase(dk, info["pattern"]),
        "signal_stats": info["stats"],
        "time_gap_to_anchor": 0,
        "window_kind": "quiet_baseline_window",
    }
    chain = [hist, prox, cur]
    claim_title = EVENT_LIget(dk, EVENT_LIB["synthetic"])["sudden spike outlier"][1]
    claim_title_zh = zh_event_parts(claim_title)[0]
    it = {
        "qa_id": f"qa-{sparse['task']}-{sparse['id']}-{s}-tf-neg",
        "task": sparse["task"],
        "stream_id": sparse["id"],
        "dataset": sparse["dataset"],
        "domain": dk,
        "domain_label": DOMAINS.get(dk, {}).get("label", dk),
        "domain_label_zh": zh_domain(dk),
        "event_id": "",
        "event_type": "no_event",
        "event_flag": 0,
        "answer_format": "true_false",
        "requires_history": True,
        "history_span": hist["time_gap_to_anchor"],
        "num_evidence_clues": 3,
        "gradeable": True,
        "evidence_chain": chain,
        "question": (f"True or False: the event '{claim_title}' occurred in window [{s}-{e}]."),
        "question_zh": zh("quiet_question", title=claim_title_zh, start=s, end=e),
        "options": TF[0],
        "options_zh": TF[1],
        "answer": "False",
        "answer_value": False,
        "rationale": (
            f"The window stays within the matched baseline regime (max |z| "
            f"{info['features']['max_abs_z']}, no excursion beyond 3.5); comparing against the "
            f"historical baseline regime shows no anomaly, so the claim is false."
        ),
        "rationale_zh": zh("quiet_rationale", z=info["features"]["max_abs_z"]),
    }
    return it


def _gates_clean(info):
    return not any(gates_fire(info).values())


def quiet_control_window(sparse, ev, max_scan=40):
    s, e = ev["start"], ev["end"]
    L = max(32, min(128, e - s + 1))
    series = sparse["series"]
    spans = sorted((x["start"], x["end"]) for x in sparse["events"])
    gaps = []
    cursor = 0
    for gs, ge in spans:
        if gs - cursor >= L:
            gaps.append((cursor, gs - 1))
        cursor = ge + 1
    if len(series) - cursor >= L:
        gaps.append((cursor, len(series) - 1))
    for gs, ge in gaps:
        mid = (gs + ge) // 2
        for k in range(max_scan):
            cs = max(gs, mid - k * (L // 2))
            ce = min(ge, cs + L - 1)
            cs = ce - L + 1
            if cs < gs:
                continue
            info = analyze_segment(series[cs : ce + 1])
            if _gates_clean(info):
                return cs, ce, info
    return None


def _pattern_options(rng, gold):
    cats = {}
    for p in PATTERNS:
        cats.setdefault(PATTERN_CATEGORY[p], []).append(p)
    gold_cat = PATTERN_CATEGORY[gold]
    distract = []
    other_cats = [c for c in cats if c != gold_cat]
    for c in other_cats:
        opts = cats[c][:]
        rng.shuffle(opts)
        distract.append(opts[0])
    correct_pair = (gold, PATTERN_ZH[gold])
    distractor_pairs = [(p, PATTERN_ZH[p]) for p in distract]
    ordered_en, ordered_zh, letter = shuffled_options(rng, correct_pair, distractor_pairs)
    return ordered_en, ordered_zh, letter


def pattern_id_item(sparse, ev, rec, chain, rng):
    gold = ev["info"]["pattern"]
    ordered_en, ordered_zh, letter = _pattern_options(rng, gold)
    det = pattern_determinant(ev["info"])
    it = base_item(sparse, ev, rec, chain, "single_choice")
    it["qa_id"] = f"qa-{sparse['task']}-{sparse['id']}-{ev['start']}-pattern"
    it["case_type"] = "evidence_pattern_id"
    it["question"] = (
        f"Using ONLY the signal in current window [{ev['start']}-{ev['end']}] of "
        f"{sparse.get('var_desc', sparse.get('dataset', 'the series'))}, which ONE temporal "
        f"pattern does the measured evidence support?"
    )
    it["question_zh"] = zh(
        "pattern_question",
        series=sparse.get("var_desc", sparse.get("dataset", zh("pattern_fallback_series"))),
        start=ev["start"],
        end=ev["end"],
    )
    it["options"] = [f"{chr(65+i)}. {p}" for i, p in enumerate(ordered_en)]
    it["options_zh"] = [f"{chr(65+i)}. {p}" for i, p in enumerate(ordered_zh)]
    it["answer"] = letter
    it["answer_value"] = gold
    it["answer_value_zh"] = PATTERN_ZH[gold]
    it["determinant"] = det
    it["rationale"] = (
        f"The window re-measures to '{gold}': {det['en']}. This is a deterministic function of "
        f"the evidence window; a quiet baseline window fires none of the eight gates."
    )
    it["rationale_zh"] = zh("pattern_rationale", pattern=PATTERN_ZH[gold], detail=det["zh"])
    return it


def gate_true_false_item(sparse, ev, rec, chain):
    det = pattern_determinant(ev["info"])
    it = base_item(sparse, ev, rec, chain, "true_false")
    it["qa_id"] = f"qa-{sparse['task']}-{sparse['id']}-{ev['start']}-gate"
    it["case_type"] = "evidence_gate"
    sym = PATTERN_GATES[ev["info"]["pattern"]][3]
    it["question"] = (
        f"True or False: current window [{ev['start']}-{ev['end']}] satisfies the evidence gate "
        f"'{sym}' (the measurable signature of '{ev['info']['pattern']}')."
    )
    it["question_zh"] = zh(
        "gate_question",
        start=ev["start"],
        end=ev["end"],
        symbol=sym,
        phrase=zh_phrase(ev["info"]["pattern"]),
    )
    it["options"], it["options_zh"] = TF[0], TF[1]
    it["answer"] = "True"
    it["answer_value"] = True
    it["determinant"] = det
    it["rationale"] = f"Measured {det['feature']} = {det['value']}, so the gate '{sym}' holds."
    it["rationale_zh"] = zh("gate_rationale", feature=det["feature"], value=det["value"], symbol=sym)
    return it


def failure_true_false_item(sparse, ev, rec, chain):
    info = ev["info"]
    is_failure = info["category"] == "outlier"
    det = pattern_determinant(info)
    it = base_item(sparse, ev, rec, chain, "true_false")
    it["qa_id"] = f"qa-{sparse['task']}-{sparse['id']}-{ev['start']}-failure"
    it["case_type"] = "evidence_failure_verdict"
    it["question"] = (
        f"True or False: the pattern in window [{ev['start']}-{ev['end']}] is an outlier-class "
        f"failure that triggers the target event within the next 24 points."
    )
    it["question_zh"] = zh("failure_question", start=ev["start"], end=ev["end"])
    it["options"], it["options_zh"] = TF[0], TF[1]
    it["answer"] = "True" if is_failure else "False"
    it["answer_value"] = bool(is_failure)
    it["determinant"] = det
    it["rationale"] = (
        f"Measured category is '{info['category']}' ({det['en']}); an outlier-class gate fires "
        f"iff it is a failure. Flat quiet windows never fire it, so the verdict needs this window."
    )
    it["rationale_zh"] = zh(
        "failure_rationale",
        category=zh("category_" + info["category"]),
        detail=det["zh"],
    )
    return it


def control_true_false_item(sparse, ev, rec, chain, ctl):
    cs, ce, ctl_info = ctl
    it = base_item(sparse, ev, rec, chain, "true_false")
    it["qa_id"] = f"qa-{sparse['task']}-{sparse['id']}-{ev['start']}-control"
    it["case_type"] = "evidence_gain_control"
    it["event_id"] = ""
    it["event_flag"] = 0
    it["question"] = (
        f"True or False: the event '{rec['title']}' (a {ev['info']['pattern']}) occurred in "
        f"window [{cs}-{ce}]."
    )
    it["question_zh"] = zh(
        "control_question",
        title=rec.get("title_zh", rec["title"]),
        phrase=zh_phrase(ev["info"]["pattern"]),
        start=cs,
        end=ce,
    )
    it["options"], it["options_zh"] = TF[0], TF[1]
    it["answer"] = "False"
    it["answer_value"] = False
    f = ctl_info["features"]
    it["gain_control"] = {
        "control_window": [cs, ce],
        "control_pattern": ctl_info["pattern"],
        "control_features": f,
        "event_window": [ev["start"], ev["end"]],
        "event_pattern": ev["info"]["pattern"],
        "all_gates_off": True,
    }
    it["rationale"] = (
        f"The control window [{cs}-{ce}] is quiet: max |z| {f.get('max_abs_z')}, "
        f"level-shift {f.get('level_shift_score')}, trend {f.get('trend_score')}, "
        f"autocorrelation {f.get('seasonality_score')}, volatility ratio {f.get('volatility_ratio')}; "
        f"none of the eight gates fires, so the claim is false. The answer is positive only on the "
        f"retrieved event window [{ev['start']}-{ev['end']}] - the evidence is what makes the answer."
    )
    it["rationale_zh"] = zh(
        "control_rationale",
        cs=cs,
        ce=ce,
        max_abs_z=f.get("max_abs_z"),
        level_shift_score=f.get("level_shift_score"),
        trend_score=f.get("trend_score"),
        seasonality_score=f.get("seasonality_score"),
        volatility_ratio=f.get("volatility_ratio"),
        start=ev["start"],
        end=ev["end"],
    )
    return it


def evidence_cases(sparse, ev, rec, chain, rng, embedded, include_failure=False):
    out = [pattern_id_item(sparse, ev, rec, chain, rng)]
    det = pattern_determinant(ev["info"])
    if det["holds"]:
        out.append(gate_true_false_item(sparse, ev, rec, chain))
    if include_failure:
        out.append(failure_true_false_item(sparse, ev, rec, chain))
    if embedded:
        ctl = quiet_control_window(sparse, ev)
        if ctl is not None:
            out.append(control_true_false_item(sparse, ev, rec, chain, ctl))
    return out


def verify_cases(items, series_by_stream):
    for it in items:
        kind = it.get("case_type")
        if not kind:
            continue
        series = series_by_stream[it["stream_id"]]
        if series is None:
            raise AssertionError(f"{it['qa_id']}: stream series unavailable for verification")
        if kind == "evidence_pattern_id":
            s, e = _cur_span(it)
            got = analyze_segment(series[s : e + 1])["pattern"]
            if got != it["answer_value"]:
                raise AssertionError(f"{it['qa_id']}: pattern gold {it['answer_value']} != {got}")
        elif kind == "evidence_gate":
            s, e = _cur_span(it)
            det = pattern_determinant(analyze_segment(series[s : e + 1]))
            if not det["holds"] or it["answer"] != "True":
                raise AssertionError(f"{it['qa_id']}: gate does not hold on evidence window")
        elif kind == "evidence_failure_verdict":
            s, e = _cur_span(it)
            cat = analyze_segment(series[s : e + 1])["category"]
            gold = cat == "outlier"
            if gold != it["answer_value"]:
                raise AssertionError(f"{it['qa_id']}: failure gold {it['answer_value']} != {gold}")
        elif kind == "evidence_gain_control":
            cs, ce = it["gain_control"]["control_window"]
            info = analyze_segment(series[cs : ce + 1])
            if not _gates_clean(info) or it["answer"] != "False":
                raise AssertionError(f"{it['qa_id']}: control window not gate-clean")
            es, ee = it["gain_control"]["event_window"]
            if (
                analyze_segment(series[es : ee + 1])["pattern"]
                != it["gain_control"]["event_pattern"]
            ):
                raise AssertionError(
                    f"{it['qa_id']}: paired event window verdict does not reproduce"
                )


def _cur_span(it):
    c = next(link for link in it["evidence_chain"] if link["role"] == "current")
    return c["start"], c["end"]


def items_for_event(sparse, ev, rec, chain, rng, prediction):
    return [
        single_choice_item(sparse, ev, rec, chain, rng, prediction=prediction),
        multi_choice_item(sparse, ev, rec, chain, rng),
        true_false_item(sparse, ev, rec, chain),
        text_item(sparse, ev, rec, chain),
    ]


def build_all():
    rng = random.Random(SEED)
    sparse_streams, events_out, items = [], [], []

    u_dense, _ = build_understanding()
    r_dense, _ = build_reasoning()
    dense_specs = [(d, "synthetic", None, d["id"]) for d in u_dense]
    for d in r_dense:
        for dk in sorted({c.get("domain", "aiops") for c in d["clues"]}):
            dense_specs.append((d, dk, dk, f"{d['id']}-{dk}"))
    for dense, dk, filter_dk, sid in dense_specs:
        dense["domain_key"] = dk
        coverage_stream = dense["task"] == "understanding" or dense.get("dataset") == "MCQ2"
        k = 8 if coverage_stream else EVENTS_PER_STREAM
        sparse = build_sparse_stream(
            dense, k, BASE_TARGET, rng, domain_key=filter_dk, stream_id=sid
        )
        if sparse is None:
            continue
        for idx, ev in enumerate(sparse["events"]):
            info = ev["info"]
            etuple = EVENT_LIget(sparse["domain_key"], EVENT_LIB["synthetic"])[info["pattern"]]
            target = DOMAINS[sparse["domain_key"]]["label"]
            rec = make_event(
                sparse["id"],
                sparse["dataset"],
                sparse["domain_key"],
                SOURCE_TYPE[sparse["task"]],
                ev["start"],
                ev["end"],
                info,
                etuple,
                target,
            )
            ev["event"] = rec
            chain, _ = event_chain(sparse, ev, idx)
            rec["chain_summary"] = [
                {
                    "role": link["role"],
                    "window_kind": link.get("window_kind", ""),
                    "pattern": link["pattern"],
                    "start": link["start"],
                    "end": link["end"],
                }
                for link in chain
            ]
            events_out.append(rec)
            items.extend(items_for_event(sparse, ev, rec, chain, rng, prediction=False))
            items.extend(evidence_cases(sparse, ev, rec, chain, rng, embedded=True))
        _neg = negative_item(sparse, rng)
        if _neg is not None:
            items.append(_neg)
        sparse_streams.append(sparse)

    p_dense, _ = build_prediction()

    for dense in p_dense:
        if "derived" not in dense["id"]:
            continue
        dk = "synthetic" if "tsqa" in dense["id"] else "aiops"
        series = dense["series"]
        anchors = sorted(dense["clues"], key=lambda c: (c["start"], c["end"]))
        if not anchors:
            continue
        sparse = {
            "id": dense["id"],
            "task": "prediction",
            "dataset": dense["dataset"],
            "domain_key": dk,
            "length": len(series),
            "series": series,
            "var_desc": DOMAINS[dk]["label"],
            "baseline": {
                "mu": "",
                "sigma": "",
                "source": "constructed_flat_stationary_gaussian_with_real_events",
            },
            "events": [],
            "regime": (0, min(REGIME_LEN, anchors[0]["start"]) - 1),
        }
        for idx, a in enumerate(anchors):
            s, e = a["start"], min(a["end"], len(series) - 1)
            info = analyze_segment(series[s : e + 1])
            etuple = EVENT_LIB[dk][info["pattern"]]
            rec = make_event(
                sparse["id"],
                sparse["dataset"],
                dk,
                SOURCE_TYPE["prediction"],
                s,
                e,
                info,
                etuple,
                DOMAINS[dk]["label"],
                phrase=True,
            )
            ev = {"start": s, "end": e, "info": info, "event": rec}
            sparse["events"].append(ev)
            chain, _ = event_chain(sparse, ev, idx)
            rec["chain_summary"] = [
                {
                    "role": link["role"],
                    "window_kind": link.get("window_kind", ""),
                    "pattern": link["pattern"],
                    "start": link["start"],
                    "end": link["end"],
                }
                for link in chain
            ]
            events_out.append(rec)
            items.extend(items_for_event(sparse, ev, rec, chain, rng, prediction=False))
            items.extend(
                evidence_cases(sparse, ev, rec, chain, rng, embedded=True, include_failure=True)
            )
        _neg = negative_item(sparse, rng)
        if _neg is not None:
            items.append(_neg)
        sparse_streams.append(sparse)

    for dense in p_dense:
        if dense.get("stream_kind") != "untouched_real":
            continue
        dk = PREDICTION_SPECS.get(dense["dataset"], (dense.get("domain", "synthetic"),))[0]
        series = dense["series"]
        anchors = sorted(dense["clues"], key=lambda c: (c["start"], c["end"]))
        if not anchors:
            continue
        sparse = {
            "id": dense["id"],
            "task": "prediction",
            "dataset": dense["dataset"],
            "domain_key": dk,
            "length": len(series),
            "series": series,
            "var_desc": dense.get("domain", ""),
            "baseline": {"mu": "", "sigma": "", "source": "untouched_real_timeseries"},
            "events": [],
            "regime": (0, min(REGIME_LEN, anchors[0]["start"]) - 1),
        }
        for idx, a in enumerate(anchors):
            s, e = a["start"], min(a["end"], len(series) - 1)
            info = analyze_segment(series[s : e + 1])
            etuple = EVENT_LIget(dk, EVENT_LIB["synthetic"]).get(
                info["pattern"], EVENT_LIB["synthetic"][info["pattern"]]
            )
            rec = make_event(
                sparse["id"],
                dense["dataset"],
                dk,
                SOURCE_TYPE["prediction"],
                s,
                e,
                info,
                etuple,
                DOMAINS.get(dk, DOMAINS["synthetic"])["label"],
                phrase=True,
            )
            ev = {"start": s, "end": e, "info": info, "event": rec}
            sparse["events"].append(ev)
            chain, _ = event_chain(sparse, ev, idx)
            rec["chain_summary"] = [
                {
                    "role": link["role"],
                    "window_kind": link.get("window_kind", ""),
                    "pattern": link["pattern"],
                    "start": link["start"],
                    "end": link["end"],
                }
                for link in chain
            ]
            events_out.append(rec)
            items.extend(items_for_event(sparse, ev, rec, chain, rng, prediction=True))
            items.extend(evidence_cases(sparse, ev, rec, chain, rng, embedded=True))
        _neg = negative_item(sparse, rng)
        if _neg is not None:
            items.append(_neg)
        sparse_streams.append(sparse)

    series_by_stream = {s["id"]: s["series"] for s in sparse_streams}
    verify_cases(items, series_by_stream)

    return sparse_streams, events_out, items


EVALUATION = [
    {
        "id": "quality",
        "title": "Headline interaction metrics (aligned with STREAMTSI-34K)",
        "metrics": [
            {
                "name": "SC - Semantic Correctness (Understanding)",
                "formula": "SC = #correct / N on pattern-identification single-choice items (0-100)",
                "rationale": "Paper-aligned level-1 metric: does the model correctly understand the current window temporal pattern; report Acc and option-class Macro-F1.",
            },
            {
                "name": "IFR - Instruction/Evidence-Chain Fulfilment Rate (Reasoning)",
                "formula": "IFR = #(predicted evidence-option set == gold set) / N (multi-choice set EM)",
                "rationale": "Paper-aligned level-2 fulfilment metric: a reasoning turn is fulfilled only when ALL supporting historical/proximal clues are selected.",
            },
            {
                "name": "CEHR - Correct Event Hit Rate (Prediction)",
                "formula": "CEHR = Ncorrect / NUGA over prediction query points (positive events correctly forecast)",
                "rationale": "Paper-aligned proactive level-3 metric: how many real target events within the next 24 points are correctly called in advance.",
            },
            {
                "name": "Trigger Precision / Recall / F1 / NQ-F1 (proactive triggering)",
                "formula": "P=TP/(TP+FP), R=TP/(TP+FN), F1 harmonic mean; NQ-F1 also credits correctly staying silent on no-event windows",
                "rationale": "Paper Table 2 metrics: balances alerting against over-triggering; NQ-F1 penalises models that either spam or suppress responses.",
            },
        ],
    },
    {
        "id": "grounding",
        "title": "Evidence grounding and long-term memory",
        "metrics": [
            {
                "name": "Evidence-window Retrieval Recall@1 / IoU",
                "formula": "fraction of cited windows matching a gold evidence-chain window with IoU >= 0.5",
                "rationale": "Separates lucky answers from answers grounded on the correct time ranges; credit requires the right windows, not just the right letter.",
            },
            {
                "name": "HAD - History Ablation Drop",
                "formula": "Acc(full historical-proximal-current chain) - Acc(historical link masked or time-shuffled)",
                "rationale": "Directly measures how much answers truly rely on long-term memory; a valid streaming-memory benchmark should drive this well above 0.",
            },
        ],
    },
    {
        "id": "reliability",
        "title": "Calibration and aggregate reporting",
        "metrics": [
            {
                "name": "ECE-10 / Brier Score",
                "formula": "10-bin expected calibration error ; mean (p-y)^2",
                "rationale": "Confidence must be trustworthy in operational alerting.",
            },
            {
                "name": "Task x Format Macro Score (3 x 4 cells)",
                "formula": "macro mean over 3 tasks x 4 answer formats = 12 cells; single-turn and multi-turn reported separately",
                "rationale": "Prevents strong performance on one cell from masking weakness elsewhere; matches the paper single-turn / multi-turn split.",
            },
        ],
    },
    {
        "id": "efficiency",
        "title": "Real-time interaction efficiency (paper Section 5)",
        "metrics": [
            {
                "name": "TTFT - Time To First Token (ms)",
                "formula": "elapsed time from stream window arrival to the first generated token",
                "rationale": "Lower is better; first-token latency governs how quickly an agent reacts online.",
            },
            {
                "name": "Tcomp - Completion Latency (ms)",
                "formula": "elapsed time from arrival to the full response being ready",
                "rationale": "End-to-end latency of one interaction turn under streaming input.",
            },
            {
                "name": "Mean Stall Time / Step and Time per Step (ms)",
                "formula": "mean duration the stream stalls waiting for the model ; mean processing time per streamed step",
                "rationale": "Quantifies stream continuity and per-step compute cost.",
            },
            {
                "name": "Speedup over the sequential reference",
                "formula": "T_reference / T_model on the same streamed episode",
                "rationale": "Paper headline efficiency result (up to 2.15x): rewards concurrent encoding and generation.",
            },
        ],
    },
]

_EVAL_ZH = {group["id"]: group for group in load_config("evaluation_zh.json")}
for _group in EVALUATION:
    _src = _EVAL_ZH[_group["id"]]
    _group["title_zh"] = _src["title_zh"]
    for _metric, _zh in zip(_group["metrics"], _src["metrics"]):
        _metric["name_zh"] = _zh["name_zh"]
        _metric["formula_zh"] = _zh["formula_zh"]
        _metric["rationale_zh"] = _zh["rationale_zh"]

DEPLOYMENT = [
    {
        "id": "ingest",
        "title": "Stream ingestion",
        "items": [
            "Sliding windows of 128 points with stride 64; prediction horizon 24 points (aligned with the TimeCAP setup).",
            "Inputs arrive as ordered JSONL / Kafka records; a Redis or on-disk ring buffer retains the long raw history.",
            "Per stream, a stationary baseline (median of segment medians; median-MAD scale) is stored; all event thresholds are defined relative to it.",
        ],
    },
    {
        "id": "perception",
        "title": "Perception agent (lightweight time-series LLM)",
        "items": [
            "Computes max |z|, level-shift score, trend score, peak autocorrelation and first/second-half volatility ratio.",
            "Labels the 8-pattern ontology with the priority cascade Outlier > Trend > Seasonality > Volatility.",
            "Emits pattern blocks only when salience thresholds fire (|z| >= 3.5, level shift >= 1.2, |trend| >= 1.0, ...), keeping real streams quiet.",
        ],
    },
    {
        "id": "memory",
        "title": "Long-term memory",
        "items": [
            "Pattern blocks persist in long-term memory; retrieval keys are time gap to the anchor, pattern category and priority.",
            "Each answer assembles a historical -> proximal -> current chain; far-history events are retained under compaction.",
            "Stored fields mirror the dataset schema (window range, pattern, measured signature, event record).",
        ],
    },
    {
        "id": "reasoning",
        "title": "Reasoning agent (strong LLM)",
        "items": [
            "Receives the evidence chain and the scenario event library, then emits strict gradeable JSON.",
            "Output schema: answer, selected option letters, cited evidence windows, confidence and a concise report.",
            "Domain vocabulary is fixed per dataset scenario (weather / finance / healthcare / AIOps / database / traffic / social / ads).",
        ],
    },
    {
        "id": "serving",
        "title": "Serving and evaluation harness",
        "items": [
            "FastAPI + WebSocket (or gRPC) streaming endpoint; Docker / Kubernetes autoscaling on window lag.",
            "Dataset splits are stream-disjoint (60/20/20); generation is deterministic (seed 20261007) and fully reproducible.",
            "The offline harness replays JSONL in arrival order and computes all metrics above, including history-ablation runs.",
        ],
    },
    {
        "id": "monitoring",
        "title": "Drift and safety monitoring",
        "items": [
            "PSI / KS checks against the stored baseline regime; threshold breaches trigger re-baselining review.",
            "Calibration dashboards (ECE / Brier) and missed-event review queues run continuously.",
            "Low-confidence predictions are routed to human review before any operational action is taken.",
        ],
    },
]

CONSTRUCTION_NOTES = [
    "Event windows are real measured source segments (TSQA labelled segments; AIOps/NAB/Oracle/WeatherQA/MCQ2 operational windows) or real TimeCAP ground-truth query points.",
    "Quiet runs are stationary Gaussian baselines matched to each source pool's robust centre (median of medians) and scale (median MAD), tail-clipped at |z|=2.5 to emulate routine operation; parameters and seed 20261007 are recorded per stream.",
    "Embedded streams carry up to 3 non-overlapping clue events each (8 on the dense understanding stream and on the MCQ2 coverage stream, one re-measured event per temporal pattern), separated by >= 320 quiet points; TimeCAP streams are untouched real series with their original ~1-3 labels over up to 45,216 points.",
    "Events are anchored with family-interleaved coverage of the eight temporal patterns; both volatility directions are localised as real measured sub-windows (only the volatility gate fires) so every pattern family has evidence-bound episodes.",
    "Every pattern maps to exactly one concrete scenario event whose description incorporates the window's measured signature; one negative no-event item is added per stream.",
    "Rule-graded evidence items bind their gold answer to a re-measurable function of the cited window (8-pattern verdict, the fired salience gate, or the outlier-gate failure rule); each is paired with a quiet control window on which all eight gates are verified off, proving the answer needs the evidence.",
]


HISTORY_BINS = [
    (0, 128, "<=128"),
    (129, 512, "129-512"),
    (513, 2048, "513-2048"),
    (2049, 10**12, ">2048"),
]


def build_episodes(items):
    groups, order = {}, []
    for it in items:
        cur = next(
            (link for link in it.get("evidence_chain", []) if link.get("role") == "current"), None
        )
        if cur is None:
            continue
        key = (it["stream_id"], cur["start"], cur["end"])
        ep = groups.get(key)
        if ep is None:
            ep = {
                "episode_id": f"ep-{it['stream_id']}-{cur['start']}",
                "task": it["task"],
                "stream_id": it["stream_id"],
                "dataset": it.get("dataset", ""),
                "domain": it.get("domain", ""),
                "anchor": [cur["start"], cur["end"]],
                "event_flag": int(it.get("event_flag", 1)),
                "pattern": cur.get("pattern", ""),
                "category": cur.get("category", ""),
                "history_span": int(it.get("history_span", 0) or 0),
                "items": 0,
                "formats": [],
                "case_types": [],
            }
            groups[key] = ep
            order.append(key)
        it["episode_id"] = ep["episode_id"]
        ep["items"] += 1
        fmt = it.get("answer_format")
        if fmt and fmt not in ep["formats"]:
            ep["formats"].append(fmt)
        ct = it.get("case_type", "base")
        if ct not in ep["case_types"]:
            ep["case_types"].append(ct)
    return [groups[k] for k in order]


def episode_stats(episodes, items, sparse_streams):
    by_task = {}
    pat_by_task = {}
    hist = {}
    for ep in episodes:
        t = ep["task"]
        by_task[t] = by_task.get(t, 0) + 1
        pat_by_task.setdefault(t, {})
        pat_by_task[t][ep["pattern"]] = pat_by_task[t].get(ep["pattern"], 0) + 1
        hist[ep["items"]] = hist.get(ep["items"], 0) + 1
    positive = sum(1 for e in episodes if e["event_flag"] == 1)
    n_items = [e["items"] for e in episodes]
    history_bins = {label: 0 for _, _, label in HISTORY_BINS}
    for it in items:
        span = int(it.get("history_span", 0) or 0)
        for lo, hi, label in HISTORY_BINS:
            if lo <= span <= hi:
                history_bins[label] += 1
                break

    def stream_kind(s):
        src = s["baseline"].get("source", "")
        if "untouched_real" in src:
            return "untouched_real"
        if "constructed" in src:
            return "constructed_real_event"
        if s["task"] == "understanding":
            return "embedded_benchmark"
        return "embedded_real_event"

    streams_table = []
    for s in sparse_streams:
        eps = [e for e in episodes if e["stream_id"] == s["id"]]
        streams_table.append(
            {
                "id": s["id"],
                "task": s["task"],
                "dataset": s["dataset"],
                "domain": s["domain_key"],
                "kind": stream_kind(s),
                "length": s["length"],
                "events": len(s.get("events", [])),
                "episodes": len(eps),
                "positive_episodes": sum(1 for e in eps if e["event_flag"] == 1),
                "items": sum(e["items"] for e in eps),
            }
        )
    return {
        "total_episodes": len(episodes),
        "episodes_by_task": by_task,
        "positive_episodes": positive,
        "control_episodes": len(episodes) - positive,
        "questions_per_episode": {
            "min": min(n_items) if n_items else 0,
            "max": max(n_items) if n_items else 0,
            "avg": round(sum(n_items) / len(n_items), 2) if n_items else 0,
            "histogram": {str(k): hist[k] for k in sorted(hist)},
        },
        "episodes_by_pattern_task": pat_by_task,
        "history_span_bins": history_bins,
        "total_points": sum(s["length"] for s in sparse_streams),
        "streams_table": streams_table,
    }


def write_outputs(sparse_streams, events, items):
    os.makedirs(OUT_DIR, exist_ok=True)
    episodes = build_episodes(items)
    stats = episode_stats(episodes, items, sparse_streams)
    with open(os.path.join(OUT_DIR, "episodes.jsonl"), "w", encoding="utf-8") as fh:
        for ep in episodes:
            fh.write(json.dumps(ep, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT_DIR, "events.jsonl"), "w", encoding="utf-8") as fh:
        for e in events:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT_DIR, "streams.jsonl"), "w", encoding="utf-8") as fh:
        for s in sparse_streams:
            fh.write(
                json.dumps(
                    {
                        "id": s["id"],
                        "task": s["task"],
                        "dataset": s["dataset"],
                        "domain": s["domain_key"],
                        "length": s["length"],
                        "series": s["series"],
                        "baseline_source": s["baseline"].get("source", ""),
                        "regime": list(s["regime"]),
                        "events": [
                            {
                                "start": e["start"],
                                "end": e["end"],
                                "pattern": e["info"]["pattern"],
                                "category": e["info"]["category"],
                            }
                            for e in s["events"]
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    with open(os.path.join(OUT_DIR, "items.jsonl"), "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    csv_fields = [
        "qa_id",
        "task",
        "episode_id",
        "event_id",
        "stream_id",
        "dataset",
        "domain",
        "answer_format",
        "event_flag",
        "question",
        "options",
        "answer",
        "answer_value",
        "keywords",
        "requires_history",
        "history_span",
    ]
    with open(os.path.join(OUT_DIR, "items.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        for it in items:
            row = dict(it)
            for k in ("options", "answer_value", "keywords"):
                row[k] = json.dumps(it.get(k), ensure_ascii=False)
            w.writerow(row)

    by_task, by_format = {}, {}
    for it in items:
        by_task[it["task"]] = by_task.get(it["task"], 0) + 1
        by_format[it["answer_format"]] = by_format.get(it["answer_format"], 0) + 1
    total_points = sum(s["length"] for s in sparse_streams)
    event_points = sum(e["end"] - e["start"] + 1 for e in events)

    manifest = {
        "generated_at": "2026-10-15",
        "language": "bilingual (en + zh item stems, options, answers, event text)",
        "seed": SEED,
        "total_items": len(items),
        "total_episodes": stats["total_episodes"],
        "total_events": len(events),
        "total_streams": len(sparse_streams),
        "event_window_density_pct": round(100.0 * event_points / max(1, total_points), 3),
        "by_task": by_task,
        "by_format": by_format,
        "episode_stats": stats,
        "construction": CONSTRUCTION_NOTES,
        "evaluation": EVALUATION,
        "deployment": DEPLOYMENT,
    }
    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    payload = {
        "generated_at": manifest["generated_at"],
        "language": "bilingual",
        "meta": {
            "total": len(items),
            "events": len(events),
            "streams": len(sparse_streams),
            "density_pct": manifest["event_window_density_pct"],
            "by_task": by_task,
            "by_format": by_format,
            "episode_stats": stats,
            "episodes": episodes,
            "construction": CONSTRUCTION_NOTES,
        },
        "evaluation": EVALUATION,
        "deployment": DEPLOYMENT,
        "tasks": {},
    }
    for task in ("understanding", "reasoning", "prediction"):
        task_items = [it for it in items if it["task"] == task]
        payload["tasks"][task] = {"count": len(task_items), "items": task_items}
    os.makedirs(VIZ_ASSETS, exist_ok=True)
    with open(os.path.join(VIZ_ASSETS, "qa_realcore.js"), "w", encoding="utf-8") as fh:
        fh.write("window.STREAM_QA = ")
        json.dump(payload, fh, ensure_ascii=False)
        fh.write(";\n")
    return manifest


def main():
    random.seed(SEED)
    print("Building sparse event-grounded streaming QA dataset (English) ...")
    streams, events, items = build_all()
    manifest = write_outputs(streams, events, items)
    print(f"  streams : {manifest['total_streams']}")
    print(
        f"  events  : {manifest['total_events']} (density {manifest['event_window_density_pct']}%)"
    )
    print(f"  items   : {manifest['total_items']}")
    print(f"  by task : {manifest['by_task']}")
    print(f"  by fmt  : {manifest['by_format']}")
    print(f"  outputs : {OUT_DIR} + {os.path.join(VIZ_ASSETS, 'qa_realcore.js')}")


if __name__ == "__main__":
    main()
