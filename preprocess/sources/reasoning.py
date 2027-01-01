import ast
import json
import os
import random
import re

from ..clues.patterns import (
    analyze_segment,
    gates_fire,
    parse_series,
    pattern_determinant,
    stdev,
)
from ..clues.clues import bilingual_event, clue_summary
from ..config import AIOPS_CHANNELS, PATTERN_ZH, PATTERNS, SEED, fill, load_config, source_csv
from .streams import (
    assemble_channels,
    flat_row,
    load_rows,
    make_clue,
    pattern_strength,
    qa_gain,
    select_outliers_first,
    stream_record,
)

_TEMPLATES = load_config("qa_templates.json")

__all__ = [
    "NAB_METRIC_RE",
    "MULTI_METRIC_RE",
    "parse_task_tags",
    "nab_context",
    "domain_for_source",
    "split_metrics",
    "mcq_scenario",
    "mcq_answer",
    "infer_reasoning_type",
    "single_gate_subwindows",
    "augment_pattern_candidates",
    "build_reasoning",
]


NAB_METRIC_RE = re.compile(r'This time series is "([^"]+)" from ([^,]+?) with length')
MULTI_METRIC_RE = re.compile(r'"([^"]+)" is a time series with length of (\d+)')


def parse_task_tags(raw):
    try:
        v = json.loads(raw)
        return v if isinstance(v, list) else [str(raw)]
    except (json.JSONDecodeError, TypeError):
        return [str(raw)]


def nab_context(question):
    m = NAB_METRIC_RE.search(question or "")
    if not m:
        return None, None
    return m.group(1).strip(), m.group(2).strip()


def domain_for_source(metric, source):
    s = f"{metric or ''} {source or ''}".lower()
    if "oracle" in s or "tbs_used" in s or "contention" in s:
        return "database"
    if "taxi" in s or "traffic" in s or "travel" in s:
        return "traffic"
    if "twitter" in s or "mention" in s:
        return "social"
    if "advert" in s or "cpm" in s or "cpc" in s or "impression" in s:
        return "ads"
    return "aiops"


def split_metrics(seg, question):
    specs = MULTI_METRIC_RE.findall(question or "")
    if not specs:
        return []
    if sum(int(length) for _, length in specs) != len(seg):
        return []
    out, cur = [], 0
    for mname, ln in specs:
        ln = int(ln)
        out.append((mname.strip(), seg[cur : cur + ln]))
        cur += ln
    return out


def mcq_scenario(question):
    q = (question or "").lower()
    if "temperature" in q or "degrees celsius" in q or "efficiency loss" in q:
        return "the simulated temperature/efficiency series"
    if "black friday" in q or "usage" in q or "seasonal peak" in q:
        return "the simulated usage series"
    if "daynight" in q or "day-night" in q or "daily" in q:
        return "the simulated daily-cycle series"
    return "the paired simulated series"


def mcq_answer(row):
    raw = str(row.get("Answer") or "").strip()
    try:
        opts = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw
    try:
        idx = int(float(row.get("Label")))
    except (TypeError, ValueError):
        return raw
    if isinstance(opts, (list, tuple)) and 0 <= idx < len(opts):
        return str(opts[idx]).strip()
    return raw


def infer_reasoning_type(tags, question):
    tl = [str(t).lower() for t in tags]
    q = (question or "").lower()
    if any("mcq2" in t for t in tl):
        return "comparison"
    if any("causal" in t for t in tl):
        return "causal"
    if any("deductive" in t for t in tl):
        return "deductive"
    if any("inductive" in t for t in tl):
        return "inductive"
    if any(k in q for k in ["what might have occurred", "what could explain", "likely caused by"]):
        return "causal"
    if any(k in q for k in ["should", "answer yes", "yes/no", "true or false"]):
        return "deductive"
    return "inductive"


REASONING_SPECS = [
    ("AIOps", "AIOps.csv", "cloud-service KPI monitoring", False),
    ("NAB", "NAB.csv", "real-world operational series (server/DB/traffic/social/ads)", False),
    ("Oracle", "Oracle.csv", "Oracle database monitoring", True),
    ("WeatherQA", "WeatherQA.csv", "meteorological station monitoring", True),
    ("MCQ2", "MCQ2.csv", "simulated usage comparison", False),
]


def _channel_name(raw, fallback):
    name = re.sub(r"\s+", "_", (raw or "").strip().lower())[:24]
    name = re.sub(r"[^0-9a-z_]+", "", name).strip("_")
    return name or fallback


def _reasoning_candidate(name, r, idx=0):
    seg = parse_series(r.get("Series", ""))
    if not seg:
        return None
    question = (r.get("Question") or "").strip()
    answer = str(r.get("Answer") or "").strip()
    tags = parse_task_tags(r.get("Task", ""))
    rtype = infer_reasoning_type(tags, question)

    if name in ("Oracle", "WeatherQA"):
        dom_key = "database" if name == "Oracle" else "weather_station"
        metrics = split_metrics(seg, question)
        if not metrics:
            return None
        analyzed = [(mn, sub, analyze_segment(sub)) for mn, sub in metrics]
        best_name, _, info = min(
            analyzed, key=lambda t: (t[2]["priority"], -t[2]["features"].get("max_abs_z", 0.0))
        )
        channels = {_channel_name(mn, f"metric_{i}"): sub for i, (mn, sub) in enumerate(metrics)}
        best_var = _channel_name(best_name, "metric_0")
        desc = f"the {name} monitoring window ({len(metrics)} metrics)"
        return {
            "dom_key": dom_key,
            "channels": channels,
            "variable": best_var,
            "metric_name": best_name,
            "info": info,
            "question": question,
            "answer": answer,
            "rtype": rtype,
            "tags": tags,
            "desc": desc,
            "pattern": info["pattern"],
            "row": r,
        }

    if name == "MCQ2":
        dom_key = "usage"
        half = max(8, len(seg) // 2)
        seg_a, seg_b = seg[:half], seg[half : half + half]
        channels = {"scenario_a_original": seg_a, "scenario_b_updated": seg_b}
        ia, ib = analyze_segment(seg_a), analyze_segment(seg_b)
        info, variable = (
            (ia, "scenario_a_original")
            if (ia["priority"], ia["features"].get("max_abs_z", 0))
            >= (ib["priority"], ib["features"].get("max_abs_z", 0))
            else (ib, "scenario_b_updated")
        )
        return {
            "dom_key": dom_key,
            "channels": channels,
            "variable": "scenario_a_original / scenario_b_updated",
            "info": info,
            "question": question,
            "answer": mcq_answer(r),
            "rtype": rtype,
            "tags": tags,
            "desc": mcq_scenario(question),
            "pattern": info["pattern"],
            "row": r,
            "halves": (ia, ib),
        }

    if name == "NAB":
        metric, source = nab_context(question)
        dom_key = domain_for_source(metric, source)
        var_name = _channel_name(metric, f"nab_metric_{idx}")
        info = analyze_segment(seg)
        desc = (
            f'the "{metric}" series from {source}' if metric else "the monitored operational series"
        )
        return {
            "dom_key": dom_key,
            "channels": {var_name: seg},
            "variable": var_name,
            "metric_name": metric or var_name,
            "source_system": source,
            "info": info,
            "question": question,
            "answer": answer,
            "rtype": rtype,
            "tags": tags,
            "desc": desc,
            "pattern": info["pattern"],
            "row": r,
        }

    info = analyze_segment(seg)
    var_name = f"kpi_{(idx % AIOPS_CHANNELS) + 1:02d}"
    return {
        "dom_key": "aiops",
        "channels": {var_name: seg},
        "variable": var_name,
        "metric_name": var_name,
        "info": info,
        "question": question,
        "answer": answer,
        "rtype": rtype,
        "tags": tags,
        "desc": "the cloud-service KPI stream",
        "pattern": info["pattern"],
        "row": r,
    }


VOL_SCAN_SIZES = (64, 128, 256)
VOL_MIN_HALF_SHARE = 0.15


def single_gate_subwindows(seg):
    hits = []
    for w in VOL_SCAN_SIZES:
        if len(seg) < w:
            continue
        step = max(8, w // 4)
        half = w // 2
        for st in range(0, len(seg) - w + 1, step):
            sub = seg[st : st + w]
            full_sd = stdev(sub)
            if full_sd <= 1e-12:
                continue
            fh_sd, sh_sd = stdev(sub[:half]), stdev(sub[half:])
            info = analyze_segment(sub)
            pat = info["pattern"]
            if (
                pat in ("increased volatility", "decreased volatility")
                and min(fh_sd, sh_sd) / full_sd < VOL_MIN_HALF_SHARE
            ):
                continue
            fired = gates_fire(info)
            if not fired.get(pat):
                continue
            if sum(1 for v in fired.values() if v) != 1:
                continue
            hits.append((st, sub, info))
    return hits


PATTERN_SCAN_CAP_PER_KIND = 8


def augment_pattern_candidates(candidates, cap_per_pattern=PATTERN_SCAN_CAP_PER_KIND):
    ranked = {p: [] for p in PATTERNS}
    for cand in candidates:
        for ch_name, ch_seg in cand.get("channels", {}).items():
            for st, sub, info in single_gate_subwindows(ch_seg):
                strength = pattern_strength(info)
                ranked[info["pattern"]].append((-strength, cand, ch_name, st, sub, info))
    extra = []
    for pat, arr in ranked.items():
        arr.sort(key=lambda t: (t[0], t[3]))
        used = {}
        taken = 0
        for _, cand, ch_name, st, sub, info in arr:
            if taken >= cap_per_pattern:
                break
            en = st + len(sub) - 1
            spans = used.setdefault((id(cand), ch_name), [])
            if any(not (en < a or st > b) for a, b in spans):
                continue
            spans.append((st, en))
            aug = dict(cand)
            aug["channels"] = {ch_name: sub}
            aug["variable"] = ch_name
            aug["info"] = info
            aug["pattern"] = pat
            aug["subwindow"] = True
            aug.pop("halves", None)
            extra.append(aug)
            taken += 1
    return extra


def build_reasoning(seed=SEED):
    rng = random.Random(seed)
    streams, flat = [], []

    for name, csv_name, domain_label, _ in REASONING_SPECS:
        path = source_csv(name, csv_name)
        if not os.path.exists(path):
            continue
        rows = load_rows(path)
        candidates = [
            c for c in (_reasoning_candidate(name, r, i) for i, r in enumerate(rows)) if c
        ]
        if not candidates:
            continue
        candidates.extend(augment_pattern_candidates(candidates))

        chosen = select_outliers_first(candidates, len(candidates), rng)
        if name == "AIOps":
            for i, c in enumerate(chosen):
                new = f"kpi_{(i % AIOPS_CHANNELS) + 1:02d}"
                old = next(iter(c["channels"]))
                if old != new:
                    c["channels"] = {new: c["channels"][old]}
                c["variable"] = new
                c["metric_name"] = new
        for i, c in enumerate(chosen):
            c["_order"] = i

        outputs, positions, baseline = assemble_channels(chosen, rng)
        var_primary = next(iter(chosen[0]["channels"]))
        sid = f"reasoning-{name.lower()}"
        stream = stream_record(
            sid,
            "reasoning",
            name,
            domain_label,
            outputs,
            positions,
            baseline,
            var_primary=var_primary,
        )
        stream["windowing"]["num_windows"] = len(stream["windowing"]["axis"])

        for cand, (s, e) in zip(chosen, positions):
            dk = cand["dom_key"]
            active = cand["variable"].split(" / ")[0]
            info = analyze_segment(outputs[active][s : e + 1])
            if cand.get("halves"):
                ia, ib = cand["halves"]
                if (ia["priority"], ia["features"].get("max_abs_z", 0)) >= (
                    ib["priority"],
                    ib["features"].get("max_abs_z", 0),
                ):
                    info, active = ia, "scenario_a_original"
                else:
                    info, active = ib, "scenario_b_updated"
            pattern = info["pattern"]
            event_bi = bilingual_event(dk, pattern)
            src_q, src_a = cand["question"], cand["answer"]
            variable = cand["variable"]
            q_en = (
                f"Event window [{s}-{e}] on variable '{variable}' "
                f"({event_bi['en']}; {PATTERN_ZH[pattern]}). Using ONLY the evidence in "
                f"this window, answer the original operational question: {src_q}"
            )
            a_en = src_a
            q_zh = fill(
                _TEMPLATES,
                "reasoning_question",
                variable=variable,
                start=s,
                end=e,
                event=event_bi["zh"],
                pattern=PATTERN_ZH[pattern],
            )
            a_zh = fill(
                _TEMPLATES,
                "reasoning_answer",
                event=event_bi["zh"],
                answer=src_a[:120],
            )
            gain = qa_gain("reasoning", PATTERN_ZH[pattern])
            extra = {
                "domain": dk,
                "capabilities": json.dumps(cand["tags"], ensure_ascii=False),
                "summary": clue_summary(dk, cand["desc"], pattern, info["stats"], s, e),
                "source_question": src_q,
                "source_answer": src_a,
                "ground_truth_label": str(cand["row"].get("Label") or "").strip(),
                "answer_evidence": {
                    "window": [s, e],
                    "variable": active,
                    "event_en": event_bi["en"],
                    "event_zh": event_bi["zh"],
                    "pattern_en": pattern,
                    "pattern_zh": PATTERN_ZH[pattern],
                    "determinant": pattern_determinant(info),
                },
                "source": name,
                "subwindow": bool(cand.get("subwindow")),
            }
            clue = make_clue(
                f"{sid}-c{len(stream['clues'])}",
                variable,
                s,
                e,
                info,
                dk,
                "reasoning",
                q_en,
                q_zh,
                a_en,
                a_zh,
                event_bi,
                1,
                gain,
                reasoning_type=cand["rtype"],
                extra=extra,
            )
            stream["clues"].append(clue)
            flat.append(flat_row(sid, name, clue))
        stream["event_count"] = len(stream["clues"])
        streams.append(stream)
    return streams, flat
