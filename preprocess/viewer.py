import math

from .config import (
    load_config,
    BACKGROUND_PATTERN,
    BACKGROUND_PATTERN_ZH,
    CATEGORY_PRIORITY,
    DENSE_PATTERN,
    DENSE_PATTERN_ZH,
    EVENT_DENSITY_TARGET,
    PATTERN_CATEGORY,
    PATTERN_ZH,
    PATTERNS,
    WINDOW_SIZE,
    WINDOW_STRIDE,
)

__all__ = [
    "RESEARCH",
    "TASK_META",
    "VIEW_POINTS",
    "FOCUS_PAD",
    "downsample",
    "clue_variables",
    "focus_tile",
    "build_viz_payload",
]


RESEARCH = load_config("viewer_research.json")


TASK_META = {
    "understanding": {
        "task": "understanding",
        "title": "Temporal Understanding",
        "description": "ONE dense univariate understanding-tsqa stream: two real "
        "labelled benchmark segments and one ChatTS-style synthetic "
        "component per pattern x length cell (8 patterns x 4 lengths "
        "{64,128,256,512} x 3 = 96 time-pattern intervals, 23,040 "
        "points; global view exceeds 20,833 timesteps), interleaved so "
        "the eight patterns are uniformly distributed. These intervals "
        "are pure temporal PATTERNS (no semantic event information) and "
        "are therefore NOT counted as clue events; each interval is a "
        "bilingual pattern-identification item anchored to its exact "
        "interval, validating streaming detection across patterns and "
        "lengths. A sliding axis selects the displayed window.",
        "sources": ["understanding-tsqa"],
    },
    "reasoning": {
        "task": "reasoning",
        "title": "Temporal Reasoning",
        "description": "ONE multivariate stream per ChatTS/MCQ2 dataset (AIOps: 6 KPI "
        "channels; NAB: named metric channels across operational domains; "
        "Oracle: up to 36 DB-metric channels; WeatherQA: 17 station metrics; "
        "MCQ2: original/updated paired channels), carrying 66 embedded REAL "
        "events selected strongest-first from the audited source pools. "
        "Salient bilingual events occupy ~8% of the timeline; the other ~92% "
        "is near-flat quiet baseline containing none of the eight patterns. "
        "Every clue is anchored to its event window + variable and carries a "
        "measured answer_evidence determinant (feature, value, gate) so its "
        "verdict is reproducible by re-measuring that exact window.",
        "sources": ["AIOps", "NAB", "Oracle", "WeatherQA", "MCQ2"],
    },
    "prediction": {
        "task": "prediction",
        "title": "Event Prediction",
        "description": "Six untouched real multivariate TimeCAP streams (3 weather / 2 "
        "finance / 1 healthcare) whose only events are sparse, non-overlapping "
        "verified query points with bilingual outcomes (9 points), plus two "
        "constructed multivariate monitoring streams (TSQA: 18 real labelled "
        "segments / AIOps: 3) with salient, non-overlapping sparse patterns "
        "over a near-flat quiet baseline. Constructed clues carry a measured "
        "determinant and an outlier-gated failure verdict.",
        "sources": [
            "Weather_ny",
            "Weather_sf",
            "Weather_hs",
            "Finance_sp500",
            "Finance_nikkei",
            "Healthcare_mortality",
            "TSQA (streamed)",
            "AIOps (streamed)",
        ],
    },
}


VIEW_POINTS = 2400
FOCUS_PAD = 64


def downsample(series, max_points=VIEW_POINTS):
    n = len(series)
    if n <= max_points:
        return list(series), 1
    factor = int(math.ceil(n / max_points))
    return series[::factor], factor


def clue_variables(c):
    out = []
    for part in str(c.get("variable", "primary")).split(" / "):
        part = part.strip()
        if part and part not in out:
            out.append(part)
    return out or ["primary"]


def focus_tile(stream, clue):
    s0 = max(0, clue["start"] - FOCUS_PAD)
    e1 = min(stream["length"] - 1, clue["end"] + FOCUS_PAD)
    pool = stream.get("variable_series") or {}
    values = {}
    for name in clue_variables(clue):
        col = pool.get(name)
        if col:
            values[name] = [round(float(v), 4) for v in col[s0 : e1 + 1]]
    if not values:
        return None
    return {"focus_start": s0, "focus_end": e1, "values": values}


def build_viz_payload(all_streams):
    payload = {
        "generated_at": "2026-10-07",
        "design": {
            "one_stream_per_dataset": True,
            "bilingual_events": True,
            "sparse_events": True,
            "event_density_target": EVENT_DENSITY_TARGET,
            "sliding_window": {"size": WINDOW_SIZE, "stride": WINDOW_STRIDE},
        },
        "ontology": {
            "patterns": PATTERNS,
            "patterns_zh": PATTERN_ZH,
            "category": PATTERN_CATEGORY,
            "priority": CATEGORY_PRIORITY,
            "background": {"en": BACKGROUND_PATTERN, "zh": BACKGROUND_PATTERN_ZH},
            "dense": {"en": DENSE_PATTERN, "zh": DENSE_PATTERN_ZH},
        },
        "research": sorted(RESEARCH, key=lambda r: str(r["year"])),
        "tasks": {},
    }
    for task, (streams, _flat) in all_streams.items():
        tstreams = []
        for s in streams:
            pool = s.get("variable_series") or {"primary": s["series"]}
            var_names = [
                v["name"] for v in s.get("variables", []) if v.get("name") in pool
            ] or list(pool.keys())
            cap = None if task == "understanding" else VIEW_POINTS
            view, factor = {}, 1
            for name in var_names:
                if cap is None:
                    view[name], factor = list(pool[name]), 1
                else:
                    view[name], factor = downsample(pool[name], cap)
                view[name] = [round(float(v), 4) for v in view[name]]
            clues = []
            for c in s["clues"]:
                cc = dict(c)
                cc["start"] = c["start"] // factor
                cc["end"] = max(cc["start"] + 1, c["end"] // factor)
                cc["orig_start"] = c["start"]
                cc["orig_end"] = c["end"]
                cc["event"] = c["event_bi"]["en"]
                cc["event_zh"] = c["event_bi"]["zh"]
                cc.pop("options_en", None)
                cc.pop("options_zh", None)
                if cap is not None:
                    tile = focus_tile(s, c)
                    if tile:
                        cc["focus"] = tile
                clues.append(cc)
            ts = {
                "id": s["id"],
                "task": s["task"],
                "dataset": s["dataset"],
                "domain": s.get("domain", ""),
                "stream_kind": s.get(
                    "stream_kind", "dense" if task == "understanding" else "sparse"
                ),
                "length": s["length"],
                "num_variables": len(var_names),
                "variables": var_names,
                "view_factor": factor,
                "series": view,
                "windowing": {
                    "size": s["windowing"]["size"],
                    "stride": s["windowing"]["stride"],
                    "num_windows": s["windowing"]["num_windows"],
                },
                "background_pattern": s.get("background", {}).get("pattern", ""),
                "background_pattern_zh": s.get("background", {}).get("pattern_zh", ""),
                "background_coverage": s.get("background", {}).get("coverage", ""),
                "event_count": s.get("event_count", len(clues)),
                "clues": clues,
                "num_clues": len(clues),
            }
            if task == "understanding":
                ts["size_distribution"] = s.get("size_distribution", {})
                ts["pattern_distribution"] = s.get("pattern_distribution", {})
            tstreams.append(ts)
        meta = dict(TASK_META[task])
        meta["num_streams"] = len(tstreams)
        meta["num_clues"] = sum(t["num_clues"] for t in tstreams)
        payload["tasks"][task] = {"meta": meta, "streams": tstreams}
    return payload
