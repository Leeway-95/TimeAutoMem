from ..config import PATTERN_CATEGORY, PATTERN_ZH, PATTERNS, fill, load_config
from .patterns import PATTERN_GATES, pattern_determinant

_LIB = load_config("clue_library.json")
_TEMPLATES = load_config("qa_templates.json")

__all__ = [
    "EVENT_BI",
    "OUTCOME_BI",
    "CATEGORY_PHENOMENON",
    "CATEGORY_IMPLICATION",
    "DOMAINS",
    "clue_summary",
    "bilingual_event",
    "domain_question",
    "domain_question_plain",
    "domain_question_zh",
    "pattern_phrase",
    "EVENT_LIB",
    "OUTCOME_LIB",
    "OUTCOME_DISTRACTORS",
    "SOURCE_TYPE",
    "ZH_DOMAIN_LABELS",
    "ZH_EVENTS",
    "ZH_OUTCOME_DISTRACTORS",
    "ZH_PHRASES",
    "ZH_ROLES",
    "zh_domain",
    "zh_event_parts",
    "zh_outcome_distractors",
    "zh_phrase",
    "zh_signature",
    "zh_window_clause",
    "zh_gate_clause",
]


EVENT_BI = {
    domain: {pattern: tuple(parts) for pattern, parts in rows.items()}
    for domain, rows in _LIB["event_bi"].items()
}
OUTCOME_BI = {
    domain: {label: tuple(parts) for label, parts in rows.items()}
    for domain, rows in _LIB["outcome_bi"].items()
}


def bilingual_event(domain_key, pattern):
    table = EVENT_BI.get(domain_key) or EVENT_BI["synthetic"]
    en, zh = table.get(pattern, table[PATTERNS[0]])
    return {"en": en, "zh": zh}


CATEGORY_PHENOMENON = {
    "outlier": "an abrupt excursion outside the expected band",
    "trend": "a sustained directional drift",
    "seasonality": "a repeating periodic cycle",
    "volatility": "a change in the size of the fluctuation band",
}
CATEGORY_IMPLICATION = {
    "outlier": "As an outlier it has the highest weight in the pattern hierarchy, "
    "so it dominates any trend or seasonal reading of the same window.",
    "trend": "The trend direction fixes the near-term expectation of the following window.",
    "seasonality": "Here the repeating cycle, not the absolute level, is the dominant structure.",
    "volatility": "Volatility governs how much confidence the next prediction deserves, "
    "rather than its direction.",
}

WEATHER_PHENOMENON = {
    "sudden spike outlier": "an abrupt moisture/pressure excursion of the kind produced by a frontal passage",
    "level shift outlier": "a step change of the air mass to a new baseline regime",
    "upward trend": "a sustained moistening/warming drift",
    "downward trend": "a sustained drying/cooling drift",
    "fixed seasonality": "the regular diurnal day-night cycle",
    "shifting seasonality": "a diurnal/seasonal cycle drifting in phase or amplitude",
    "increased volatility": "unsettled, rapidly fluctuating atmospheric conditions",
    "decreased volatility": "stable, uniform atmospheric conditions",
}
FINANCE_PHENOMENON = {
    "sudden spike outlier": "a one-off price shock of the kind caused by an earnings surprise or macro news",
    "level shift outlier": "a permanent re-rating to a new price baseline (policy or structural change)",
    "upward trend": "a sustained bull-market advance",
    "downward trend": "a sustained bear-market decline",
    "fixed seasonality": "a regular market cycle (quarterly earnings, monthly expiry, annual rebalancing)",
    "shifting seasonality": "a market cycle whose timing or intensity is drifting",
    "increased volatility": "volatility clustering typical of market stress",
    "decreased volatility": "compressed volatility typical of calm markets",
}
HEALTHCARE_PHENOMENON = {
    "sudden spike outlier": "a week-over-week jump consistent with outbreak onset",
    "level shift outlier": "a step change of the epidemic baseline (new strain or policy change)",
    "upward trend": "a rising epidemic wave",
    "downward trend": "a declining wave consistent with intervention or season end",
    "fixed seasonality": "the regular annual influenza season",
    "shifting seasonality": "an influenza season arriving earlier/later or more intensely than usual",
    "increased volatility": "unstable reporting or system stress",
    "decreased volatility": "a controlled, stable spread level",
}
AIOPS_PHENOMENON = {
    "sudden spike outlier": "a momentary KPI surge typical of a transient fault or bursty load",
    "level shift outlier": "a step change of the KPI baseline, typical of a deploy, scaling or capacity change",
    "upward trend": "a sustained build-up of resource pressure",
    "downward trend": "a sustained release of resource pressure",
    "fixed seasonality": "the regular diurnal workload cycle",
    "shifting seasonality": "a workload cycle drifting in phase or amplitude",
    "increased volatility": "unstable, oscillating service behaviour",
    "decreased volatility": "a stabilised service state",
}
TRAFFIC_PHENOMENON = {
    "sudden spike outlier": "a sudden congestion burst caused by an incident or a signal phase",
    "level shift outlier": "a persistent change of the road-usage baseline (new route or roadworks)",
    "upward trend": "traffic building up",
    "downward trend": "traffic clearing",
    "fixed seasonality": "the regular daily commute cycle",
    "shifting seasonality": "the commute cycle spreading or shifting",
    "increased volatility": "stop-and-go congestion",
    "decreased volatility": "free-flowing traffic",
}
SOCIAL_PHENOMENON = {
    "sudden spike outlier": "a burst of public attention driven by news or an earnings event",
    "level shift outlier": "a sustained change of the baseline chatter level",
    "upward trend": "growing public attention",
    "downward trend": "waning public attention",
    "fixed seasonality": "a regular posting/mention rhythm",
    "shifting seasonality": "the mention rhythm shifting with event timing",
    "increased volatility": "unsettled, event-driven chatter",
    "decreased volatility": "calm baseline chatter",
}
ADS_PHENOMENON = {
    "sudden spike outlier": "a one-off auction cost shock",
    "level shift outlier": "a step change to a new cost baseline after re-targeting",
    "upward trend": "cost inflation across the campaign",
    "downward trend": "improving cost efficiency",
    "fixed seasonality": "the regular weekly/daily auction cycle",
    "shifting seasonality": "the auction cycle moving in phase",
    "increased volatility": "unstable ad-market pricing",
    "decreased volatility": "stable ad pricing",
}
DATABASE_PHENOMENON = {
    "sudden spike outlier": "a momentary contention spike (enqueue/latch wait)",
    "level shift outlier": "a persistent change of the wait-time baseline",
    "upward trend": "growing I/O or contention pressure",
    "downward trend": "relieving contention",
    "fixed seasonality": "a regular workload cycle (batch job or maintenance window)",
    "shifting seasonality": "the workload cycle shifting with a new job schedule",
    "increased volatility": "unstable database load",
    "decreased volatility": "a steady database load",
}
SYNTHETIC_PHENOMENON = {
    "sudden spike outlier": "an abrupt one-point excursion planted outside the baseline band",
    "level shift outlier": "a step change to a new baseline",
    "upward trend": "a monotonic rising trend",
    "downward trend": "a monotonic falling trend",
    "fixed seasonality": "a stable periodic oscillation",
    "shifting seasonality": "a periodic oscillation whose amplitude or phase drifts",
    "increased volatility": "a widening fluctuation band",
    "decreased volatility": "a narrowing fluctuation band",
}

DOMAINS = {
    "synthetic": {
        "label": "TSQA synthetic benchmark",
        "unit": "",
        "phenomenon": SYNTHETIC_PHENOMENON,
        "stake": "This segment is the labelled ground truth of the benchmark item.",
        "event_name": "the injected failure event",
    },
    "aiops": {
        "label": "AIOps cloud-KPI monitoring",
        "unit": "",
        "phenomenon": AIOPS_PHENOMENON,
        "stake": "This is the evidence an on-call engineer uses to triage the affected service.",
        "event_name": "a service failure (SLO breach)",
    },
    "traffic": {
        "label": "real-time road-traffic monitoring",
        "unit": "",
        "phenomenon": TRAFFIC_PHENOMENON,
        "stake": "This is the evidence traffic operations use to decide on signal and incident handling.",
        "event_name": "a congestion incident",
    },
    "social": {
        "label": "social-media mention tracking",
        "unit": "",
        "phenomenon": SOCIAL_PHENOMENON,
        "stake": "This is the public-attention signal analysts track for the ticker.",
        "event_name": "a mention-volume spike",
    },
    "ads": {
        "label": "online advertising cost monitoring",
        "unit": "",
        "phenomenon": ADS_PHENOMENON,
        "stake": "This is the pricing signal campaign managers act on.",
        "event_name": "a cost spike",
    },
    "database": {
        "label": "Oracle database performance monitoring",
        "unit": "",
        "phenomenon": DATABASE_PHENOMENON,
        "stake": "This is the evidence a DBA uses to locate the contention source.",
        "event_name": "a contention-induced slowdown",
    },
    "weather_station": {
        "label": "meteorological station monitoring",
        "unit": "",
        "phenomenon": WEATHER_PHENOMENON,
        "stake": "This is the meteorological evidence used for the station's synoptic assessment.",
        "event_name": "a rain event",
    },
    "weather_rain": {
        "label": "weather forecasting (rain prediction)",
        "unit": "%",
        "phenomenon": WEATHER_PHENOMENON,
        "stake": "This drives the rain / no-rain verdict for the next hours.",
        "outcome": "will it rain within the next {hl} hours",
    },
    "finance": {
        "label": "financial market forecasting",
        "unit": "",
        "phenomenon": FINANCE_PHENOMENON,
        "stake": "This drives the significant-move verdict for the next period.",
        "outcome": "will {target} move by more than {thr}% within the next {hl} periods",
    },
    "healthcare": {
        "label": "influenza public-health surveillance",
        "unit": "%",
        "phenomenon": HEALTHCARE_PHENOMENON,
        "stake": "This drives the exceed / not-exceed verdict for the next week.",
        "outcome": "will the rate exceed the historical average of {thr}% within the next {hl} weeks",
    },
    "usage": {
        "label": "paired simulated scenario comparison",
        "unit": "",
        "phenomenon": {
            "sudden spike outlier": "a short-lived burst (e.g. a promotional or weather event)",
            "level shift outlier": "a persistent step change of the level",
            "upward trend": "a sustained upward drift",
            "downward trend": "a sustained downward drift",
            "fixed seasonality": "a stable periodic (e.g. day-night or seasonal) cycle",
            "shifting seasonality": "a periodic cycle whose timing or amplitude changed",
            "increased volatility": "a more erratic fluctuation pattern",
            "decreased volatility": "a smoother fluctuation pattern",
        },
        "stake": "This is one of the two paired simulated series being compared.",
        "event_name": "the change asked about in the comparison question",
    },
}


def clue_summary(domain_key, series_desc, pattern, stats, start, end, extra="", unit=None):
    d = DOMAINS.get(domain_key, DOMAINS["synthetic"])
    cat = PATTERN_CATEGORY[pattern]
    ph = d["phenomenon"].get(pattern) or CATEGORY_PHENOMENON[cat]
    u = d.get("unit", "") if unit is None else unit
    n = end - start + 1
    parts = [
        f"{series_desc} exhibits {ph} over points {start}-{end} "
        f"({n} observations; mean {stats['mean']}{u}, min {stats['min']}{u}, "
        f"max {stats['max']}{u}, range {stats['range']}{u}).",
        CATEGORY_IMPLICATION[cat],
    ]
    if extra:
        parts.append(extra)
    stake = d.get("stake", "")
    if stake:
        parts.append(stake)
    return " ".join(parts)


def domain_question(domain_key, pattern, target, cfg, horizon=24):
    d = DOMAINS.get(domain_key, DOMAINS["synthetic"])
    cat = PATTERN_CATEGORY[pattern]
    ph = d["phenomenon"].get(pattern) or CATEGORY_PHENOMENON[cat]
    fmt = {
        "target": target,
        "hl": horizon,
        "thr": cfg.get("threshold", ""),
        "city": cfg.get("city", ""),
    }
    if d.get("outcome"):
        return f"Given {ph} in {target} over the current window, " f"{d['outcome'].format(**fmt)}?"
    return (
        f"Given {ph} in {target} over the current window, will "
        f"{d.get('event_name', 'the target event')} occur within the next {horizon} points?"
    )


def domain_question_plain(domain_key, target, cfg, horizon=24):
    d = DOMAINS.get(domain_key, DOMAINS["synthetic"])
    fmt = {
        "target": target,
        "hl": horizon,
        "thr": cfg.get("threshold", ""),
        "city": cfg.get("city", ""),
    }
    if d.get("outcome"):
        return f"Given the observed window in {target}, {d['outcome'].format(**fmt)}?"
    return (
        f"Given the observed window in {target}, will "
        f"{d.get('event_name', 'the target event')} occur within the next {horizon} points?"
    )


def domain_question_zh(domain_key, target, cfg, horizon=24):
    thr = cfg.get("threshold", "")
    if domain_key == "weather_rain":
        return fill(_TEMPLATES, "prediction_domain_weather", target=target, horizon=horizon)
    if domain_key == "finance":
        return fill(
            _TEMPLATES, "prediction_domain_finance", target=target, horizon=horizon, threshold=thr
        )
    if domain_key == "healthcare":
        return fill(_TEMPLATES, "prediction_domain_healthcare", horizon=horizon, threshold=thr)
    return fill(_TEMPLATES, "prediction_domain_default", target=target, horizon=horizon)


def pattern_phrase(domain_key, pattern):
    d = DOMAINS.get(domain_key, DOMAINS["synthetic"])
    return d["phenomenon"].get(pattern) or CATEGORY_PHENOMENON[PATTERN_CATEGORY[pattern]]


_TEXT = load_config("streaming_qa_text.json")

EVENT_LIB = {domain: {pattern: tuple(parts) for pattern, parts in rows.items()} for domain, rows in _TEXT["event_lib"].items()}
OUTCOME_LIB = {
    domain: {label: tuple(parts) for label, parts in rows.items()}
    for domain, rows in _TEXT["outcome_lib"].items()
}
OUTCOME_DISTRACTORS = _TEXT["outcome_distractors"]
SOURCE_TYPE = _TEXT["source_type"]
ZH_DOMAIN_LABELS = _TEXT["zh_domain_labels"]
ZH_EVENTS = {title: tuple(parts) for title, parts in _TEXT["zh_events"].items()}
ZH_OUTCOME_DISTRACTORS = _TEXT["zh_outcome_distractors"]
ZH_PHRASES = _TEXT["zh_phrases"]
ZH_ROLES = _TEXT["zh_roles"]



def zh_domain(domain_key):
    return ZH_DOMAIN_LABELS.get(domain_key, domain_key)


def zh_event_parts(title):
    parts = ZH_EVENTS.get(title)
    if parts:
        return parts
    return (title, "", "", "")


def zh_outcome_distractors(domain_key):
    return ZH_OUTCOME_DISTRACTORS.get(domain_key, ZH_OUTCOME_DISTRACTORS["generic"])


def zh_phrase(pattern):
    return PATTERN_ZH.get(pattern, ZH_PHRASES.get(pattern, pattern))


def zh_signature(info):
    stats, features = info["stats"], info["features"]
    return fill(
        _TEMPLATES,
        "signature",
        mean=stats["mean"],
        min=stats["min"],
        max=stats["max"],
        range=stats["range"],
        max_abs_z=features["max_abs_z"],
        level_shift_score=features["level_shift_score"],
        trend_score=features["trend_score"],
        seasonality_score=features["seasonality_score"],
        volatility_ratio=features["volatility_ratio"],
    )


def zh_window_clause(start, end, info):
    return fill(
        _TEMPLATES,
        "window_clause",
        start=start,
        end=end,
        phrase=zh_phrase(info["pattern"]),
        signature=zh_signature(info),
    )


def zh_gate_clause(info):
    det = pattern_determinant(info)
    symbol = PATTERN_GATES[info["pattern"]][3]
    return fill(_TEMPLATES, "gate_clause", symbol=symbol, value=det["value"], detail=det["zh"])
