import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

PATTERN_TYPES = (
    "sudden spike outlier",
    "level shift outlier",
    "upward trend",
    "downward trend",
    "fixed seasonality",
    "shifting seasonality",
    "increased volatility",
    "decreased volatility",
)

QUERY_TYPES = (
    "understanding",
    "inductive",
    "deductive",
    "causal",
    "comparison",
    "prediction",
)

DOMAINS = ("healthcare", "finance", "weather", "general")
RELATIONS = ("", "after", "before")

TOOL_SCHEMA = {
    "name": "intent_detection",
    "description": (
        "Extract the relevant temporal range and pattern intent from a user question. "
        "Input: user question. Output: temporal range and pattern type."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The user question about the streaming time series.",
            }
        },
        "required": ["question"],
    },
}

PATTERN_SEGMENT_SCHEMA = {
    "name": "pattern_segment",
    "description": (
        "Identify the dominant temporal pattern within a given range. "
        "Input: temporal range. Output: pattern type."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "range": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 2,
                "maxItems": 2,
                "description": "Temporal range [start, end] in stream indices.",
            }
        },
        "required": ["range"],
    },
}

_PATTERN_SET = set(PATTERN_TYPES)
_QUERY_SET = set(QUERY_TYPES)
_DOMAIN_SET = set(DOMAINS)


@dataclass
class TimeRange:
    start: Optional[int] = None
    end: Optional[int] = None
    description: str = ""


@dataclass
class QueryIntent:
    time_range: TimeRange
    pattern_types: List[str] = field(default_factory=list)
    query_type: str = "inductive"
    original_query: str = ""
    relation: str = ""
    anchor_patterns: List[str] = field(default_factory=list)
    domain: str = "general"


def normalize_pattern(label: Any) -> str:
    text = str(label or "").strip().lower().replace("_", " ").replace("-", " ")
    text = re.sub(r"\s+", " ", text)
    if text in {"", "none", "null"}:
        return ""
    return text


def _as_optional_index(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    if type(value) is bool:
        raise ValueError("Invalid temporal predicate")
    if type(value) is int:
        index = value
    elif isinstance(value, float) and value.is_integer():
        index = int(value)
    elif isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        index = int(value.strip())
    else:
        raise ValueError("Invalid temporal predicate")
    if index < 0:
        raise ValueError("Invalid temporal predicate")
    return index


def _as_pattern_list(values: Any) -> List[str]:
    if values in (None, "", "none", "null"):
        return []
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        raise ValueError("Invalid pattern predicate")
    labels = []
    for value in values:
        label = normalize_pattern(value)
        if not label:
            continue
        if label not in _PATTERN_SET:
            raise ValueError("Invalid pattern predicate")
        if label not in labels:
            labels.append(label)
    return labels


def extract_json_object(text: str) -> Dict[str, Any]:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError("intent_detection did not return a JSON object")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("intent_detection did not return a JSON object")
    return parsed


def intent_prompt(question: str, cutoff: int) -> str:
    return (
        "You are the intent_detection tool for streaming time-series question answering.\n"
        "Read the user question and extract the constraints needed to retrieve "
        "pattern-aware memory blocks.\n"
        f"The stream has been observed through inclusive index {cutoff}. "
        "Indices are zero-based and inclusive.\n"
        "Map the question onto the canonical pattern types when a pattern constraint "
        "is present. Leave pattern_types empty when the question asks which pattern "
        "dominates a range or does not constrain the pattern.\n"
        "Resolve relative time expressions against the current index.\n"
        "Return only one JSON object with keys:\n"
        "start: inclusive integer or null,\n"
        "end: inclusive integer or null,\n"
        f"pattern_types: a list drawn from {list(PATTERN_TYPES)}; [] if unspecified,\n"
        'relation: "after", "before", or "",\n'
        "anchor_patterns: patterns that locate the pivot event for after/before questions,\n"
        f"query_type: one of {list(QUERY_TYPES)},\n"
        f"domain: one of {list(DOMAINS)}.\n"
        f"Question: {question}"
    )


def parse_intent_payload(payload: Dict[str, Any], question: str, cutoff: int) -> QueryIntent:
    start = _as_optional_index(payload.get("start"))
    end = _as_optional_index(payload.get("end"))
    if start is not None and start > cutoff:
        raise ValueError("Temporal predicate exceeds the observed stream")
    if end is not None and end > cutoff:
        end = cutoff
    if start is not None and end is not None and end < start:
        raise ValueError("Reversed temporal predicate")
    query_type = str(payload.get("query_type") or "inductive").strip().lower()
    if query_type not in _QUERY_SET:
        raise ValueError("Invalid query type")
    domain = str(payload.get("domain") or "general").strip().lower()
    if domain not in _DOMAIN_SET:
        domain = "general"
    relation = str(payload.get("relation") or "").strip().lower()
    if relation not in RELATIONS:
        raise ValueError("Invalid temporal relation")
    pattern_types = _as_pattern_list(payload.get("pattern_types", payload.get("pattern")))
    anchors = _as_pattern_list(payload.get("anchor_patterns"))
    if relation and not anchors:
        anchors = [
            pattern
            for pattern in pattern_types
            if pattern in {"sudden spike outlier", "level shift outlier"}
        ]
    description = "whole stream"
    if start is not None or end is not None:
        description = f"range [{start}, {end}]"
    return QueryIntent(
        time_range=TimeRange(start, end, description),
        pattern_types=pattern_types,
        query_type=query_type,
        original_query=question,
        relation=relation,
        anchor_patterns=anchors,
        domain=domain,
    )


def intent_detection(
    question: str,
    generate: Callable[..., Tuple[str, Dict[str, int]]],
    cutoff: int,
) -> Tuple[QueryIntent, Dict[str, int]]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("intent_detection requires a nonempty question")
    if type(cutoff) is not int or cutoff < 0:
        raise ValueError("intent_detection requires the current stream index")
    text, counts = generate(intent_prompt(question.strip(), cutoff), max_tokens=256)
    intent = parse_intent_payload(extract_json_object(text), question.strip(), cutoff)
    return intent, counts


def tool_result(intent: QueryIntent) -> Dict[str, Any]:
    return {
        "range": [intent.time_range.start, intent.time_range.end],
        "pattern": intent.pattern_types,
        "relation": intent.relation,
        "anchor_patterns": intent.anchor_patterns,
        "query_type": intent.query_type,
        "domain": intent.domain,
    }
