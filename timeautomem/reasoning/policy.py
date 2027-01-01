from pathlib import Path

POLICIES_DIR = Path(__file__).with_name("policies")

TASK_POLICY_MAP = {
    "UNDERSTANDING": "temporal_understanding.md",
    "REASONING": "temporal_inductive.md",
    "REASONING_INDUCTIVE": "temporal_inductive.md",
    "REASONING_DEDUCTIVE": "temporal_deductive.md",
    "REASONING_CAUSAL": "temporal_causal.md",
    "REASONING_COMPARISON": "temporal_comparison.md",
    "PREDICTION": "temporal_prediction.md",
}

DOMAIN_POLICY_MAP = {
    "healthcare": "domain_healthcare.md",
    "finance": "domain_finance.md",
    "weather": "domain_weather.md",
    "general": "domain_general.md",
}

DOMAIN_DATASET_MAP = {
    "Healthcare_mortality": "healthcare",
    "Healthcare_positive": "healthcare",
    "Gold": "finance",
    "Finance_nikkei": "finance",
    "Finance_sp500": "finance",
    "Weather_ny": "weather",
    "Weather_sf": "weather",
    "Weather_hs": "weather",
    "WeatherQA": "weather",
    "AIOps": "general",
    "Oracle": "general",
    "NAB": "general",
    "Traffic": "general",
    "Social": "general",
    "Advertising": "general",
    "Paired_Simulation": "general",
    "Synthetic": "general",
}


def detect_task_subtype(task_type: str, query_type: str = "") -> str:
    kind = (query_type or "").strip().lower()
    if task_type == "PREDICTION" or kind == "prediction":
        return "PREDICTION"
    if kind in {"causal", "comparison", "deductive"}:
        return "REASONING_" + kind.upper()
    if kind == "understanding":
        return "UNDERSTANDING"
    return task_type


def detect_domain(dataset_name: str, intent_domain: str = "") -> str:
    if dataset_name in DOMAIN_DATASET_MAP:
        return DOMAIN_DATASET_MAP[dataset_name]
    domain = (intent_domain or "").strip().lower()
    if domain in DOMAIN_POLICY_MAP:
        return domain
    return "general"


def get_policy_instruction(task_type: str, dataset_name: str, intent) -> str:
    task = TASK_POLICY_MAP[detect_task_subtype(task_type, getattr(intent, "query_type", ""))]
    domain = DOMAIN_POLICY_MAP[detect_domain(dataset_name, getattr(intent, "domain", ""))]
    return "\n\n".join(
        f"[{name} Policy]\n{(POLICIES_DIR / path).read_text(encoding='utf-8').strip()}"
        for name, path in (("Task", task), ("Domain", domain))
    )
