import json
import os
from pathlib import Path

CONFIG_DIR = Path(__file__).with_name("config")


def load_config(name):
    path = CONFIG_DIR / name
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def fill(templates, key, **kwargs):
    return templates[key].format(**kwargs)


_PATTERNS = load_config("patterns.json")

__all__ = [
    "load_config",
    "fill",
    "source_csv",
    "ROOT",
    "DATASETS",
    "SEED",
    "EVENT_DENSITY_TARGET",
    "MIN_GAP",
    "WINDOW_SIZE",
    "WINDOW_STRIDE",
    "UNDERSTANDING_TSQA_PER_CELL",
    "UNDERSTANDING_SYN_PER_CELL",
    "COMPONENT_TRIES",
    "BASE_LEN",
    "REASONING_BUDGET",
    "EVENTS_NAB_PER_DOMAIN",
    "EVENTS_PRED_TSQA",
    "EVENTS_PRED_AIOPS",
    "PREDICTION_MAX_LEN",
    "BG_SCALE_RATIO",
    "AIOPS_CHANNELS",
    "BACKGROUND_PATTERN",
    "BACKGROUND_PATTERN_ZH",
    "DENSE_PATTERN",
    "DENSE_PATTERN_ZH",
    "PATTERNS",
    "PATTERN_ZH",
    "PATTERN_CATEGORY",
    "CATEGORY_PRIORITY",
    "TASK_DIRS",
    "VIZ_DIR",
    "RAW_DATA",
    "LOCAL_DATA",
    "OUTPUT_DIR",
    "TIMECAP_DATA",
]


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(REPO_ROOT, "dataset")
DATASETS = ROOT
LOCAL_DATA = os.path.join(REPO_ROOT, "local", "datasets")
OUTPUT_DIR = os.path.join(LOCAL_DATA, "output")
RAW_DATA = os.environ.get(
    "TIME_AUTOMEM_DATA", os.path.join(REPO_ROOT, "local", "raw_data")
)
TIMECAP_DATA = os.environ.get("TIME_AUTOMEM_TIMECAP_DIR", RAW_DATA)


def source_csv(name, filename=None):
    filename = filename or f"{name}.csv"
    candidates = [
        os.path.join(RAW_DATA, name, filename),
        os.path.join(RAW_DATA, filename),
        os.path.join(TIMECAP_DATA, name, filename),
        os.path.join(TIMECAP_DATA, filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]

SEED = 42
EVENT_DENSITY_TARGET = 0.08
MIN_GAP = 320
WINDOW_SIZE = 128
WINDOW_STRIDE = 64
UNDERSTANDING_TSQA_PER_CELL = 2
UNDERSTANDING_SYN_PER_CELL = 1
COMPONENT_TRIES = 24
BASE_LEN = 2560
REASONING_BUDGET = {"AIOps": 16, "NAB": 107, "Oracle": 31, "WeatherQA": 19, "MCQ2": 104}
EVENTS_NAB_PER_DOMAIN = 1
EVENTS_PRED_TSQA = 150
EVENTS_PRED_AIOPS = 14
PREDICTION_MAX_LEN = None
BG_SCALE_RATIO = 0.12
AIOPS_CHANNELS = 6

BACKGROUND_PATTERN = "normal"
BACKGROUND_PATTERN_ZH = _PATTERNS["background_pattern_zh"]
DENSE_PATTERN = "pattern-sequence"
DENSE_PATTERN_ZH = _PATTERNS["dense_pattern_zh"]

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
PATTERN_ZH = _PATTERNS["pattern_zh"]
PATTERN_CATEGORY = {
    "sudden spike outlier": "outlier",
    "level shift outlier": "outlier",
    "upward trend": "trend",
    "downward trend": "trend",
    "fixed seasonality": "seasonality",
    "shifting seasonality": "seasonality",
    "increased volatility": "volatility",
    "decreased volatility": "volatility",
}
CATEGORY_PRIORITY = {"outlier": 1, "trend": 2, "seasonality": 3, "volatility": 4}

TASK_DIRS = {
    "understanding": os.path.join(OUTPUT_DIR, "clue_bundles", "understanding"),
    "reasoning": os.path.join(OUTPUT_DIR, "clue_bundles", "reasoning"),
    "prediction": os.path.join(OUTPUT_DIR, "clue_bundles", "prediction"),
}
VIZ_DIR = os.path.join(LOCAL_DATA, "STREAMTSQA-109K", "viewer")
