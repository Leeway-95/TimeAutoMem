import base64
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict

EIGHT_PATTERN_DEFINITIONS = """### 8-Key Temporal Pattern Definitions (Priority from High to Low)
#### Priority 1 - Outlier (Highest)
1. Sudden Spike Outlier: Abrupt, extreme, narrow peaks/drops that rapidly revert to baseline. Visually: thin, isolated vertical spikes.
2. Level Shift Outlier: Sudden sustained jump/drop to a new stable horizontal baseline, held for a noticeable duration.
#### Priority 2 - Trend
3. Upward Trend: Smooth, persistent value increase with consistent positive slope; general rising direction despite small noise.
4. Downward Trend: Smooth, persistent value decrease with consistent negative slope; general falling direction despite small noise.
#### Priority 3 - Seasonality
5. Fixed Seasonality: Repeating symmetric waves with stable frequency and amplitude; each cycle similar.
6. Shifting Seasonality: Repeating waves with evolving amplitude and/or frequency; cycles stretch/compress or grow/shrink over time.
#### Priority 4 - Volatility (Lowest)
7. Increased Volatility: Notable increase in fluctuation magnitude; signal becomes sharply more jagged/turbulent.
8. Decreased Volatility: Notable decrease in fluctuation magnitude; signal becomes smoother/calmer.
Conflict resolution: Outlier > Trend > Seasonality > Increased Volatility > Decreased Volatility.
"""

CAPTION_GENERATION_PROMPT_TEMPLATE = """You are an expert time-series data annotator.
Given the temporal plot image and its metadata (label hint, length, statistics),
generate a high-quality descriptive caption in JSON format.

{EIGHT_PATTERN_DEF}

Metadata:
  - Hint Label: {hint_label}
  - Series Length: {series_length}
  - Amplitude (normalized source param): {amplitude}
  - Frequency (normalized source param): {frequency}

Your caption MUST cover ALL fields in strict JSON:
{{
  "label": "<one of 8 standard pattern names; use hint_label unless image strongly contradicts>",
  "event": "<what happens in the segment: onset, persistence, and reversion/regime change>",
  "causal_explanation": "<why this pattern occurs in the application context>",
  "caption": "<[start, end] event: causal explanation>",
  "visual_description": "<2-3 sentences describing the overall line shape, transitions, amplitude scale, and any discontinuities; precise and specific, not generic.>",
  "statistical_summary": "<list 3-4 quantitative/statistical properties: baseline level, range, peak/trough positions, cycle count, noise magnitude, shift point location, etc.>",
  "semantic_implication": "<1 sentence: what this pattern typically implies in real-world monitoring systems; e.g., sudden spike = transient anomaly, level shift = regime change, etc.>"
}}

Respond ONLY with the JSON object, no extra prose, no markdown code fences.
"""


@dataclass
class PatternCaption:
    image_id: str
    image_path: str
    hint_label: str
    series_length: int
    amplitude: float
    frequency: float
    label: str
    visual_description: str
    statistical_summary: str
    semantic_implication: str
    event: str = ""
    causal_explanation: str = ""
    caption: str = ""
    raw_response: str = ""
    generation_ts: float = 0.0


def build_caption_prompt(
    hint_label: str,
    series_length: int,
    amplitude: float = 0.0,
    frequency: float = 0.0,
) -> str:
    return CAPTION_GENERATION_PROMPT_TEMPLATE.format(
        EIGHT_PATTERN_DEF=EIGHT_PATTERN_DEFINITIONS,
        hint_label=hint_label,
        series_length=series_length,
        amplitude=f"{amplitude:.4f}",
        frequency=f"{frequency:.4f}",
    )


def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_caption_request_payload(
    image_path: str,
    hint_label: str,
    series_length: int,
    amplitude: float = 0.0,
    frequency: float = 0.0,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
) -> Dict[str, Any]:
    prompt = build_caption_prompt(hint_label, series_length, amplitude, frequency)
    b64 = encode_image_to_base64(image_path)
    return {
        "model": os.environ.get("TIME_AUTOMEM_CAPTION_MODEL", "gpt-4o-2024-08-06"),
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }


def parse_caption_response(
    raw_response: str,
    image_id: str,
    image_path: str,
    hint_label: str,
    series_length: int,
    amplitude: float,
    frequency: float,
) -> PatternCaption:
    cleaned = raw_response.strip()

    stripped = cleaned
    for fence in ["```json", "```"]:
        if fence in stripped:
            stripped = stripped.split(fence, 1)[-1].rsplit("```", 1)[0].strip()

    start, end = stripped.find("{"), stripped.rfind("}")
    if start >= 0 and end > start:
        json_str = stripped[start : end + 1]
    else:
        json_str = "{}"

    data = json.loads(json_str)
    label = data["label"].strip()
    if not all(
        data[key].strip()
        for key in ("label", "visual_description", "statistical_summary", "semantic_implication")
    ):
        raise ValueError(f"Missing caption fields for {image_id}")

    return PatternCaption(
        image_id=image_id,
        image_path=image_path,
        hint_label=hint_label,
        series_length=series_length,
        amplitude=amplitude,
        frequency=frequency,
        label=label,
        visual_description=str(data.get("visual_description") or "").strip(),
        statistical_summary=str(data.get("statistical_summary") or "").strip(),
        semantic_implication=str(data.get("semantic_implication") or "").strip(),
        event=str(data.get("event") or "").strip(),
        causal_explanation=str(data.get("causal_explanation") or "").strip(),
        caption=str(data.get("caption") or "").strip(),
        raw_response=raw_response,
        generation_ts=time.time(),
    )


def build_qwentvl_sft_dataset(
    captions_json_path: str,
    output_json_path: str,
    include_contrastive_labels: bool = True,
) -> str:
    with open(captions_json_path, "r", encoding="utf-8") as f:
        cap_records = json.load(f)

    sft_items = []
    for c in cap_records:
        output_parts = []
        if include_contrastive_labels:
            output_parts.append(f"Temporal Pattern Type: {c.get('label', c.get('hint_label', ''))}")
        if c.get("caption"):
            output_parts.append(f"Temporal Caption: {c.get('caption')}")
        if c.get("event"):
            output_parts.append(f"Observed Event: {c.get('event')}")
        if c.get("causal_explanation"):
            output_parts.append(f"Causal Explanation: {c.get('causal_explanation')}")
        output_parts.append(f"Visual Description: {c.get('visual_description', '')}")
        output_parts.append(f"Statistical Summary: {c.get('statistical_summary', '')}")
        output_parts.append(f"Semantic Implication: {c.get('semantic_implication', '')}")

        item = {
            "instruction": (
                "You are a time-series analysis assistant. "
                "Given the temporal plot image, identify the dominant temporal pattern "
                "and provide a structured caption covering visual shape, statistics, and implications."
            ),
            "input": (
                "Focus on priority: Outlier > Trend > Seasonality > Volatility. "
                "Respond with pattern type, temporal interval, observed event, "
                "possible cause, and a structured caption."
            ),
            "images": [c.get("image_path", "")],
            "image": c.get("image_path", ""),
            "output": "\n".join(output_parts),
            "pattern_type": c.get("label", c.get("hint_label", "")),
            "series_length": int(c.get("series_length", 0)),
        }
        sft_items.append(item)

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(sft_items, f, ensure_ascii=False, indent=2)
    return output_json_path


def main():
    from pathlib import Path

    import requests

    url = os.environ["TIME_AUTOMEM_CAPTION_URL"]
    root = Path("local/training")
    records = json.loads((root / "plots/manifest.json").read_text())
    headers = {}
    if key := os.getenv("TIME_AUTOMEM_CAPTION_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    captions = []
    for row in records:
        fields = (
            row["image"],
            row["label"],
            row["series_length"],
            row["amplitude"],
            row["frequency"],
        )
        response = requests.post(
            url, json=build_caption_request_payload(*fields), headers=headers, timeout=300
        )
        response.raise_for_status()
        raw = response.json()["choices"][0]["message"]["content"]
        captions.append(asdict(parse_caption_response(raw, row["id"], *fields)))
    path = root / "captions.json"
    path.write_text(json.dumps(captions, ensure_ascii=False), encoding="utf-8")
    build_qwentvl_sft_dataset(str(path), str(root / "temporal-pattern-20000.json"))


if __name__ == "__main__":
    main()
