import json

import torch
from PIL import Image

from .alignment import encode_plots, encode_text
from .reasoning.intent import (
    PATTERN_SEGMENT_SCHEMA,
    PATTERN_TYPES,
    TOOL_SCHEMA,
    extract_json_object,
    intent_detection,
    normalize_pattern,
)


def load_plot(path):
    with Image.open(path) as image:
        return image.convert("RGB").resize((224, 224))


def usage(inputs, generated, image_token_id):
    prompt = inputs["input_ids"]
    if len(prompt) != 1 or not torch.equal(prompt, generated[:, : prompt.shape[1]]):
        raise ValueError("Expected one decoder-only completion including its original prompt")
    visual = int((prompt == image_token_id).sum())
    n = int(inputs["attention_mask"].sum())
    output = generated.shape[1] - prompt.shape[1]
    return {"prompt": n, "visual_in_prompt": visual, "completion": output, "total": n + output}


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3-TSVL-4B requires CUDA GPUs")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Qwen3-TSVL-4B requires BF16 CUDA")


class LocalReader:
    def __init__(self, model, processor):
        self.model = model.eval()
        self.processor = processor
        self.device = model.device

    @classmethod
    def from_checkpoint(cls, path):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        require_cuda()
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        return cls(model, processor)

    @torch.inference_mode()
    def extract(self, path):
        inputs = self.processor.image_processor(images=[load_plot(path)], return_tensors="pt")
        features = encode_plots(
            self.model,
            inputs["pixel_values"].to(self.device),
            inputs["image_grid_thw"].to(self.device),
        )
        return features[0].float().cpu().numpy()

    @torch.inference_mode()
    def encode_query(self, query):
        inputs = self.processor.tokenizer(query, add_special_tokens=False, return_tensors="pt")
        features = encode_text(
            self.model,
            inputs["input_ids"].to(self.device),
            inputs["attention_mask"].to(self.device),
        )
        return features[0].float().cpu().numpy()

    @torch.inference_mode()
    def generate(self, text, plots=(), max_tokens=256):
        content = [{"type": "image", "image": p} for p in plots] + [{"type": "text", "text": text}]
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[prompt],
            images=[load_plot(p) for p in plots] or None,
            return_tensors="pt",
            truncation=False,
        ).to(self.device)
        n = inputs["input_ids"].shape[1]
        if n + max_tokens > self.model.config.text_config.max_position_embeddings:
            raise ValueError("Expanded prompt exceeds the checkpoint's configured context")
        output = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens)
        result = self.processor.tokenizer.decode(output[0, n:], skip_special_tokens=True).strip()
        return result, usage(inputs, output, self.processor.image_token_id)

    def _call_tool(self, schema, instruction, plots=()):
        call_text, counts = self.generate(
            "Available tools:\n"
            f"{json.dumps([TOOL_SCHEMA, PATTERN_SEGMENT_SCHEMA], ensure_ascii=False)}\n"
            f"{instruction}\n"
            "Return only JSON with keys name and parameters.",
            plots,
            max_tokens=128,
        )
        call = extract_json_object(call_text)
        name = str(call.get("name") or "").strip()
        params = call.get("parameters") or call.get("params") or {}
        if name != schema["name"] or not isinstance(params, dict):
            raise ValueError(f"Qwen3-TSVL-4B did not call {schema['name']}")
        return params, counts

    def pattern_segment(self, path, start, end):
        params, call_counts = self._call_tool(
            PATTERN_SEGMENT_SCHEMA,
            f"Call pattern_segment on the observed interval [{start}, {end}].",
            [path],
        )
        asked = params.get("range") or [start, end]
        if (
            not isinstance(asked, (list, tuple))
            or len(asked) != 2
            or [int(asked[0]), int(asked[1])] != [start, end]
        ):
            raise ValueError("pattern_segment range does not match the observed interval")
        text, tool_counts = self.generate(
            f"Identify the dominant temporal pattern in [{start}, {end}]. "
            f"Return only JSON with key pattern, using one of {list(PATTERN_TYPES)} or normal. "
            "If several patterns coexist, keep the highest-priority label: "
            "outlier, then trend, then seasonality, then volatility.",
            [path],
            max_tokens=64,
        )
        label = normalize_pattern(extract_json_object(text).get("pattern"))
        if label not in PATTERN_TYPES and label != "normal":
            raise ValueError("Invalid pattern_segment result from checkpoint")
        counts = {
            key: call_counts[key] + tool_counts[key]
            for key in ("prompt", "visual_in_prompt", "completion", "total")
        }
        return ("Normal" if label == "normal" else label.title()), counts

    def describe(self, path, start, end, pattern):
        text, _ = self.generate(
            f"Write a temporal caption for the plot at [{start}, {end}] whose dominant "
            f"pattern is {pattern}. Include the temporal range, the observed event, and a "
            "possible explanation. Distinguish a possible explanation from a known cause. "
            "If unsupported, state that the cause is unknown.",
            [path],
        )
        caption = text.strip()
        if not caption:
            raise ValueError("Invalid caption from checkpoint")
        return caption[:500]

    def intent(self, question, cutoff):
        params, call_counts = self._call_tool(
            TOOL_SCHEMA,
            "Call intent_detection on the user question.\n"
            f"Current stream index: {cutoff}\n"
            f"Question: {question}",
        )
        asked = params.get("question", question)
        if not isinstance(asked, str) or not asked.strip():
            raise ValueError("intent_detection requires a nonempty question")
        intent, tool_counts = intent_detection(asked, self.generate, cutoff)
        counts = {
            key: call_counts[key] + tool_counts[key]
            for key in ("prompt", "visual_in_prompt", "completion", "total")
        }
        return intent, counts


def synchronize():
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)
