import argparse
import hashlib
import json
import os
from functools import partial
from pathlib import Path
from urllib.parse import unquote

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from timeautomem.alignment import contrastive_terms, encode_plots, encode_text

IGNORE = -100
START, END = "<|im_start|>", "<|im_end|>"
RESERVED = (
    START,
    END,
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|placeholder|>",
    "<|endoftext|>",
)


def text(value):
    if not isinstance(value, str) or not value.strip() or any(t in value for t in RESERVED):
        raise ValueError("expected non-empty text without ChatML/vision control tokens")
    return value


def image_part(value, root):
    path = text(value)
    if path.startswith("file://"):
        path = unquote(path[7:])
    elif "://" in path or path.startswith("data:"):
        raise ValueError("only local images are supported")
    path = (root / path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"not an image file: {path}")
    return {"type": "image", "image": str(path)}


def caption_messages(row, root):
    images = row.get("images") or row.get("image")
    if isinstance(images, str):
        images = [images]
    if not isinstance(images, list) or not images:
        raise ValueError("caption requires an image")
    if row.get("image") and row["image"] != images[0]:
        raise ValueError("conflicting image and images fields")
    content = [image_part(path, root) for path in images]
    prompt = text(row["instruction"])
    if row.get("input", "") != "":
        prompt += "\n" + text(row["input"])
    content.append({"type": "text", "text": prompt})
    return [
        {"role": "user", "content": content},
        {"role": "assistant", "content": text(row["output"])},
    ]


def tool_messages(row, root):
    if row.get("images") or row.get("image"):
        raise ValueError("place trajectory images inside user content")
    messages = []
    observations = 0
    for turn in row["conversations"]:
        role, content = turn["role"], turn["content"]
        if role not in ("system", "user", "assistant", "tool") or turn.get("tool_calls"):
            raise ValueError("expected generator roles and in-content tool calls")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] == "text":
                    parts.append({"type": "text", "text": text(part["text"])})
                elif role == "user" and part["type"] in ("image", "image_url"):
                    path = part.get("image", part.get("image_url"))
                    parts.append(image_part(path["url"] if isinstance(path, dict) else path, root))
                else:
                    raise ValueError(f"unsupported {role} content: {part['type']}")
            if not parts:
                raise ValueError("empty content")
            content = parts if role == "user" else "".join(p["text"] for p in parts)
        else:
            content = text(content)
        if role == "tool":
            # Some Instruct templates discard the tool role or omit the tool name.
            if not messages or messages[-1]["role"] != "assistant":
                raise ValueError("tool observation must follow an assistant call")
            observations += 1
            name = text(turn["name"])
            content = f"<tool_response>\n{name}\n{content}\n</tool_response>"
            role = "user"
        messages.append({"role": role, "content": content})
    roles = [m["role"] for m in messages]
    if roles[:1] == ["system"]:
        roles = roles[1:]
    if not observations or roles != ["user", "assistant"] * (len(roles) // 2):
        raise ValueError("expected alternating context/assistant turns ending in an answer")
    return messages


def load_records(path, kind, image_root=None, aligned=False):
    path = Path(path)
    root = Path(image_root) if image_root else path.resolve().parent
    records = []
    with path.open(encoding="utf-8") as stream:
        if kind == "caption":
            rows = json.load(stream)
            if not isinstance(rows, list):
                raise ValueError(f"{path}: expected a JSON array")
        else:
            rows = stream
        for index, row in enumerate(rows, 1):
            source = f"{path}:{index}"
            pattern = None
            try:
                if kind == "tool":
                    if not row.strip():
                        continue
                    messages = tool_messages(json.loads(row), root)
                else:
                    messages = caption_messages(row, root)
                    if aligned:
                        pattern = text(row["pattern_type"]).strip().casefold()
                        if len(image_paths(messages)) != 1:
                            raise ValueError("contrastive captions require one plot")
            except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
                raise ValueError(f"{source}: {exc}") from exc
            records.append((source, messages, pattern))
    if not records:
        raise ValueError(f"{path}: no {kind} examples")
    return records


def image_paths(messages):
    return [
        p["image"]
        for m in messages
        if isinstance(m["content"], list)
        for p in m["content"]
        if p["type"] == "image"
    ]


def assistant_labels(ids, messages, tokenizer):
    starts = (ids == tokenizer.convert_tokens_to_ids(START)).nonzero().flatten().tolist()
    ends = (ids == tokenizer.convert_tokens_to_ids(END)).nonzero().flatten().tolist()
    if len(starts) != len(messages) or len(ends) != len(messages):
        raise ValueError("unexpected ChatML boundaries; check the Qwen3-VL Instruct template")
    header = tokenizer.encode(START + "assistant\n", add_special_tokens=False)
    labels = torch.full_like(ids, IGNORE)
    for start, end, message in zip(starts, ends, messages):
        if message["role"] != "assistant":
            continue
        first = start + len(header)
        if (
            ids[start:first].tolist() != header
            or first >= end
            or tokenizer.decode(ids[first:end].tolist(), clean_up_tokenization_spaces=False)
            != message["content"]
        ):
            raise ValueError("assistant span does not match source; refusing partial supervision")
        labels[first : end + 1] = ids[
            first : end + 1
        ]  # include the stop token, not the next newline
    if not labels.ne(IGNORE).any():
        raise ValueError("no supervised tokens")
    return labels


class TimeSeriesDataset(Dataset):
    def __init__(self, records, processor, max_length=4096):
        self.records, self.processor, self.max_length = records, processor, max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        source, messages, pattern = self.records[index]
        try:
            item = self.encode(messages)
            if pattern is not None:
                item["pattern"] = pattern
                item["caption"] = torch.tensor(
                    self.processor.tokenizer.encode(
                        messages[-1]["content"], add_special_tokens=False
                    ),
                    dtype=torch.long,
                )
            return item
        except Exception as exc:
            raise ValueError(f"{source}: {exc}") from exc

    def encode(self, messages):
        images = []
        for path in image_paths(messages):
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        rendered = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        cursor = 0
        for message in messages:
            content = message["content"]
            parts = content if isinstance(content, list) else [{"text": content}]
            for part in parts:
                fragment = part.get("text", "<|image_pad|>")
                position = rendered.find(fragment, cursor)
                if position < 0:
                    raise ValueError("template omitted or reordered turn content")
                cursor = position + len(fragment)
        inputs = self.processor(
            text=[rendered],
            images=images or None,
            return_tensors="pt",
            padding=False,
            truncation=False,
            add_special_tokens=False,
        )
        ids = inputs["input_ids"][0]
        if len(ids) > self.max_length:
            raise ValueError(f"{len(ids)} expanded tokens exceed --max-length {self.max_length}")
        result = {
            "input_ids": ids,
            "attention_mask": inputs["attention_mask"][0],
            "labels": assistant_labels(ids, messages, self.processor.tokenizer),
        }
        if images:
            pixels, grids = inputs["pixel_values"], inputs["image_grid_thw"]
            patches = grids.prod(-1)
            tokens = (patches // self.processor.image_processor.merge_size**2).sum()
            if (
                grids.shape != (len(images), 3)
                or pixels.ndim != 2
                or pixels.shape[0] != patches.sum()
                or tokens != ids.eq(self.processor.image_token_id).sum()
            ):
                raise ValueError("inconsistent Qwen image grids, patches or expanded tokens")
            result.update(pixel_values=pixels, image_grid_thw=grids)
        return result


def collate_fn(batch, *, pad_token_id):
    result = {
        key: pad_sequence([item[key] for item in batch], batch_first=True, padding_value=pad)
        for key, pad in (("input_ids", pad_token_id), ("attention_mask", 0), ("labels", IGNORE))
    }
    visual = [item for item in batch if "pixel_values" in item]
    if visual:
        for key in ("pixel_values", "image_grid_thw"):
            result[key] = torch.cat([item[key] for item in visual], dim=0)
    pairs = [item for item in visual if "pattern" in item]
    if len(pairs) >= 2:
        # Tool rows can also contain plots, but they are not positive pairs.
        names = [item["pattern"] for item in pairs]
        ids = [item["caption"] for item in pairs]
        result["pairs"] = {
            "labels": torch.tensor([names.index(name) for name in names]),
            "ids": pad_sequence(ids, batch_first=True, padding_value=pad_token_id),
            "mask": pad_sequence([torch.ones_like(seq) for seq in ids], batch_first=True),
            "pixels": torch.cat([p["pixel_values"] for p in pairs]),
            "grids": torch.cat([p["image_grid_thw"] for p in pairs]),
        }
    return result


def causal_loss(outputs, labels, num_items_in_batch):
    targets = labels[:, 1:]
    mask = targets.ne(IGNORE)
    loss = torch.nn.functional.cross_entropy(
        outputs.logits[:, :-1][mask].float(), targets[mask], reduction="sum"
    )
    return loss / (mask.sum() if num_items_in_batch is None else num_items_in_batch)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-VL-4B into Qwen3-TSVL-4B")
    parser.add_argument("--recipe", choices=["sft", "paper"], default="paper")
    parser.add_argument("--validation-captions")
    parser.add_argument("--validation-tools")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--intra-weight", type=float, default=1.0)
    parser.add_argument("--cross-weight", type=float, default=1.0)
    parser.add_argument("--mode", choices=["caption", "tool", "joint"], default="joint")
    parser.add_argument("--model", default="local/models/Qwen3-VL-4B-Instruct")
    parser.add_argument("--output-dir", default="local/models/Qwen3-TSVL-4B")
    parser.add_argument("--captions", default="local/training/temporal-pattern-20000.json")
    parser.add_argument("--tools", default="local/training/qwentvl_toolcall_sft.jsonl")
    parser.add_argument("--image-root", help="relative image base (default: source file directory)")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--max-steps", type=int, default=-1, help="positive optimizer step cap overrides epochs"
    )
    parser.add_argument(
        "--check-only", action="store_true", help="encode every row without loading model weights"
    )
    args = parser.parse_args()
    paper = args.recipe == "paper"
    if args.batch_size is None:
        args.batch_size = 8 if paper else 1
    if args.learning_rate is None:
        args.learning_rate = 1e-5
    if args.epochs is None:
        args.epochs = 100 if paper else 1
    if paper:
        if args.mode != "joint" or args.batch_size < 3:
            parser.error(
                "--recipe paper requires joint training and local batches of at least three"
            )
        if not (args.validation_captions and args.validation_tools):
            parser.error("supply disjoint --validation-captions and --validation-tools")
        if min(args.temperature, args.patience, args.intra_weight, args.cross_weight) <= 0:
            parser.error("contrastive parameters and patience must be positive")
    if min(args.batch_size, args.grad_accum, args.epochs, args.max_length, args.learning_rate) <= 0:
        parser.error("batch size, accumulation, epochs, length and learning rate must be positive")
    if args.max_steps != -1 and args.max_steps <= 0:
        parser.error("--max-steps must be positive or -1")
    return args


def main():
    args = parse_args()
    from transformers import AutoProcessor, set_seed

    set_seed(args.seed)
    paper = args.recipe == "paper"
    records, validation, sources = [], [], {}
    for kind, path in (("caption", args.captions), ("tool", args.tools)):
        if args.mode not in (kind, "joint"):
            continue
        rows = load_records(path, kind, args.image_root, aligned=paper)
        payloads = [json.dumps(m, ensure_ascii=False, sort_keys=True) for _, m, _ in rows]
        sources[kind] = {
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "rows": len(rows),
            "distinct_messages": len(set(payloads)),
            "pattern_hint_rows": sum("pattern_hint=" in p for p in payloads),
            "text_only_rows": sum(not image_paths(m) for _, m, _ in rows),
        }
        records.extend(rows)
        if paper:
            held = args.validation_captions if kind == "caption" else args.validation_tools
            val = load_records(held, kind, args.image_root, aligned=True)
            training_messages = set(payloads)
            if any(
                json.dumps(m, ensure_ascii=False, sort_keys=True) in training_messages
                for _, m, _ in val
            ):
                raise ValueError(f"{kind} validation contains training messages")
            validation.extend(val)
            sources[kind]["validation_sha256"] = hashlib.sha256(Path(held).read_bytes()).hexdigest()
    if paper:
        train_images = {p for _, m, _ in records for p in image_paths(m)}
        if any(p in train_images for _, m, _ in validation for p in image_paths(m)):
            raise ValueError("Shared plot paths across training and validation")
        types = [p for _, _, p in records if p]
        if len(set(types)) < 2 or len(set(types)) == len(types):
            raise ValueError(
                "Need repeated labels and more than one pattern for contrastive training"
            )
    print(json.dumps(sources, indent=2), flush=True)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    dataset = TimeSeriesDataset(records, processor, args.max_length)
    held_out = TimeSeriesDataset(validation, processor, args.max_length) if paper else None
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("Qwen tokenizer must define a pad token")
    if args.check_only:
        longest = supervised = 0
        for item in TimeSeriesDataset(records + validation, processor, args.max_length):
            longest = max(longest, len(item["input_ids"]))
            supervised += int(item["labels"].ne(IGNORE).sum())
        print(
            f"Checked {len(records)+len(validation)} rows; longest={longest}, supervised_tokens={supervised}"
        )
        return

    from transformers import (
        EarlyStoppingCallback,
        Qwen3VLForConditionalGeneration,
        Trainer,
        TrainingArguments,
    )

    class AlignedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            pairs = inputs.pop("pairs", None)
            outputs = model(**inputs, use_cache=False)
            loss = outputs.loss
            if pairs is not None:
                backbone = self.accelerator.unwrap_model(model)
                plots = encode_plots(backbone, pairs["pixels"], pairs["grids"])
                captions = encode_text(backbone, pairs["ids"], pairs["mask"])
                intra, cross = contrastive_terms(plots, captions, pairs["labels"], args.temperature)
                loss = loss + args.intra_weight * intra + args.cross_weight * cross
            return (loss, outputs) if return_outputs else loss

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("training requires BF16 CUDA")
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    if paper and (torch.cuda.device_count() < 4 or world_size < 4):
        raise RuntimeError("paper training uses four NVIDIA H20 GPUs; run torchrun --nproc-per-node=4")
    if torch.cuda.device_count() > 1 and world_size == 1:
        raise RuntimeError("use torchrun for DDP or expose only one CUDA device")
    output = Path(args.output_dir)
    training = TrainingArguments(
        output_dir=str(output),
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        optim="adamw_torch_fused",
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0 if paper else 0.03,
        warmup_steps=1800 if paper else 0,
        weight_decay=0 if paper else 0.01,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=True,
        average_tokens_across_devices=True,
        remove_unused_columns=False,
        dataloader_drop_last=False,
        dataloader_num_workers=0,
        eval_strategy="epoch" if paper else "no",
        save_strategy="epoch" if paper else "no",
        load_best_model_at_end=paper,
        metric_for_best_model="eval_loss" if paper else None,
        save_total_limit=2,
        prediction_loss_only=True,
        per_device_eval_batch_size=args.batch_size,
        logging_steps=10,
        logging_nan_inf_filter=False,
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"use a fresh output directory: {output}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
    )
    trainer_cls = AlignedTrainer if paper else Trainer
    trainer = trainer_cls(
        model=model,
        args=training,
        train_dataset=dataset,
        processing_class=processor,
        data_collator=partial(collate_fn, pad_token_id=pad_id),
        compute_loss_func=None if paper else causal_loss,
        eval_dataset=held_out,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)] if paper else [],
        optimizers=(
            torch.optim.Adam(model.parameters(), lr=args.learning_rate) if paper else None,
            None,
        ),
    )
    trainer.model_accepts_loss_kwargs = False  # causal_loss owns token averaging
    if trainer.is_world_process_zero():
        from importlib.metadata import version

        manifest = {
            "args": vars(args),
            "sources": sources,
            "world_size": training.world_size,
            "global_batch": training.world_size * args.batch_size * args.grad_accum,
            "optimizer_class": "Adam" if paper else "AdamW",
            "versions": {k: version(k) for k in ("torch", "transformers", "accelerate", "pillow")},
            "training_args": training.to_dict(),
        }
        (output / "recipe.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    trainer.train()
    trainer.save_model()
    trainer.save_state()


if __name__ == "__main__":
    main()
