import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.size == 0 or b.size == 0:
        return 0.0
    if a.size != b.size:
        raise ValueError("Cannot compare different embedding dimensions")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-9:
        return 0.0
    return float(np.dot(a, b) / denom)


MEMORY_MAX_BYTES = 100 * 1024 * 1024
MEMORY_MAX_ITEMS = 100
EVIDENCE_TOP_K = 100
PATTERN_PRIORITY_LAMBDA = 0.5


@dataclass
class MemoryItem:
    series: list[float]
    time_start: int
    time_end: int
    pattern_type: str
    caption: str
    visual_embedding: np.ndarray
    variable: str | None = None

    def to_dict(self):
        return {**vars(self), "visual_embedding": self.visual_embedding.tolist()}

    @classmethod
    def from_dict(cls, data):
        return cls(
            **{**data, "visual_embedding": np.asarray(data["visual_embedding"], dtype=np.float32)}
        )


class PatternBlock:
    def __init__(self, pattern_type: str, variable=None):
        self.pattern_type = pattern_type or "unknown"
        self.variable = variable
        self.items: List[MemoryItem] = []
        self.block_embedding: Optional[np.ndarray] = None
        self.semantic_caption = ""
        self.time_start: Optional[int] = None
        self.time_end: Optional[int] = None

    def accepts(self, item: MemoryItem) -> bool:
        return (
            self.variable == item.variable
            and self.pattern_type.lower() == (item.pattern_type or "unknown").lower()
            and (self.time_end is None or item.time_start <= self.time_end + 1)
        )

    def add_item(self, item: MemoryItem, *, refresh: bool = True) -> None:
        self.items.append(item)
        self.time_start = (
            item.time_start if self.time_start is None else min(self.time_start, item.time_start)
        )
        self.time_end = (
            item.time_end if self.time_end is None else max(self.time_end, item.time_end)
        )
        if refresh:
            self.compute_block_embedding()
            self.generate_semantic_caption()

    def compute_block_embedding(self) -> None:
        embs = [it.visual_embedding for it in self.items if it.visual_embedding is not None]
        # Keep the actual mean; normalization belongs in cosine similarity.
        self.block_embedding = (
            np.stack(embs).mean(axis=0) if len(embs) == len(self.items) and embs else None
        )

    def generate_semantic_caption(self) -> None:
        if not self.items:
            self.semantic_caption = ""
            return
        caps = [it.caption for it in self.items if it.caption]
        if len(caps) == 1:
            self.semantic_caption = caps[0]
        elif caps:
            self.semantic_caption = (
                f"[{self.pattern_type}] merged over [{self.time_start}, {self.time_end}]: "
                + " | ".join(caps[:3])
            )
        else:
            self.semantic_caption = (
                f"[{self.pattern_type}] {len(self.items)} segments, "
                f"range [{self.time_start}, {self.time_end}]"
            )

    def merge_items(self) -> None:
        if len(self.items) <= 1:
            return
        start = min(it.time_start for it in self.items)
        end = max(it.time_end for it in self.items)
        pattern = self.pattern_type
        arrays = []
        covered = start - 1
        for it in self.items:
            values = np.asarray(it.series)
            if values.size and it.time_end > covered:
                # A shared change point belongs to both segments but occurs only once.
                positions = np.linspace(it.time_start, it.time_end, values.size, dtype=int)
                arrays.append(values[positions > covered])
                covered = it.time_end
        if arrays:
            merged = np.concatenate(arrays)
            if merged.size > 1024:
                idx = np.linspace(0, merged.size - 1, 1024).astype(int)
                merged = merged[idx]
            series = merged.tolist()
        else:
            series = []
        caption = self.semantic_caption or f"[{pattern}] merged range [{start}, {end}]"
        emb = self.block_embedding
        merged_item = MemoryItem(
            series=series,
            time_start=start,
            time_end=end,
            pattern_type=pattern,
            caption=caption[:500],
            visual_embedding=emb,
            variable=self.variable,
        )
        self.items = [merged_item]
        self.compute_block_embedding()
        self.generate_semantic_caption()


class MemoryPool:
    def __init__(
        self, max_bytes=MEMORY_MAX_BYTES, max_items=MEMORY_MAX_ITEMS, *, query_encoder=None, items=()
    ):
        if max_bytes < 0 or max_items < 0:
            raise ValueError("Memory budget must be nonnegative")
        self.max_bytes = max_bytes
        self.max_items = max_items
        self.query_encoder = query_encoder
        self.items = list(items)
        self.blocks = self.group_blocks(self.items)
        self.used_bytes = sum(self._entry_bytes(item) for item in self.items)
        self.enforce_capacity()

    @staticmethod
    def group_blocks(items: List[MemoryItem]) -> List[PatternBlock]:
        blocks: List[PatternBlock] = []
        latest = {}
        for item in sorted(items, key=lambda it: (it.time_start, it.time_end)):
            block = latest.get(item.variable)
            if block is None or not block.accepts(item):
                block = PatternBlock(item.pattern_type, item.variable)
                latest[item.variable] = block
                blocks.append(block)
            block.add_item(item, refresh=False)
        for block in blocks:
            block.compute_block_embedding()
            block.generate_semantic_caption()
        return blocks

    def replace_items(self, items: List[MemoryItem]) -> None:
        self.items = list(items)
        self.blocks = self.group_blocks(self.items)
        self.used_bytes = sum(self._entry_bytes(item) for item in self.items)
        self.enforce_capacity()

    def add_item(self, item: MemoryItem) -> None:
        if item.time_end < item.time_start:
            raise ValueError("Invalid memory interval")
        if any(
            existing.variable == item.variable
            and existing.time_start == item.time_start
            and existing.time_end == item.time_end
            for existing in self.items
        ):
            return
        self.used_bytes += self._entry_bytes(item)
        self.items.append(item)
        block = next((b for b in reversed(self.blocks) if b.variable == item.variable), None)
        last = block.items[-1] if block else None
        if last and (item.time_start, item.time_end) < (last.time_start, last.time_end):
            self.blocks = self.group_blocks(self.items)
        else:
            if block is None or not block.accepts(item):
                block = PatternBlock(item.pattern_type, item.variable)
                self.blocks.append(block)
            block.add_item(item)
        self.enforce_capacity()

    def _segment_feature_tokens(self, item: MemoryItem) -> set:
        arr = np.asarray(item.series)
        if arr.size < 2:
            return {"low_information"}
        mean = float(np.mean(arr))
        std = float(np.std(arr)) + 1e-9
        norm = (arr - mean) / std
        slope = (
            float(np.polyfit(np.arange(arr.size) / max(1, arr.size - 1), norm, 1)[0])
            if arr.size >= 5
            else 0.0
        )
        half = max(1, arr.size // 2)
        vol_ratio = float((np.std(arr[half:]) + 1e-9) / (np.std(arr[:half]) + 1e-9))
        spike = float(np.max(np.abs(norm)))
        tokens = {
            f"slope_{'pos' if slope > 0.2 else 'neg' if slope < -0.2 else 'flat'}",
            f"vol_{'inc' if vol_ratio > 1.3 else 'dec' if vol_ratio < 0.77 else 'stable'}",
            f"spike_{'high' if spike > 2.5 else 'low'}",
            f"mean_{round(mean, 1)}",
        }
        return tokens

    def pattern_priorities(self) -> Dict[str, float]:
        if not self.items:
            return {}
        counts: Dict[str, int] = {}
        feature_sets: Dict[str, set] = {}
        for item in self.items:
            p = (item.pattern_type or "unknown").lower()
            counts[p] = counts.get(p, 0) + 1
            feature_sets.setdefault(p, set()).update(self._segment_feature_tokens(item))

        total = sum(counts.values()) or 1
        priorities: Dict[str, float] = {}
        for p, count in counts.items():
            prob = count / total
            own = feature_sets.get(p, set())
            others: set = set()
            for q, feats in feature_sets.items():
                if q != p:
                    others.update(feats)

            eta = (len(own & others) / len(own)) if own else 0.0
            priorities[p] = -math.log(prob) - PATTERN_PRIORITY_LAMBDA * eta
        return priorities

    def _block_priority(self, block: PatternBlock, priorities: Dict[str, float]) -> float:
        return float(priorities.get((block.pattern_type or "unknown").lower(), 0.0))

    @staticmethod
    def _entry_bytes(item):
        return len(json.dumps(item.to_dict(), ensure_ascii=False, allow_nan=False).encode()) + 2

    def enforce_capacity(self) -> None:
        while self.items and (len(self.items) > self.max_items or self.used_bytes > self.max_bytes):
            priorities = self.pattern_priorities()
            victim = min(self.blocks, key=lambda block: self._block_priority(block, priorities))
            self.used_bytes -= sum(self._entry_bytes(item) for item in victim.items)
            if len(victim.items) > 1:
                victim.merge_items()
                self.used_bytes += self._entry_bytes(victim.items[0])
            else:
                self.blocks.remove(victim)
            self.items = [item for block in self.blocks for item in block.items]

    def retrieve(self, intent, k=EVIDENCE_TOP_K):
        if not 0 <= k <= EVIDENCE_TOP_K:
            raise ValueError(f"Expected k in [0, {EVIDENCE_TOP_K}]")
        if not k:
            return []
        query_text = intent.original_query
        pattern_types = intent.pattern_types
        q_start, q_end = intent.time_range.start, intent.time_range.end
        relation = getattr(intent, "relation", "")
        anchors = {p.lower() for p in getattr(intent, "anchor_patterns", [])}
        pivot = None
        if relation and anchors:
            matched = [
                it
                for it in self.items
                if (it.pattern_type or "").lower() in anchors
                and (q_start is None or it.time_end >= q_start)
                and (q_end is None or it.time_start <= q_end)
            ]
            if matched:
                if relation == "after":
                    pivot = max(matched, key=lambda it: (it.time_end, it.time_start))
                    q_start = pivot.time_end + 1 if q_start is None else max(q_start, pivot.time_end + 1)
                elif relation == "before":
                    pivot = min(matched, key=lambda it: (it.time_start, it.time_end))
                    q_end = pivot.time_start - 1 if q_end is None else min(q_end, pivot.time_start - 1)
        if self.query_encoder is None:
            raise ValueError("Aligned query encoder is required for block retrieval")
        encode = self.query_encoder
        q_vec = np.asarray(encode(query_text or " ".join(pattern_types)), dtype=np.float32).reshape(
            -1
        )
        if not np.isfinite(q_vec).all() or not np.any(q_vec):
            raise ValueError("Invalid aligned query embedding")

        # Filter by time before scoring.
        blocks = self.blocks
        if q_start is not None or q_end is not None:
            blocks = self.group_blocks(
                [
                    it
                    for it in self.items
                    if (q_start is None or it.time_end >= q_start)
                    and (q_end is None or it.time_start <= q_end)
                ]
            )
        pattern_lower = {p.lower() for p in pattern_types}

        def _score_blocks() -> List[Tuple[float, PatternBlock]]:
            out: List[Tuple[float, PatternBlock]] = []
            for block in blocks:
                if pattern_lower and block.pattern_type.lower() not in pattern_lower:
                    continue
                vector = block.block_embedding
                if vector is None or vector.shape != q_vec.shape or not np.isfinite(vector).all():
                    raise ValueError(
                        "Expected complete, dimension-matched visual and query embeddings"
                    )
                score = cosine_similarity(q_vec, vector)
                out.append((score, block))
            return out

        candidates = _score_blocks()
        candidates.sort(key=lambda x: x[0], reverse=True)
        items: List[MemoryItem] = []
        budget = k - 1 if pivot is not None and k > 0 else k
        for _, block in candidates:
            for item in block.items:
                items.append(item)
                if len(items) >= budget:
                    break
            if len(items) >= budget:
                break
        if pivot is not None and not any(
            item.variable == pivot.variable
            and item.time_start == pivot.time_start
            and item.time_end == pivot.time_end
            for item in items
        ):
            items.append(pivot)
        items.sort(key=lambda it: (it.time_start, it.time_end))

        return items
