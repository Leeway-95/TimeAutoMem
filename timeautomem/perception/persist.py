import base64
import io
import json
import re
from pathlib import Path

import numpy as np

from .memory import MemoryItem, MemoryPool


def _blocks(items):
    rows = {id(item): i for i, item in enumerate(items)}
    blocks = MemoryPool.group_blocks(items)
    metadata = [
        {
            "time_start": block.time_start,
            "time_end": block.time_end,
            "pattern_type": block.pattern_type,
            **({"variable": block.variable} if block.variable is not None else {}),
            "item_rows": [rows[id(item)] for item in block.items],
        }
        for block in blocks
    ]
    return metadata, [block.block_embedding for block in blocks]


def _matrix(vectors):
    if not vectors:
        return np.empty((0, 0), dtype=np.float32)
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("Expected finite, equal-width embedding vectors")
    return matrix


def save_memory(path, state, *, reader):
    path = Path(path)
    data = json.loads(state)
    items = [MemoryItem.from_dict(row) for row in data.pop("items")]
    if path.suffix == ".json":
        _write_block(path, data, items, reader)
        return
    blocks = MemoryPool.group_blocks(items)
    files = {}
    counts = {}
    for block in blocks:
        name = re.sub(r"[^a-z0-9]+", "_", block.pattern_type.lower()).strip("_") or "pattern"
        counts[name] = counts.get(name, 0) + 1
        suffix = f"_{counts[name]}" if counts[name] > 1 else ""
        file = path / f"{name}{suffix}.json"
        if file in files:
            raise ValueError(f"Duplicate block filename: {file.name}")
        files[file] = block.items
    if not files:
        files[path / "empty.json"] = []
    expected = set(files) | {file.with_suffix(".npz") for file in files}
    if (set(path.glob("*.json")) | set(path.glob("*.npz"))) - expected:
        raise ValueError("Choose a fresh directory to avoid mixing persisted memory")
    for file, members in files.items():
        _write_block(file, data.copy(), members, reader)


def _write_block(path, data, items, reader):
    data["blocks"], means = _blocks(items)
    visual = _matrix([item.visual_embedding for item in items])
    entries = [
        {
            "time_start": item.time_start,
            "time_end": item.time_end,
            "caption": item.caption,
            "series": item.series,
        }
        for item in items
    ]
    for block in data["blocks"]:
        block["items"] = [entries[i] for i in block["item_rows"]]
    embeddings = path.with_suffix(".npz")
    data["embeddings"] = {"file": embeddings.name, "dimension": visual.shape[1]}
    if reader is None:
        raise ValueError("Aligned reader is required to persist memory")
    data["embeddings"]["encoder"] = "aligned-reader"
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    np.savez_compressed(embeddings, visual_embeddings=visual, block_embeddings=_matrix(means))
    path.write_text(metadata + "\n", encoding="utf-8")


def _unpack_blocks(blocks):
    entries = [None] * sum(len(block["items"]) for block in blocks)
    for block in blocks:
        for i, row in zip(block["item_rows"], block.pop("items"), strict=True):
            if type(i) is not int or not 0 <= i < len(entries) or entries[i] is not None:
                raise ValueError("Each visual row must belong to exactly one block")
            entries[i] = {
                **row,
                "pattern_type": block["pattern_type"],
                "variable": block.get("variable"),
            }
    return entries


def _read_block(path, reader):
    data = json.loads(path.read_text(encoding="utf-8"))
    if "items" not in data:
        data["items"] = _unpack_blocks(data["blocks"])
    spec = data.pop("embeddings")
    embeddings = path.with_suffix(".npz")
    if reader is None:
        raise ValueError("Aligned reader is required to restore memory")
    if spec.get("encoder") != "aligned-reader":
        raise ValueError("Persisted encoder does not match this replay")
    if "npz_base64" in spec:
        embeddings = io.BytesIO(base64.b64decode(spec["npz_base64"], validate=True))
    elif spec["file"] != embeddings.name:
        raise ValueError("Memory filename does not match its embedding file")
    with np.load(embeddings, allow_pickle=False) as archive:
        visual = archive["visual_embeddings"]
        means = archive["block_embeddings"]
    for matrix, rows in ((visual, data["items"]), (means, data["blocks"])):
        if (
            matrix.dtype != np.float32
            or matrix.shape != (len(rows), spec["dimension"])
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("Invalid embedding matrix for this memory block")
    for row, vector in zip(data["items"], visual):
        row["visual_embedding"] = vector.tolist()
    blocks, expected = _blocks([MemoryItem.from_dict(row) for row in data["items"]])
    if data.pop("blocks") != blocks or not np.allclose(means, _matrix(expected)):
        raise ValueError("Stored blocks do not match the retained entries")
    return data


def load_memory(path, *, reader):
    path = Path(path)
    if path.is_dir():
        paths = sorted(path.glob("*.json"))
        if not paths:
            raise ValueError("No memory blocks found")
        if set(path.glob("*.npz")) - {file.with_suffix(".npz") for file in paths}:
            raise ValueError("Found embeddings without matching JSON metadata")
        items = []
        context = None
        for file in paths:
            data = _read_block(file, reader)
            items.extend(data.pop("items"))
            if context is not None and data != context:
                raise ValueError("Blocks must share a stream, dataset and cursor")
            context = data
        items.sort(key=lambda row: (row["time_start"], row["time_end"]))
        data = {**context, "items": items}
    else:
        data = _read_block(path, reader)
    return json.dumps(data, ensure_ascii=False, allow_nan=False)
