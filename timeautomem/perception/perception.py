import os
from typing import List, Tuple

import numpy as np

from ..plots import plot_time_series
from .memory import MemoryItem
from .segmentation import (
    _robust_scale,
    boundary_refinement_tool,
    classify_subsequence,
    detect_change_points,
)


class AutonomousPerceptionMemory:
    def __init__(self, memory_pool, plot_dir, reader):
        if reader is None:
            raise ValueError("Qwen3-TSVL-4B reader is required for perception")
        self.memory_pool = memory_pool
        self.plot_dir = plot_dir
        self.reader = reader
        self.extract = reader.extract

    def segment_stream(self, series: np.ndarray) -> List[Tuple[int, int]]:
        arr = np.asarray(series, dtype=np.float64).reshape(-1)
        if arr.size < 4:
            return [(0, max(0, arr.size - 1))]
        coarse = list(detect_change_points(arr))
        # Keep isolated spikes that mean-shift detection can miss.
        spike_boundaries: List[int] = []
        radius = 8
        for i, value in enumerate(arr):
            local = arr[max(0, i - radius) : min(arr.size, i + radius + 1)]
            median = float(np.median(local))
            scale = _robust_scale(local)
            if abs(value - median) <= 4.5 * scale:
                continue
            left_ok = i == 0 or abs(arr[i - 1] - median) < 0.6 * abs(value - median)
            right_ok = i == arr.size - 1 or abs(arr[i + 1] - median) < 0.6 * abs(value - median)
            if left_ok and right_ok:
                spike_boundaries.extend([i - 1, i + 1])
        refined = list(spike_boundaries)
        for b in sorted(set(coarse)):
            if 0 < b < arr.size - 1:
                refined.append(self._refine_boundary(arr, int(b)))
        boundaries = sorted({b for b in refined if 0 < b < arr.size - 1})
        points = [0] + boundaries + [arr.size - 1]
        segments = []
        for a, b in zip(points[:-1], points[1:]):
            if b > a:
                segments.append((int(a), int(b)))
        segments = self._zoom_nested(arr, segments or [(0, arr.size - 1)])
        return self._merge_same_pattern(arr, segments)

    def _zoom_nested(self, series: np.ndarray, segments: List[Tuple[int, int]]):
        zoomed = []
        for start, end in segments:
            zoomed.append((start, end))
            if end - start < 16:
                continue
            local = series[start : end + 1]
            extra = []
            radius = 8
            for peak, value in enumerate(local):
                window = local[max(0, peak - radius) : min(local.size, peak + radius + 1)]
                median = float(np.median(window))
                scale = _robust_scale(window)
                if abs(value - median) <= 4.5 * scale:
                    continue
                left_ok = peak == 0 or abs(local[peak - 1] - median) < 0.6 * abs(value - median)
                right_ok = peak == local.size - 1 or abs(local[peak + 1] - median) < 0.6 * abs(
                    value - median
                )
                if not (left_ok and right_ok):
                    continue
                left = start + max(0, peak - 1)
                right = start + min(local.size - 1, peak + 1)
                if left > start:
                    extra.append(left)
                if right < end:
                    extra.append(right)
            if not extra or len(extra) > 6:
                continue
            bounds = sorted({start, end, *extra})
            zoomed.pop()
            for a, b in zip(bounds[:-1], bounds[1:]):
                if b > a:
                    zoomed.append((int(a), int(b)))
        return zoomed

    def _merge_same_pattern(self, series: np.ndarray, segments: List[Tuple[int, int]]):
        if not segments:
            return segments
        merged = [segments[0]]
        for start, end in segments[1:]:
            prev_start, prev_end = merged[-1]
            left = classify_subsequence(series[prev_start : prev_end + 1])
            right = classify_subsequence(series[start : end + 1])
            joined = classify_subsequence(series[prev_start : end + 1])
            spike = "Sudden Spike Outlier"
            seasonal = joined.endswith("Seasonality") and spike not in {left, right}
            if left == spike or right == spike:
                merged.append((start, end))
            elif left == right == joined or seasonal:
                merged[-1] = (prev_start, end)
            else:
                merged.append((start, end))
        return merged

    def _refine_boundary(self, series: np.ndarray, candidate: int) -> int:
        split = boundary_refinement_tool.refine_boundary(series, candidate)

        return self._visual_refine(series, split) if series.size >= 8 else split

    def _visual_refine(self, series: np.ndarray, candidate: int, radius: int = 2) -> int:
        best_b, best_gap = candidate, -1.0
        for b in range(max(1, candidate - radius), min(series.size - 1, candidate + radius + 1)):
            left = series[max(0, b - 4) : b]
            right = series[b : min(series.size, b + 4)]
            if left.size < 2 or right.size < 2:
                continue
            left_path = os.path.join(self.plot_dir, f"_left_{b}.png")
            right_path = os.path.join(self.plot_dir, f"_right_{b}.png")
            try:
                plot_time_series(left.tolist(), left_path)
                plot_time_series(right.tolist(), right_path)
                sim = float(
                    np.dot(
                        self.extract(left_path),
                        self.extract(right_path),
                    )
                )
                if 1.0 - sim > best_gap:
                    best_gap, best_b = 1.0 - sim, b
            finally:
                for p in (left_path, right_path):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
        return best_b

    def perceive(self, series, offset=0, variable=None):
        arr = np.asarray(series, dtype=np.float64)
        if arr.ndim != 1 or not np.isfinite(arr).all():
            raise ValueError("Expected a finite univariate chunk")
        if not arr.size:
            return
        for start, end in self.segment_stream(arr):
            left, right = start + offset, end + offset
            seg = arr[start : end + 1]
            if len(seg) > 1024:
                seg = seg[np.linspace(0, len(seg) - 1, 1024, dtype=int)]
            path = os.path.join(self.plot_dir, f"{left}_{right}.png")
            plot_time_series(seg, path)
            pattern, _ = self.reader.pattern_segment(path, left, right)
            caption = self.reader.describe(path, left, right, pattern)
            if pattern != "Normal":
                self.memory_pool.add_item(
                    MemoryItem(
                        seg.tolist(), left, right, pattern, caption, self.extract(path), variable
                    )
                )
