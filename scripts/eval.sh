#!/usr/bin/env bash
# Usage: bash scripts/eval.sh [understanding|reasoning|prediction] [method] [model] [output]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TASK="${1:-understanding}"
METHOD="${2:-window}"
MODEL="${3:-gpt-4o-0806}"
OUT="${4:-output/${TASK}-${METHOD}-${MODEL}.jsonl}"
EXTRA=()
if [ "${DRY_RUN:-0}" = "1" ]; then
  EXTRA+=(--dry-run)
fi
if [ -n "${TIMECAP_DIR:-}" ]; then
  EXTRA+=(--timecap-dir "$TIMECAP_DIR")
fi
LIMIT_ARGS=()
if [ -n "${LIMIT:-}" ]; then
  LIMIT_ARGS+=(--limit "$LIMIT")
fi
python -m evaluation.run --task "$TASK" --method "$METHOD" --model "$MODEL" --output "$OUT" "${LIMIT_ARGS[@]}" "${EXTRA[@]}"
GOLD="dataset/${TASK}.jsonl"
python -m evaluation.score --task "$TASK" --gold "$GOLD" --pred "$OUT"
