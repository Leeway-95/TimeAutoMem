"""Download Qwen3-TSVL-4B if needed and replay the public dataset sample."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models" / "Qwen3-TSVL-4B"
DEFAULT_EVENTS = ROOT / "dataset" / "events.jsonl"
DEFAULT_MEMORY_EVENTS = ROOT / "dataset" / "memory_events.jsonl"
DEFAULT_MEMORY = ROOT / "memory"


def ensure_checkpoint(path):
    path = Path(path)
    if path.is_dir() and any(path.iterdir()):
        return path
    subprocess.check_call(
        [sys.executable, str(ROOT / "scripts" / "download_model.py"), "--output-dir", str(path)]
    )
    return path


def replay(events, checkpoint, extra=()):
    cmd = [
        sys.executable,
        "-m",
        "timeautomem.replay",
        str(events),
        "--checkpoint",
        str(checkpoint),
        "--window",
        "256",
        *extra,
    ]
    subprocess.check_call(cmd, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description="Run TimeAutoMem on the public dataset sample")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--skip-memory", action="store_true")
    args = parser.parse_args()
    checkpoint = ensure_checkpoint(args.checkpoint)
    replay(args.events, checkpoint)
    if not args.skip_memory:
        replay(DEFAULT_MEMORY_EVENTS, checkpoint, extra=["--load-memory", str(DEFAULT_MEMORY)])


if __name__ == "__main__":
    main()
