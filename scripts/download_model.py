"""Download Qwen3-TSVL-4B from Hugging Face."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "Leeway2027/Qwen3-TSVL-4B"
DEFAULT_DIR = Path("models") / "Qwen3-TSVL-4B"


def download(local_dir=DEFAULT_DIR):
    path = Path(local_dir)
    path.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=REPO_ID, local_dir=str(path))
    return path


def main():
    parser = argparse.ArgumentParser(description="Download Qwen3-TSVL-4B")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    path = download(args.output_dir)
    print(path.resolve())


if __name__ == "__main__":
    main()
