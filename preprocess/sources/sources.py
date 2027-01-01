import json
import os
import random

from .. import viewer
from ..config import SEED, TASK_DIRS, VIZ_DIR
from .prediction import build_prediction
from .reasoning import build_reasoning
from .streams import write_csv, write_jsonl
from .understanding import build_understanding


def main():
    random.seed(SEED)
    print(
        "Building understanding: one dense univariate understanding-tsqa stream "
        "with 96 time-pattern intervals (8 patterns x 4 lengths x "
        "(2 real + 1 synthetic)); intervals are patterns, not clue events ..."
    )
    u_streams, u_flat = build_understanding()
    print("Building reasoning clues: one sparse MULTIVARIATE stream per dataset ...")
    r_streams, r_flat = build_reasoning()
    print("Building prediction clues: 6 real TimeCAP streams + constructed MV streams ...")
    p_streams, p_flat = build_prediction()

    bundle = {
        "understanding": (u_streams, u_flat),
        "reasoning": (r_streams, r_flat),
        "prediction": (p_streams, p_flat),
    }
    csv_fields = [
        "stream_id",
        "dataset",
        "clue_id",
        "variable",
        "start",
        "end",
        "pattern",
        "pattern_zh",
        "category",
        "priority",
        "reasoning_type",
        "event_en",
        "event_zh",
        "event_flag",
        "question_en",
        "question_zh",
        "answer_en",
        "answer_zh",
        "qa_gain_en",
        "qa_gain_zh",
        "question",
        "answer",
    ]
    for task, (streams, flat) in bundle.items():
        d = TASK_DIRS[task]
        os.makedirs(d, exist_ok=True)
        write_jsonl(os.path.join(d, f"clue_{task}.jsonl"), streams)
        write_csv(os.path.join(d, f"{task}_clues.csv"), flat, csv_fields)
        print(f"  {task}: {len(streams)} stream(s), {len(flat)} clues -> {d}")

    payload = viewer.build_viz_payload(bundle)
    os.makedirs(os.path.join(VIZ_DIR, "assets"), exist_ok=True)
    out = os.path.join(VIZ_DIR, "assets", "data.js")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("window.CLUE_DATA = ")
        json.dump(payload, fh, ensure_ascii=False)
        fh.write(";\n")
    print(f"  website payload -> {out} ({os.path.getsize(out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
