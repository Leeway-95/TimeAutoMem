import argparse
import json
from pathlib import Path

from timeautomem.perception.persist import load_memory, save_memory
from timeautomem.pipeline import add_replay_options, load_reader, process_event


def events(path):
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description="Replay an ordered JSONL stream")
    parser.add_argument("input", help="Ordered JSONL file")
    add_replay_options(parser)
    parser.add_argument("--load-memory", type=Path, help="Load a block directory or a single file")
    parser.add_argument(
        "--save-memory",
        type=Path,
        nargs="?",
        const=Path("memory"),
        help="Write a JSON/NPZ pair per block, or use a .json path for a combined pair",
    )
    args = parser.parse_args()
    if args.save_memory:
        targets = (args.save_memory, args.save_memory.with_suffix(".npz"))
        if any(p.resolve() == Path(args.input).resolve() for p in targets):
            parser.error("Choose a memory path different from the input file")
    reader = load_reader(args.checkpoint)
    states = {}
    if args.load_memory:
        state = load_memory(args.load_memory, reader=reader)
        states[json.loads(state)["stream"]] = state
    for event in events(args.input):
        key = event["stream"]
        if args.load_memory and key not in states:
            parser.error("Input stream does not match the loaded memory")
        states[key], result = process_event(
            event, states.get(key), reader=reader, window=args.window, k=args.top_k
        )
        print(json.dumps(result, ensure_ascii=False))

    if args.save_memory:
        if len(states) != 1:
            parser.error("--save-memory requires exactly one stream")
        save_memory(args.save_memory, next(iter(states.values())), reader=reader)


if __name__ == "__main__":
    main()
