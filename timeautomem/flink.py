import argparse
import json
import sys
from pathlib import Path

from pyflink.common import Types, WatermarkStrategy
from pyflink.datastream import (
    KeyedProcessFunction,
    RuntimeExecutionMode,
    StreamExecutionEnvironment,
)
from pyflink.datastream.connectors.file_system import FileSource, StreamFormat
from pyflink.datastream.state import ValueStateDescriptor

from timeautomem.perception.memory import EVIDENCE_TOP_K
from timeautomem.pipeline import add_replay_options, load_reader, process_event


class StreamQA(KeyedProcessFunction):
    def __init__(self, checkpoint, window=256, batch=False, top_k=EVIDENCE_TOP_K):
        if not checkpoint:
            raise ValueError("A Qwen3-TSVL-4B checkpoint is required")
        self.checkpoint = checkpoint
        self.window = window
        self.batch = batch
        self.top_k = top_k

    def open(self, runtime_context):
        self.reader = load_reader(self.checkpoint)
        if not self.batch:
            self.state = runtime_context.get_state(
                ValueStateDescriptor("memory-v1", Types.STRING())
            )

    def process_element(self, event, _ctx):
        previous = None if self.batch else self.state.value()
        memory, result = process_event(
            event, previous, reader=self.reader, window=self.window, k=self.top_k
        )
        if not self.batch and event.get("values"):
            self.state.update(memory)
        yield json.dumps(result, ensure_ascii=False)


def attach(lines, **options):
    events = lines.map(json.loads)
    return events.key_by(lambda event: event["stream"], key_type=Types.STRING()).process(
        StreamQA(**options), output_type=Types.STRING()
    )


def main():
    parser = argparse.ArgumentParser(description="Replay JSONL with Flink 1.18")
    parser.add_argument("input", type=Path)
    add_replay_options(parser)
    parser.add_argument("--batch", action="store_true", help="One complete prefix per row")
    args = parser.parse_args()
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(1)
    env.set_python_executable(sys.executable)
    env.add_python_file(str(Path(__file__).resolve().parents[1]))
    if args.batch:
        env.set_runtime_mode(RuntimeExecutionMode.BATCH)
    else:
        env.set_runtime_mode(RuntimeExecutionMode.STREAMING)
        env.enable_checkpointing(60_000)
    source = FileSource.for_record_stream_format(
        StreamFormat.text_line_format(), args.input.resolve(strict=True).as_uri()
    ).build()
    lines = env.from_source(source, WatermarkStrategy.no_watermarks(), "TimeAutoMem JSONL")
    checkpoint = str(args.checkpoint.resolve(strict=True))
    attach(
        lines, checkpoint=checkpoint, window=args.window, batch=args.batch, top_k=args.top_k
    ).print()
    env.execute("TimeAutoMem")


if __name__ == "__main__":
    main()
