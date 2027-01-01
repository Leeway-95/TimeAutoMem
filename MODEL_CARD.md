---
license: apache-2.0
base_model: Qwen/Qwen3-VL-4B-Instruct
tags:
  - time-series
  - question-answering
---

# Qwen3-TSVL-4B

Qwen3-TSVL-4B is a fine-tuned derivative of
[Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).

## License

The base model is licensed under the Apache License, Version 2.0.
This derivative remains under Apache-2.0. Redistribution must retain the
Apache-2.0 license text and notices.

Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0
The Apache-2.0 text is also included in the TimeAutoMem `NOTICE` file.

## Intended use

Streaming time-series question answering with TimeAutoMem:
https://github.com/Leeway-95/TimeAutoMem

## Training

The model is trained from Qwen3-VL-4B-Instruct with the TimeAutoMem caption
and tool-calling recipe. See the repository README.
