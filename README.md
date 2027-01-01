# TimeAutoMem: Pattern-Aware Autonomous Memory for Streaming Time Series Question Answering

[![GitHub Stars](https://img.shields.io/github/stars/Leeway-95/TimeAutoMem?style=social)](https://github.com/Leeway-95/TimeAutoMem/stargazers)
![Topic](https://img.shields.io/badge/Streaming%20Time%20Series-Question%20Answering-blueviolet)

<!--
[![How to Cite](https://img.shields.io/badge/Cite-bibtex-orange)](#citation)
-->

✨ If you find our work useful for your research, please consider giving it a <strong>star ⭐ on GitHub</strong> to stay updated with future releases.


<!--
<img src="https://github.com/user-attachments/assets/387015cb-2f6f-4b61-81e4-10815b364528" style="width:65;height:30px;"
<img src="./TimeAutoMem-icon.png" style="width:65px;height:45px;"> 
-->

<!--
[[🧰 **Training Scripts**]](https://github.com/xiezhe-24/ChatTS-Training) ·
[[📚 **Training Datasets**]](https://huggingface.co/datasets/ChatTSRepo/ChatTS-Training-Dataset) ·
[[🧪 **Evaluation Datasets**]](https://doi.org/10.5281/zenodo.14349206)
![Topic](https://img.shields.io/badge/Streaming%20Time%20Series%20-%20LLM--Agent-blueviolet)
[![huggingface](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E)](https://huggingface.co/Leeway2027/Qwen3-TSVL-4B)
[![DOI](https://zenodo.org/badge/DOI/Datasets.svg)](https://doi.org/10.5281/zenodo.14349206)
![Stars](https://img.shields.io/github/stars/Leeway-95/TimeAutoMem)
![Forks](https://img.shields.io/github/forks/Leeway-95/TimeAutoMem)
-->

<!--[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Qwen3-TSVL-4B-Web%20Demo-blue)](https://huggingface.co/spaces/Leeway2027/Qwen3-TSVL-4B)-->

<!--
This repository provides the code for our paper.
>  ✨ If you find our work useful for your research, please consider giving it a <strong>star ⭐ on GitHub</strong> to stay updated with future releases.
-->
<!--
## Demonstration
https://github.com/user-attachments/assets/5ae6cd92-19d5-43d1-855b-3d2670bce14f
-->

<!--
## Key Features
TimeAutoMem can be directly applied to any LLMs without retraining:
- ✅ **Native support for multivariate time series**
-->

## Abstract
Streaming time series evolve continuously. Existing Time Series Question Answering (TSQA) methods primarily focus on temporal modeling yet lack evidence management beyond the context windows of Large Language Models (LLMs). This limitation is crucial in monitoring systems, such as database AIOps, posing two fundamental challenges: (1) temporal semantic drift and (2) temporal context reconstruction. To this end, we propose **TimeAutoMem**, a streaming **Time** series question answering framework with pattern-aware **Auto**nomous **Mem**ory. It consists of two stages: (a) Autonomous Perception Memory stage trains an agentic time-series LLM to autonomously detect and maintain temporal memory without human intervention; and (b) Memory-Augmented Reasoning stage identifies user intents to retrieve evidence and reasoning policies for high-quality answers. Extensive experiments demonstrate that TimeAutoMem outperforms state-of-the-art methods.

<br>
<p align="left">
<img width="970" alt="image" src="./figures/definition.png" />
<p>

Comparison of three paradigms: (a) perception and reasoning paradigm lacks memory (e.g., ChatTS). (b) memory and reasoning paradigm lacks temporal perception and relies on isolated evidence (e.g., InfLLM). (c) perception, memory and reasoning paradigm has both temporal perception for memory and reasoning with evidence chains (e.g., our TimeAutoMem).

## [🌐 **Web Demo**](http://cdblp.ruc-wamdm.cn/AsTimeQA)
We implemented a streaming TSQA [System Demo](http://cdblp.ruc-wamdm.cn/AsTimeQA) with [🤗 Qwen3-TSVL-4B](https://huggingface.co/Leeway2027/Qwen3-TSVL-4B) for streaming time series perception.

## Dependencies
* Python 3.12
* numpy==1.26.4
* numba==0.61.0
* pandas==2.3.1
* apache-flink==2.1.0

```bash
git clone https://github.com/Leeway-95/TimeAutoMem.git
cd TimeAutoMem
python -m pip install -r requirements.txt
```

<!--
## Datasets
1. Understanding task dataset can be downloaded from [TSQA](https://huggingface.co/datasets/ChengsenWang/TSQA).
2. Reasoning task datasets can be downloaded from [Oracle](https://zenodo.org/records/6955909), [AIOps](https://github.com/netmanaiops/kpi-anomaly-detection), [WeatherQA](https://www.bgc-jena.mpg.de/wetter), [NAB](https://github.com/numenta/NAB), and [MCQ2](https://github.com/behavioral-data/TSandLanguage).
3. Prediction task datasets can be downloaded from [Weather](https://github.com/geon0325/TimeCAP/tree/main/dataset/weather), [Finance](https://github.com/geon0325/TimeCAP/tree/main/dataset/finance), and [Healthcare](https://github.com/geon0325/TimeCAP/tree/main/dataset/healthcare).
-->
## Usages
### Stream version

```bash
python -m timeautomem.flink dataset/events.jsonl --checkpoint /path/to/Qwen3-TSVL-4B --window 256
```

### Batch version

```bash
python -m timeautomem.flink dataset/events.jsonl --checkpoint /path/to/Qwen3-TSVL-4B --window 256 --batch
```

### JSONL replay

```bash
python -m timeautomem.replay dataset/events.jsonl --checkpoint /path/to/Qwen3-TSVL-4B --window 256
```

### Public sample

```bash
bash scripts/run.sh
```

This downloads [Qwen3-TSVL-4B](https://huggingface.co/Leeway2027/Qwen3-TSVL-4B), replays `dataset/events.jsonl`, and queries the example blocks in `memory/`.

### Paper evaluation
- `dataset/understanding.jsonl`
- `dataset/reasoning.jsonl`
- `dataset/prediction.jsonl`

```bash
python -m evaluation.run --task understanding --method window --model gpt-4o-0806 --output output/understanding-window-gpt4o.jsonl
python -m evaluation.score --task understanding --gold dataset/understanding.jsonl --pred output/understanding-window-gpt4o.jsonl
bash scripts/eval.sh understanding infllm gemini-3-pro
bash scripts/eval.sh reasoning window gpt-4o-0806
TIMECAP_DIR=/path/to/TimeCAP bash scripts/eval.sh prediction window gpt-4o-0806
```
The model versions used in the experiments are time-sensitive and can be replaced with the latest versions.

### Training

```bash
python -m training.synthetic_patterns
python -m training.captions
python -m training.tool_trajectories
python -m training.finetune --recipe paper --model /path/to/Qwen3-VL-4B-Instruct \
  --captions train.json --tools train.jsonl --validation-captions val.json \
  --validation-tools val.jsonl --output-dir local/models/run --check-only
```

## Layout

```text
TimeAutoMem/
├── .gitignore
├── README.md
├── LICENSE
├── NOTICE
├── MODEL_CARD.md
├── requirements.txt
├── timeautomem/
│   ├── __init__.py
│   ├── perception/          # Stage 1: Autonomous Perception Memory
│   │   ├── __init__.py
│   │   ├── segmentation.py
│   │   ├── perception.py
│   │   ├── memory.py
│   │   └── persist.py
│   ├── reasoning/           # Stage 2: Memory-Augmented Reasoning
│   │   ├── __init__.py
│   │   ├── intent.py
│   │   ├── evidence.py
│   │   ├── policy.py
│   │   └── policies/
│   │       ├── temporal_understanding.md
│   │       ├── temporal_inductive.md
│   │       ├── temporal_deductive.md
│   │       ├── temporal_causal.md
│   │       ├── temporal_comparison.md
│   │       ├── temporal_prediction.md
│   │       ├── domain_healthcare.md
│   │       ├── domain_finance.md
│   │       ├── domain_weather.md
│   │       └── domain_general.md
│   ├── reader.py
│   ├── alignment.py
│   ├── plots.py
│   ├── pipeline.py
│   ├── replay.py
│   └── flink.py
├── training/
│   ├── __init__.py
│   ├── synthetic_patterns.py
│   ├── captions.py
│   ├── tool_trajectories.py
│   └── finetune.py
├── preprocess/
│   ├── __init__.py
│   ├── sources/             # Data Sources
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   ├── sources.py
│   │   ├── streams.py
│   │   ├── understanding.py
│   │   ├── reasoning.py
│   │   └── prediction.py
│   ├── clues/               # Clue Alignment
│   │   ├── __init__.py
│   │   ├── clues.py
│   │   └── patterns.py
│   ├── chains.py            # Chain Construction
│   ├── audit.py             # Dependency Check
│   ├── streamtsqa.py
│   ├── viewer.py
│   ├── config.py
│   └── config/
│       ├── patterns.json
│       ├── clue_library.json
│       ├── qa_templates.json
│       ├── streaming_qa_text.json
│       ├── evaluation_zh.json
│       └── viewer_research.json
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py
│   ├── score.py
│   ├── baselines.py
│   └── run.py
├── figures/
│   └── definition.png
├── dataset/
│   ├── understanding.jsonl
│   ├── reasoning.jsonl
│   ├── prediction.jsonl
│   ├── events.jsonl
│   ├── memory_events.jsonl
│   ├── RECONSTRUCTION.md
│   └── LICENSE
├── memory/
│   ├── sudden_spike_outlier.json / .npz
│   ├── level_shift_outlier.json / .npz
│   ├── upward_trend.json / .npz
│   ├── downward_trend.json / .npz
│   ├── fixed_seasonality.json / .npz
│   ├── shifting_seasonality.json / .npz
│   ├── increased_volatility.json / .npz
│   └── decreased_volatility.json / .npz
└── scripts/
    ├── download_model.py
    ├── run.py
    ├── run.sh
    ├── eval.sh
    ├── prepare_public_data.py
    └── build_dataset.py
```

## License

Original TimeAutoMem code is released under the MIT License in `LICENSE`. Third-party methods, datasets, and model weights keep their original licenses. Required third-party notices and license texts are in `NOTICE`.

ClaSP/ClaSPy and ClaSS are BSD-3-Clause. `timeautomem/perception/segmentation.py` retains those notices. Qwen3-TSVL-4B is a derivative of Apache-2.0 Qwen3-VL-4B-Instruct; keep `MODEL_CARD.md` with the weights.

<!--
## Contact Us
For inquiries or further assistance, contact us at [leeway@ruc.edu.cn](mailto:leeway@ruc.edu.cn).
-->
