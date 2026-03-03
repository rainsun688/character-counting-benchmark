# Character Counting Benchmark

Benchmark and evaluation code for the paper:

> **Counting Characters: A Comprehensive Benchmark for Evaluating Character-Level Understanding in Large Language Models**

## Overview

This repository provides:

- A **5,000-sample benchmark dataset** covering five character-counting task types
- **Evaluation scripts** to run 7–9B open-weight LLMs locally (single RTX 4090)
- **Canonical results** for eight models across four prompting strategies
- **Figure generation** to reproduce all paper figures

## Repository Structure

```
├── benchmark_data/
│   ├── generate_dataset.py             # Regenerate the dataset (seed=42)
│   └── word_lists.py                   # Source word lists (EN/ZH/ES/FR)
├── code_run/
│   ├── benchmark_dataset.json          # Pre-generated 5,000-sample dataset
│   ├── experimental_results_8models.json  # Canonical experimental results
│   ├── run_evaluation.py               # Main evaluation pipeline
│   ├── generate_figures.py             # Generate paper figures (PDF)
│   └── check_paper_consistency.py      # Verify paper numbers vs JSON
├── tests/
│   └── test_core.py                    # Unit tests
├── requirements.txt
└── LICENSE
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Reproduce paper figures

```bash
python code_run/generate_figures.py
```

Figures are saved to `paper_latex/` (create the directory first if needed, or use `--out-dir`).

### 3. Run evaluation on a single model (smoke test)

```bash
python code_run/run_evaluation.py --models Qwen2.5-7B --max-samples 50
```

### 4. Full evaluation (all 8 models)

```bash
python code_run/run_evaluation.py --models all --batch-size 16
```

Results are written to `code_run/runs/<timestamp>/`.

### 5. Regenerate the dataset

```bash
cd benchmark_data && python generate_dataset.py
```

Requires HuggingFace tokenizers for token-count metadata (auto-downloaded on first run).

### 6. Run tests

```bash
pip install pytest
python -m pytest tests/ -v
```

## Models Evaluated

| Model | Organization | Parameters |
|---|---|---|
| Llama-3.1-8B-Instruct | Meta | 8B |
| Qwen2.5-7B-Instruct | Alibaba | 7B |
| Gemma-2-9B-it | Google | 9B |
| Mistral-7B-Instruct-v0.3 | Mistral AI | 7B |
| Yi-1.5-9B-Chat | 01.AI | 9B |
| GLM-4-9B-Chat | Zhipu AI | 9B |
| MiniCPM4-8B | OpenBMB | 8B |
| InternLM2.5-7B-Chat | Shanghai AI Lab | 7B |

## Prompting Strategies

1. **Zero-shot** — direct question, integer-only output
2. **Few-shot** — 3 in-context examples per task type
3. **Chain-of-thought** — step-by-step reasoning before answer
4. **Character decomposition** — pre-decomposed character input

## Dataset Task Types

| Task | Samples | Description |
|---|---|---|
| Simple Repeated | 1,500 | Count a single character in a word |
| Complex Multi-Character | 1,500 | Count multiple characters or unique characters |
| Multi-Language | 1,000 | EN (400), ZH (300), ES (150), FR (150) |
| Varying Positions | 500 | Count characters before/after a position |
| Case Sensitivity | 500 | Case-aware counting in mixed-case words |

## Citation

If you use this benchmark, please cite:

```bibtex
@misc{zeng2026counting,
  title={Counting Characters: A Comprehensive Benchmark for Evaluating Character-Level Understanding in Large Language Models},
  author={Zeng, Yuyang and Yi, Yuqi},
  year={2026},
  url={https://github.com/rainsun688/character-counting-benchmark}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
