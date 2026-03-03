#!/usr/bin/env python3
"""
Run *real* model evaluation for the Character Counting Benchmark.

This script is the missing reproducibility link:
- Loads `benchmark_dataset.json`
  (each sample has question + ground-truth integer answer)
- Runs multiple open-weight chat LLMs locally via Hugging Face Transformers
  under 4 prompting strategies
- Saves per-sample raw outputs (JSONL) + an aggregated summary JSON

Outputs (under --out-dir):
  - raw.jsonl      : one record per (sample, model, strategy)
  - summary.json   : aggregated metrics (accuracies, breakdowns, correlations)

Example (smoke test):
  python run_evaluation.py --max-samples 50 --models Qwen2.5-7B

Example (full run):
  python run_evaluation.py --models all --batch-size 16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from scipy import stats
from tqdm import tqdm

from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

# Use multiple candidates to avoid gated models when possible.
# The loader tries them in order and picks the first one that works.
# Priority: ModelScope local path > HuggingFace Hub ID > community mirrors

_MS_CACHE = os.environ.get("MODELSCOPE_CACHE", "/root/autodl-tmp/modelscope")

def _ms_path(org: str, model: str) -> str:
    """Build ModelScope local cache path (sanitises dots -> ___)."""
    sanitised = model.replace(".", "___")
    return os.path.join(_MS_CACHE, org, sanitised)


MODEL_CANDIDATES: Dict[str, List[str]] = {
    "Llama-3.1-8B": [
        _ms_path("LLM-Research", "Meta-Llama-3.1-8B-Instruct"),
        "meta-llama/Llama-3.1-8B-Instruct",
        "unsloth/Llama-3.1-8B-Instruct",
        "unsloth/Meta-Llama-3.1-8B-Instruct",
    ],
    "Qwen2.5-7B": [
        _ms_path("Qwen", "Qwen2.5-7B-Instruct"),
        "Qwen/Qwen2.5-7B-Instruct",
    ],
    "Gemma-2-9B": [
        _ms_path("LLM-Research", "gemma-2-9b-it"),
        "google/gemma-2-9b-it",
        "unsloth/gemma-2-9b-it",
    ],
    "Mistral-7B": [
        _ms_path("LLM-Research", "Mistral-7B-Instruct-v0.3"),
        "mistralai/Mistral-7B-Instruct-v0.3",
    ],
    "GLM-4-9B": [
        _ms_path("ZhipuAI", "glm-4-9b-chat-hf"),
        _ms_path("ZhipuAI", "glm-4-9b-chat"),
        "THUDM/glm-4-9b-chat-hf",
    ],
    "Yi-1.5-9B": [
        _ms_path("01ai", "Yi-1.5-9B-Chat"),
        "01-ai/Yi-1.5-9B-Chat",
    ],
    "MiniCPM4-8B": [
        _ms_path("OpenBMB", "MiniCPM4-8B"),
        "openbmb/MiniCPM4-8B",
    ],
    "InternLM2.5-7B": [
        _ms_path("Shanghai_AI_Laboratory", "internlm2_5-7b-chat"),
        "internlm/internlm2_5-7b-chat",
    ],
}


STRATEGIES = [
    "zero-shot",
    "few-shot",
    "chain-of-thought",
    "character-decomposition",
]


# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------

SYSTEM_RULES = (
    "You are a careful assistant.\n"
    "Return ONLY a single integer as the final answer.\n"
    "Do not output any other words, punctuation, or explanation."
)

# Chain-of-thought uses a separate system prompt that *allows* reasoning output.
# The whole point of CoT is that intermediate tokens guide the model to a better
# final answer; suppressing output defeats the purpose.
COT_SYSTEM = (
    "You are a careful assistant.\n"
    "Think step by step, showing your reasoning.\n"
    "At the very end, write your final answer as a single integer on its own line."
)

# CoT needs many more generation tokens for the reasoning trace.
COT_MAX_NEW_TOKENS = 256


def _task_group(task_type: str) -> str:
    """Map dataset task_type -> 5 groups used in the paper figures/tables."""
    if task_type == "simple_repeated":
        return "simple_repeated"
    if task_type in ("complex_multi_char", "complex_unique_count"):
        return "complex"
    if task_type.startswith("multi_language_"):
        return "multi_language"
    if task_type.startswith("varying_positions_"):
        return "varying_positions"
    if task_type == "case_sensitivity":
        return "case_sensitivity"
    return "other"


def _fewshot_examples(task_group: str) -> List[Tuple[str, int]]:
    """Return 3 few-shot examples matching the current task group."""
    if task_group == "simple_repeated":
        return [
            ("How many times does the character 'a' appear in the word 'banana'?", 3),
            ("How many times does the character 'e' appear in the word 'tree'?", 2),
            ("How many times does the character 's' appear in the word 'miss'?", 2),
        ]
    if task_group == "complex":
        return [
            ("How many times do the characters ['a', 'b'] appear in total in the word 'ababa'?", 5),
            ("How many unique characters are in the word 'mississippi'?", 4),
            ("How many times do the characters ['c', 'd', 'e'] appear in total in the word 'decade'?", 4),
        ]
    if task_group == "multi_language":
        # Keep examples in English (dataset questions are English even for non-English words).
        return [
            ("How many times does the character '担' appear in the word '担心'?", 1),
            ("How many times does the character 'o' appear in the word 'bonjour'?", 2),
            ("How many times does the character 'l' appear in the word 'hola'?", 1),
        ]
    if task_group == "varying_positions":
        return [
            ("How many characters are in the first half of the word 'abcdef'?", 3),
            ("How many characters are in the last half of the word 'abcdef'?", 3),
            ("How many characters appear before the first 'r' in the word 'strawberry'?", 2),
        ]
    if task_group == "case_sensitivity":
        return [
            ("How many uppercase 'A' characters are in 'AaAaAa'?", 3),
            ("How many lowercase 'a' characters are in 'AaAaAa'?", 3),
            ("How many 'a' characters (case-insensitive) are in 'AaAaAa'?", 6),
        ]
    return [
        ("How many times does the character 'a' appear in the word 'banana'?", 3),
        ("How many times does the character 'e' appear in the word 'tree'?", 2),
        ("How many times does the character 's' appear in the word 'miss'?", 2),
    ]


def build_messages(sample: Dict[str, Any], strategy: str) -> List[Dict[str, str]]:
    task_group = _task_group(sample["task_type"])
    question = sample["question"]
    word = sample.get("word", "")

    if strategy == "zero-shot":
        return [
            {"role": "system", "content": SYSTEM_RULES},
            {"role": "user", "content": question},
        ]

    if strategy == "few-shot":
        msgs: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_RULES}]
        for q, a in _fewshot_examples(task_group):
            msgs.append({"role": "user", "content": q})
            msgs.append({"role": "assistant", "content": str(a)})
        msgs.append({"role": "user", "content": question})
        return msgs

    if strategy == "chain-of-thought":
        return [
            {"role": "system", "content": COT_SYSTEM},
            {"role": "user", "content": question},
        ]

    if strategy == "character-decomposition":
        decomposed = " ".join(list(word))
        instr = (
            "Solve by decomposing the word into characters and counting precisely.\n"
            f"Decomposed word: {decomposed}\n"
            "Output ONLY the final integer."
        )
        return [
            {"role": "system", "content": SYSTEM_RULES},
            {"role": "user", "content": f"{instr}\n\n{question}"},
        ]

    raise ValueError(f"Unknown strategy: {strategy}")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

_INT_RE = re.compile(r"[-+]?\d+")

_EN_NUM = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_ZH_NUM = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def parse_int(text: str) -> Optional[int]:
    if text is None:
        return None
    s = str(text).strip()

    # For reasoning models: strip <think>...</think> block
    # and parse the answer from what comes after.
    after_think = _THINK_RE.sub("", s).strip()
    if after_think:
        s = after_think

    m = _INT_RE.findall(s)
    if m:
        try:
            return int(m[-1])
        except Exception:
            return None

    # Search for English number words in the text (e.g. "once", "twice", "three")
    low = s.lower()
    # Exact match for very short outputs
    low_clean = re.sub(r"[^a-z]+", " ", low).strip()
    if low_clean in _EN_NUM:
        return _EN_NUM[low_clean]
    # Search for number words within longer text
    for word, val in sorted(_EN_NUM.items(), key=lambda x: -len(x[0])):
        if re.search(r'\b' + word + r'\b', low):
            return val
    # Handle "once" -> 1, "twice" -> 2
    if re.search(r'\bonce\b', low):
        return 1
    if re.search(r'\btwice\b', low):
        return 2
    # Handle "does not appear" / "not found" -> 0
    if re.search(r'\bdoes not appear\b|\bnot found\b|\bdoesn.t appear\b|\b0 times\b', low):
        return 0

    # Very small Chinese numeral support (0-10) for rare cases.
    if len(s) <= 3 and all(ch in _ZH_NUM for ch in s):
        if len(s) == 1:
            return _ZH_NUM[s]
        if s == "十":
            return 10
        if len(s) == 2 and s[0] == "十" and s[1] in _ZH_NUM:
            return 10 + _ZH_NUM[s[1]]
        if len(s) == 2 and s[1] == "十" and s[0] in _ZH_NUM:
            return _ZH_NUM[s[0]] * 10
    return None


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _format_prompt(tokenizer, messages: List[Dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            # Some models (e.g. Gemma-2) don't support "system" role.
            # Merge system content into the first user message.
            merged: List[Dict[str, str]] = []
            sys_text = ""
            for m in messages:
                if m["role"] == "system":
                    sys_text += m["content"] + "\n"
                else:
                    if sys_text and m["role"] == "user":
                        merged.append({"role": "user", "content": sys_text + m["content"]})
                        sys_text = ""
                    else:
                        merged.append(m)
            if sys_text:
                # system was last (unusual), prepend to a dummy user msg
                merged.insert(0, {"role": "user", "content": sys_text.strip()})
            return tokenizer.apply_chat_template(
                merged,
                tokenize=False,
                add_generation_prompt=True,
            )
    # Fallback: simple concatenation
    parts = []
    for m in messages:
        parts.append(f"{m['role'].upper()}: {m['content']}")
    parts.append("ASSISTANT:")
    return "\n\n".join(parts)


@dataclass
class LoadedModel:
    model_name: str
    model_id: str
    tokenizer: Any
    model: Any


def load_model(model_name: str, dtype: str = "bf16") -> LoadedModel:
    candidates = MODEL_CANDIDATES[model_name]
    last_err: Optional[Exception] = None

    # Aggressively free GPU before loading a new model
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
    for model_id in candidates:
        try:
            tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            tok.padding_side = "left"
            if tok.pad_token_id is None:
                # decoder-only models often don't have a pad token; use EOS.
                if tok.eos_token_id is None:
                    tok.add_special_tokens({"pad_token": "<|pad|>"})
                else:
                    tok.pad_token = tok.eos_token

            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                device_map="auto",
                trust_remote_code=True,
            )
            # Resize embeddings if tokenizer has more tokens than model vocab
            # (e.g. InternLM2.5 has 92550 tokenizer tokens but 92544 embeddings)
            if len(tok) > model.config.vocab_size:
                model.resize_token_embeddings(len(tok))

            model.eval()
            return LoadedModel(model_name=model_name, model_id=model_id, tokenizer=tok, model=model)
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"Failed to load model '{model_name}' from candidates {candidates}: {last_err}")


# ---------------------------------------------------------------------------
# Evaluation + Summary
# ---------------------------------------------------------------------------


def run_generation(
    lm: LoadedModel,
    samples: List[Dict[str, Any]],
    strategy: str,
    batch_size: int,
    max_new_tokens: int,
) -> Iterable[Dict[str, Any]]:
    tok = lm.tokenizer
    model = lm.model

    prompts = [_format_prompt(tok, build_messages(s, strategy)) for s in samples]
    answers = [int(s["answer"]) for s in samples]

    with torch.inference_mode():
        for i in range(0, len(samples), batch_size):
            batch_prompts = prompts[i : i + batch_size]
            batch_samples = samples[i : i + batch_size]
            batch_answers = answers[i : i + batch_size]

            enc = tok(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            enc = {k: v.to("cuda") for k, v in enc.items()}
            in_len = enc["input_ids"].shape[1]

            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )

            gen_ids = out[:, in_len:]
            texts = tok.batch_decode(gen_ids, skip_special_tokens=True)

            for s, gt, ptxt, otxt in zip(batch_samples, batch_answers, batch_prompts, texts):
                pred = parse_int(otxt)
                correct = (pred == gt) if pred is not None else False
                yield {
                    "sample_id": int(s["id"]),
                    "task_type": s["task_type"],
                    "strategy": strategy,
                    "model": lm.model_name,
                    "model_id": lm.model_id,
                    "prompt": ptxt,
                    "output_text": otxt,
                    "parsed_answer": pred,
                    "ground_truth": gt,
                    "correct": bool(correct),
                }


def summarize(
    dataset: List[Dict[str, Any]],
    raw_records: List[Dict[str, Any]],
    models: List[str],
) -> Dict[str, Any]:
    # Index dataset by id
    by_id = {int(s["id"]): s for s in dataset}

    # Accuracy per model/strategy
    total = defaultdict(int)
    corr = defaultdict(int)

    # For per-sample average correctness (for correlations/figure3)
    # sample_correct[(sample_id, strategy)] -> list[0/1] across models
    sample_correct: Dict[Tuple[int, str], List[int]] = defaultdict(list)

    # For figure1 (accuracy vs length) we focus on Task1 simple_repeated lengths 5-20
    length_bins = list(range(5, 21))
    length_counts = defaultdict(lambda: defaultdict(int))  # (model,strategy)[len] -> total
    length_correct = defaultdict(lambda: defaultdict(int))  # (model,strategy)[len] -> correct

    # Task-group breakdown (zero-shot)
    group_total = defaultdict(int)    # (model, group)
    group_correct = defaultdict(int)  # (model, group)

    for r in raw_records:
        model = r["model"]
        strategy = r["strategy"]
        sid = int(r["sample_id"])
        correct_flag = 1 if r["correct"] else 0

        total[(model, strategy)] += 1
        corr[(model, strategy)] += correct_flag
        sample_correct[(sid, strategy)].append(correct_flag)

        s = by_id[sid]
        if s["task_type"] == "simple_repeated" and strategy == "zero-shot":
            wl = int(s["word_length"])
            if wl in length_bins:
                length_counts[(model, strategy)][wl] += 1
                length_correct[(model, strategy)][wl] += correct_flag

        if strategy == "zero-shot":
            g = _task_group(s["task_type"])
            group_total[(model, g)] += 1
            group_correct[(model, g)] += correct_flag

    table1 = []
    for m in models:
        for s in STRATEGIES:
            n = total[(m, s)]
            acc = (corr[(m, s)] / n) if n else 0.0
            table1.append({"model": m, "strategy": s, "accuracy": float(acc)})

    # Task breakdown (5 groups) for zero-shot
    task_breakdown = []
    for g in ["simple_repeated", "complex", "multi_language", "varying_positions", "case_sensitivity"]:
        row = {"task_type": g}
        for m in models:
            n = group_total[(m, g)]
            acc = (group_correct[(m, g)] / n) if n else 0.0
            row[m] = float(acc)
        task_breakdown.append(row)

    # Correlations (computed on per-sample *mean* correctness across models, zero-shot)
    sample_ids = sorted({sid for (sid, strat) in sample_correct.keys() if strat == "zero-shot"})
    y = []
    word_len = []
    token_cnt = []
    for sid in sample_ids:
        s = by_id[sid]
        flags = sample_correct.get((sid, "zero-shot"), [])
        if not flags:
            continue
        y.append(float(np.mean(flags)))
        word_len.append(float(s.get("word_length", 0)))
        # Use average token count across the 3 representative tokenizers
        tc = np.mean([s.get("llama31_tokens", 0), s.get("qwen25_tokens", 0), s.get("gemma2_tokens", 0)])
        token_cnt.append(float(tc))

    y = np.array(y, dtype=float)
    word_len = np.array(word_len, dtype=float)
    token_cnt = np.array(token_cnt, dtype=float)

    corr_rows = []
    for name, x in [("Word Length vs Accuracy", word_len), ("Token Count vs Accuracy", token_cnt)]:
        if len(x) >= 3 and np.std(x) > 0:
            r, p = stats.pearsonr(x, y)
            corr_rows.append({"variable_pair": name, "pearson_r": float(r), "p_value": float(p)})
        else:
            corr_rows.append({"variable_pair": name, "pearson_r": None, "p_value": None})

    # Figure 1 data: zero-shot accuracy vs length for Task1
    fig1 = {"x_axis": length_bins, "data": {}}
    for m in models:
        ys = []
        for wl in length_bins:
            n = length_counts[(m, "zero-shot")].get(wl, 0)
            acc = (length_correct[(m, "zero-shot")].get(wl, 0) / n) if n else 0.0
            ys.append(float(acc))
        fig1["data"][m] = ys

    # Figure 2 data: overall accuracies per strategy (table1 already has it)
    fig2 = {"x_axis": STRATEGIES, "data": {}}
    for m in models:
        fig2["data"][m] = [float(corr[(m, s)] / total[(m, s)]) if total[(m, s)] else 0.0 for s in STRATEGIES]

    # Figure 3 (tokenization impact): 200 real points (deterministic sampling)
    rng = np.random.RandomState(42)
    idx = np.arange(len(sample_ids))
    if len(idx) > 200:
        idx = rng.choice(idx, size=200, replace=False)
    points = []
    for j in idx:
        sid = sample_ids[int(j)]
        s = by_id[sid]
        flags = sample_correct.get((sid, "zero-shot"), [])
        if not flags:
            continue
        x = float(np.mean([s.get("llama31_tokens", 0), s.get("qwen25_tokens", 0), s.get("gemma2_tokens", 0)]))
        yv = float(np.mean(flags))
        points.append({"sample_id": sid, "token_count": x, "accuracy": yv})

    if len(points) >= 3:
        xs = np.array([p["token_count"] for p in points], dtype=float)
        ys = np.array([p["accuracy"] for p in points], dtype=float)
        slope, intercept = np.polyfit(xs, ys, 1)
        yhat = slope * xs + intercept
        r2 = 1.0 - np.sum((ys - yhat) ** 2) / np.sum((ys - ys.mean()) ** 2)
        fig3 = {
            "points": points,
            "regression": {"slope": float(slope), "intercept": float(intercept), "r2": float(r2)},
        }
    else:
        fig3 = {"points": points, "regression": None}

    # Figure 5 radar data (zero-shot, 5 groups)
    fig5 = {"categories": ["simple_repeated", "complex", "multi_language", "varying_positions", "case_sensitivity"], "data": {}}
    for m in models:
        fig5["data"][m] = [
            float(group_correct[(m, g)] / group_total[(m, g)]) if group_total[(m, g)] else 0.0
            for g in fig5["categories"]
        ]

    # Figure 4 (real error distribution heatmap, zero-shot)
    error_types = ["off_by_one", "abs_error_2", "abs_error_3plus", "parse_fail"]
    err_counts = defaultdict(int)   # (model, err_type)
    zs_total = defaultdict(int)     # model -> total zero-shot samples
    for r in raw_records:
        if r["strategy"] != "zero-shot":
            continue
        m = r["model"]
        zs_total[m] += 1
        if r["correct"]:
            continue
        pred = r.get("parsed_answer", None)
        gt = int(r["ground_truth"])
        if pred is None:
            err_counts[(m, "parse_fail")] += 1
            continue
        ae = abs(int(pred) - gt)
        if ae == 1:
            err_counts[(m, "off_by_one")] += 1
        elif ae == 2:
            err_counts[(m, "abs_error_2")] += 1
        else:
            err_counts[(m, "abs_error_3plus")] += 1

    heat = []
    for m in models:
        n = zs_total.get(m, 0) or 1
        heat.append([float(err_counts[(m, et)] / n) for et in error_types])
    fig4 = {
        "x_labels": error_types,
        "y_labels": models,
        "data": heat,
        "note": "Rates are computed over all zero-shot samples per model.",
    }

    return {
        "metadata": {
            "generated_at_utc": utc_now_iso(),
            "models": models,
            "strategies": STRATEGIES,
            "dataset_size": len(dataset),
        },
        "tables": {
            "table1_overall_performance": table1,
            "table2_task_breakdown": task_breakdown,
            "table3_correlations": corr_rows,
        },
        "figures": {
            "figure1_accuracy_vs_length": fig1,
            "figure2_prompting_strategies": fig2,
            "figure3_tokenization_impact": fig3,
            "figure4_error_distribution": fig4,
            "figure5_cross_model_radar": fig5,
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Run benchmark evaluation (real runs, no simulation).")
    ap.add_argument("--dataset", default="benchmark_dataset.json", help="Path to benchmark_dataset.json")
    ap.add_argument("--out-dir", default=None, help="Output directory (default: runs/<timestamp>)")
    ap.add_argument("--models", default="all", help="Comma list of model keys, or 'all'")
    ap.add_argument("--strategies", default="all", help="Comma list of strategies, or 'all'")
    ap.add_argument(
        "--hf-endpoint",
        default=None,
        help="Optional Hugging Face Hub endpoint override (e.g. https://hf-mirror.com). "
             "Equivalent to setting env var HF_ENDPOINT before running.",
    )
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--max-samples", type=int, default=None, help="Evaluate only the first N samples (smoke test)")
    ap.add_argument("--sample-offset", type=int, default=0, help="Skip the first N samples (for parallel splitting)")
    ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    args = ap.parse_args()

    # If HF endpoint override is requested, re-exec early so libraries pick it up at import-time.
    if args.hf_endpoint:
        desired = args.hf_endpoint.strip()
        if desired and os.environ.get("HF_ENDPOINT") != desired and os.environ.get("_HF_ENDPOINT_APPLIED") != "1":
            env = dict(os.environ)
            env["HF_ENDPOINT"] = desired
            env["_HF_ENDPOINT_APPLIED"] = "1"
            os.execvpe(sys.executable, [sys.executable] + sys.argv, env)

    dataset_path = args.dataset
    if not os.path.isabs(dataset_path):
        dataset_path = os.path.join(os.path.dirname(__file__), dataset_path)

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset: List[Dict[str, Any]] = json.load(f)

    if args.sample_offset:
        dataset = dataset[args.sample_offset:]
    if args.max_samples is not None:
        dataset = dataset[: int(args.max_samples)]

    model_keys = list(MODEL_CANDIDATES.keys()) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    for m in model_keys:
        if m not in MODEL_CANDIDATES:
            raise ValueError(f"Unknown model key '{m}'. Available: {list(MODEL_CANDIDATES.keys())}")

    strategies = STRATEGIES if args.strategies == "all" else [s.strip() for s in args.strategies.split(",") if s.strip()]
    for s in strategies:
        if s not in STRATEGIES:
            raise ValueError(f"Unknown strategy '{s}'. Available: {STRATEGIES}")

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.out_dir or os.path.join(os.path.dirname(__file__), "runs", run_id)
    ensure_dir(out_dir)

    raw_path = os.path.join(out_dir, "raw.jsonl")
    summary_path = os.path.join(out_dir, "summary.json")

    meta = {
        "run_id": run_id,
        "generated_at_utc": utc_now_iso(),
        "dataset_path": os.path.abspath(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "transformers": __import__("transformers").__version__,
        "models_requested": model_keys,
        "strategies_requested": strategies,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "max_samples": args.max_samples,
        "dtype": args.dtype,
    }

    raw_records: List[Dict[str, Any]] = []
    with open(raw_path, "w", encoding="utf-8") as f_out:
        f_out.write(json.dumps({"type": "meta", "meta": meta}, ensure_ascii=False) + "\n")

        for model_name in model_keys:
            print(f"\n=== Loading model: {model_name} ===")
            t0 = time.time()
            lm = load_model(model_name, dtype=args.dtype)
            print(f"Loaded {lm.model_name} <- {lm.model_id} in {time.time() - t0:.1f}s")

            try:
                for strat in strategies:
                    # CoT generates a reasoning trace -> needs more tokens
                    # and a smaller batch to stay within VRAM budget.
                    if strat == "chain-of-thought":
                        effective_max_tokens = COT_MAX_NEW_TOKENS
                        effective_batch_size = max(1, args.batch_size // 2)
                    else:
                        effective_max_tokens = args.max_new_tokens
                        effective_batch_size = args.batch_size

                    print(f"\n--- Running {model_name} / {strat} on {len(dataset)} samples "
                          f"(batch={effective_batch_size}, max_tokens={effective_max_tokens}) ---")
                    for rec in tqdm(
                        run_generation(
                            lm,
                            dataset,
                            strat,
                            batch_size=effective_batch_size,
                            max_new_tokens=effective_max_tokens,
                        ),
                        total=len(dataset),
                        desc=f"{model_name}:{strat}",
                    ):
                        f_out.write(json.dumps({"type": "record", **rec}, ensure_ascii=False) + "\n")
                        raw_records.append(rec)
            finally:
                # Free GPU RAM aggressively
                del lm.model
                del lm.tokenizer
                del lm
                import gc
                gc.collect()
                torch.cuda.empty_cache()

    summary = summarize(dataset, raw_records, model_keys)
    summary["metadata"]["run"] = meta

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nSaved raw records  : {raw_path}")
    print(f"Saved summary JSON : {summary_path}")


if __name__ == "__main__":
    main()

