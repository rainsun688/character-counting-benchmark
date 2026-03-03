#!/usr/bin/env python3
"""
Check consistency between paper_latex/main.tex and summary JSON.

Default summary source:
  code_run/experimental_results_8models.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path


MODELS = [
    "Llama-3.1-8B",
    "Qwen2.5-7B",
    "Gemma-2-9B",
    "Mistral-7B",
    "Yi-1.5-9B",
    "GLM-4-9B",
    "MiniCPM4-8B",
    "InternLM2.5-7B",
]
STRATEGIES = ["zero-shot", "few-shot", "chain-of-thought", "character-decomposition"]
TASKS = ["simple_repeated", "complex", "multi_language", "varying_positions", "case_sensitivity"]

TASK_NAME_MAP = {
    "Simple Repeated": "simple_repeated",
    "Complex Multi": "complex",
    "Multi-Language": "multi_language",
    "Varying Position": "varying_positions",
    "Case Sensitivity": "case_sensitivity",
}

TABLE1_ROW_RE = re.compile(
    r"^(Llama-3\.1-8B|Qwen2\.5-7B|Gemma-2-9B|Mistral-7B|Yi-1\.5-9B|GLM-4-9B|MiniCPM4-8B|InternLM2\.5-7B)\s*&\s*"
    r"([0-9.]+)\\%\s*&\s*([0-9.]+)\\%\s*&\s*([0-9.]+)\\%\s*&\s*([0-9.]+)\\%",
    re.MULTILINE,
)
TABLE2_ROW_RE = re.compile(
    r"^(Simple Repeated|Complex Multi|Multi-Language|Varying Position|Case Sensitivity)\s*&\s*"
    r"([0-9.]+)\\%\s*&\s*([0-9.]+)\\%\s*&\s*([0-9.]+)\\%\s*&\s*([0-9.]+)\\%\s*\\\\",
    re.MULTILINE,
)


def round_half_up(value: float, digits: int) -> float:
    if digits < 0:
        raise ValueError("digits must be >= 0")
    q = Decimal("1") if digits == 0 else Decimal("0." + ("0" * (digits - 1)) + "1")
    return float(Decimal(str(value)).quantize(q, rounding=ROUND_HALF_UP))


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def expected_from_summary(summary: dict) -> dict:
    exp: dict = {}

    # Table 1 expected (displayed as percentages with 1 decimal).
    t1 = {(r["model"], r["strategy"]): float(r["accuracy"]) for r in summary["tables"]["table1_overall_performance"]}
    exp["table1"] = {k: round_half_up(v * 100.0, 1) for k, v in t1.items()}

    # Table 2 expected (displayed as percentages with 1 decimal).
    t2_rows = summary["tables"]["table2_task_breakdown"]
    t2: dict[tuple[str, str], float] = {}
    for row in t2_rows:
        task = row["task_type"]
        for m in MODELS:
            t2[(task, m)] = round_half_up(float(row[m]) * 100.0, 1)
    exp["table2"] = t2

    # Correlation table expected (2 decimals).
    corr = {r["variable_pair"]: float(r["pearson_r"]) for r in summary["tables"]["table3_correlations"]}
    exp["corr_word"] = round_half_up(corr["Word Length vs Accuracy"], 2)
    exp["corr_token"] = round_half_up(corr["Token Count vs Accuracy"], 2)

    # Figure3 regression claim expected.
    reg = summary["figures"]["figure3_tokenization_impact"]["regression"]
    exp["fig3_r2"] = round_half_up(float(reg["r2"]), 3)
    exp["fig3_slope_pct"] = round_half_up(float(reg["slope"]) * 100.0, 1)

    # Parse-fail claim expected (InternLM first, MiniCPM4 second, in percent with 2 decimals).
    fig4 = summary["figures"]["figure4_error_distribution"]
    x_labels = fig4["x_labels"]
    y_labels = fig4["y_labels"]
    data = fig4["data"]
    pf_idx = x_labels.index("parse_fail")
    intern = float(data[y_labels.index("InternLM2.5-7B")][pf_idx]) * 100.0
    mini = float(data[y_labels.index("MiniCPM4-8B")][pf_idx]) * 100.0
    exp["parse_fail_intern"] = round_half_up(intern, 2)
    exp["parse_fail_mini"] = round_half_up(mini, 2)

    return exp


def actual_from_tex(tex: str) -> dict:
    act: dict = {}

    # Table 1
    rows = TABLE1_ROW_RE.findall(tex)
    t1: dict[tuple[str, str], float] = {}
    for model, zs, fs, cot, cd in rows:
        vals = [float(zs), float(fs), float(cot), float(cd)]
        for strategy, value in zip(STRATEGIES, vals):
            t1[(model, strategy)] = value
    act["table1"] = t1

    # Table 2 (zero-shot task breakdown).
    # Only use the first 10 matches (5 left + 5 right) to skip CoT table rows.
    t2_rows = TABLE2_ROW_RE.findall(tex)[:10]
    t2: dict[tuple[str, str], float] = {}
    left_models = MODELS[:4]
    right_models = MODELS[4:]
    for i, row in enumerate(t2_rows):
        task_name, v1, v2, v3, v4 = row
        task = TASK_NAME_MAP[task_name]
        models = left_models if i < 5 else right_models
        for m, v in zip(models, [v1, v2, v3, v4]):
            t2[(task, m)] = float(v)
    act["table2"] = t2

    # Parse-fail sentence claim
    pf_m = re.search(
        r"parse failure rates of\s*([0-9]+(?:\.[0-9]+)?)\\%\s*and\s*([0-9]+(?:\.[0-9]+)?)\\%\s*respectively",
        tex,
    )
    if pf_m is None:
        act["parse_fail_intern"] = None
        act["parse_fail_mini"] = None
    else:
        act["parse_fail_intern"] = float(pf_m.group(1))
        act["parse_fail_mini"] = float(pf_m.group(2))

    # Correlation table claims
    w_m = re.search(r"Word Length vs Acc\.\s*&\s*([-0-9.]+)\s*&", tex)
    t_m = re.search(r"Token Count vs Acc\.\s*&\s*([-0-9.]+)\s*&", tex)
    act["corr_word"] = float(w_m.group(1)) if w_m else None
    act["corr_token"] = float(t_m.group(1)) if t_m else None

    # Figure3 claim in prose.
    fig3_m = re.search(
        r"regression analysis reveals \$r\^2=([0-9]+(?:\.[0-9]+)?)\$ with slope \$-([0-9]+(?:\.[0-9]+)?)\\%\$",
        tex,
    )
    if fig3_m is None:
        act["fig3_r2"] = None
        act["fig3_slope_pct"] = None
    else:
        act["fig3_r2"] = float(fig3_m.group(1))
        act["fig3_slope_pct"] = -float(fig3_m.group(2))

    return act


def compare_maps(name: str, expected: dict, actual: dict) -> list[str]:
    mismatches: list[str] = []
    if set(expected.keys()) != set(actual.keys()):
        missing = sorted(set(expected.keys()) - set(actual.keys()))
        extra = sorted(set(actual.keys()) - set(expected.keys()))
        if missing:
            mismatches.append(f"{name}: missing keys -> {missing}")
        if extra:
            mismatches.append(f"{name}: unexpected keys -> {extra}")
        return mismatches
    for k in sorted(expected.keys()):
        if expected[k] != actual[k]:
            mismatches.append(f"{name}: {k} expected {expected[k]} got {actual[k]}")
    return mismatches


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Check consistency between paper LaTeX and summary JSON.")
    ap.add_argument("--summary", default=str(here / "experimental_results_8models.json"))
    ap.add_argument("--tex", default=str(here.parent / "paper_latex" / "main.tex"))
    args = ap.parse_args()

    summary_path = Path(args.summary).resolve()
    tex_path = Path(args.tex).resolve()
    summary = load_json(summary_path)
    tex = load_text(tex_path)

    expected = expected_from_summary(summary)
    actual = actual_from_tex(tex)

    failures: list[str] = []

    # Structural quick checks.
    if len(actual["table1"]) != len(MODELS) * len(STRATEGIES):
        failures.append(
            f"table1 row count mismatch in tex: got {len(actual['table1'])}, expected {len(MODELS) * len(STRATEGIES)}"
        )
    if len(actual["table2"]) != len(MODELS) * len(TASKS):
        failures.append(
            f"table2 cell count mismatch in tex: got {len(actual['table2'])}, expected {len(MODELS) * len(TASKS)}"
        )

    # Numeric checks.
    failures.extend(compare_maps("table1", expected["table1"], actual["table1"]))
    failures.extend(compare_maps("table2", expected["table2"], actual["table2"]))

    scalar_keys = [
        "parse_fail_intern",
        "parse_fail_mini",
        "corr_word",
        "corr_token",
        "fig3_r2",
        "fig3_slope_pct",
    ]
    for k in scalar_keys:
        if expected[k] != actual[k]:
            failures.append(f"{k}: expected {expected[k]} got {actual[k]}")

    print(f"[INFO] summary = {summary_path}")
    print(f"[INFO] tex     = {tex_path}")
    if failures:
        print(f"[FAIL] {len(failures)} mismatch(es) found:")
        for item in failures:
            print(f"  - {item}")
        return 1

    print("[PASS] Paper and summary are consistent for checked claims/tables.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
