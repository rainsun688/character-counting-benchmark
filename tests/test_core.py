#!/usr/bin/env python3
"""
Unit tests for core logic in the Character Counting Benchmark.

Run:
    python -m pytest tests/test_core.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure project modules are importable
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "code_run"))
sys.path.insert(0, str(_ROOT / "benchmark_data"))

from run_evaluation import parse_int, _task_group, build_messages, STRATEGIES
from check_paper_consistency import round_half_up


# ── parse_int ─────────────────────────────────────────────────────────────

class TestParseInt:

    # Basic integers
    def test_plain_digit(self):
        assert parse_int("3") == 3

    def test_digit_with_whitespace(self):
        assert parse_int("  5  ") == 5

    def test_negative(self):
        assert parse_int("-2") == -2

    def test_zero(self):
        assert parse_int("0") == 0

    def test_multi_digit(self):
        assert parse_int("42") == 42

    # Last integer wins (CoT traces)
    def test_last_int_in_trace(self):
        assert parse_int("found 2 occurrences. total is 3") == 3

    # English number words
    def test_word_three(self):
        assert parse_int("three") == 3

    def test_word_twenty(self):
        assert parse_int("twenty") == 20

    def test_word_in_sentence(self):
        assert parse_int("The answer is three.") == 3

    def test_once(self):
        assert parse_int("appears once.") == 1

    def test_twice(self):
        assert parse_int("appears twice") == 2

    # "does not appear" patterns
    def test_does_not_appear(self):
        assert parse_int("does not appear in the word.") == 0

    def test_not_found(self):
        assert parse_int("not found") == 0

    # Chinese numerals
    def test_chinese_single(self):
        assert parse_int("三") == 3

    def test_chinese_zero(self):
        assert parse_int("零") == 0

    def test_chinese_liang(self):
        assert parse_int("两") == 2

    def test_chinese_ten(self):
        assert parse_int("十") == 10

    def test_chinese_15(self):
        assert parse_int("十五") == 15

    def test_chinese_30(self):
        assert parse_int("三十") == 30

    # <think> block stripping
    def test_think_block(self):
        assert parse_int("<think>reasoning here</think>5") == 5

    def test_think_multiline(self):
        assert parse_int("<think>\nstep 1\nstep 2\n</think>\n3") == 3

    # None / unparseable
    def test_none_input(self):
        assert parse_int(None) is None

    def test_empty_string(self):
        assert parse_int("") is None

    def test_unparseable(self):
        assert parse_int("I cannot determine") is None


# ── _task_group ───────────────────────────────────────────────────────────

class TestTaskGroup:

    def test_simple_repeated(self):
        assert _task_group("simple_repeated") == "simple_repeated"

    def test_complex_multi_char(self):
        assert _task_group("complex_multi_char") == "complex"

    def test_complex_unique_count(self):
        assert _task_group("complex_unique_count") == "complex"

    def test_multi_language_variants(self):
        for lang in ("english", "chinese", "spanish", "french"):
            assert _task_group(f"multi_language_{lang}") == "multi_language"

    def test_varying_positions(self):
        assert _task_group("varying_positions_positional") == "varying_positions"
        assert _task_group("varying_positions_relative") == "varying_positions"

    def test_case_sensitivity(self):
        assert _task_group("case_sensitivity") == "case_sensitivity"

    def test_unknown(self):
        assert _task_group("unknown") == "other"


# ── build_messages ────────────────────────────────────────────────────────

class TestBuildMessages:

    SAMPLE = {
        "id": 1,
        "task_type": "simple_repeated",
        "word": "strawberry",
        "target_char": "r",
        "question": "How many times does the character 'r' appear in the word 'strawberry'?",
        "answer": 3,
    }

    def test_zero_shot(self):
        msgs = build_messages(self.SAMPLE, "zero-shot")
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"

    def test_few_shot_has_examples(self):
        msgs = build_messages(self.SAMPLE, "few-shot")
        assert len(msgs) == 8  # system + 3*(user+assistant) + user
        assert msgs[-1]["role"] == "user"

    def test_cot_allows_reasoning(self):
        msgs = build_messages(self.SAMPLE, "chain-of-thought")
        assert "step by step" in msgs[0]["content"].lower()

    def test_char_decomposition(self):
        msgs = build_messages(self.SAMPLE, "character-decomposition")
        assert "s t r a w b e r r y" in msgs[-1]["content"]

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            build_messages(self.SAMPLE, "nonexistent")

    def test_all_strategies(self):
        for s in STRATEGIES:
            msgs = build_messages(self.SAMPLE, s)
            assert len(msgs) >= 2


# ── Ground truth logic ────────────────────────────────────────────────────

class TestGroundTruth:
    """Character counting and difficulty classification (standalone replicas)."""

    @staticmethod
    def _count(word, char, case_sensitive=True):
        if not case_sensitive:
            word, char = word.lower(), char.lower()
        return word.count(char)

    @staticmethod
    def _difficulty(wl, cc, tt):
        if tt == "simple_repeated":
            if wl <= 8 and cc <= 2: return "easy"
            elif wl <= 14 and cc <= 4: return "medium"
            else: return "hard"
        elif tt in ("complex_multi_char", "complex_unique_count"):
            if wl <= 8: return "easy"
            elif wl <= 14: return "medium"
            else: return "hard"
        elif tt.startswith("multi_language"):
            if wl <= 6: return "easy"
            elif wl <= 10: return "medium"
            else: return "hard"
        else:
            if wl <= 8: return "easy"
            elif wl <= 14: return "medium"
            else: return "hard"

    def test_strawberry_r(self):
        assert self._count("strawberry", "r") == 3

    def test_mississippi_s(self):
        assert self._count("mississippi", "s") == 4

    def test_banana_a(self):
        assert self._count("banana", "a") == 3

    def test_case_sensitive(self):
        assert self._count("AaAa", "A") == 2

    def test_case_insensitive(self):
        assert self._count("AaAa", "A", False) == 4

    def test_char_not_present(self):
        assert self._count("hello", "z") == 0

    def test_chinese(self):
        assert self._count("你好你好", "你") == 2

    def test_difficulty_simple(self):
        assert self._difficulty(6, 1, "simple_repeated") == "easy"
        assert self._difficulty(10, 3, "simple_repeated") == "medium"
        assert self._difficulty(18, 5, "simple_repeated") == "hard"

    def test_difficulty_complex(self):
        assert self._difficulty(8, 5, "complex_multi_char") == "easy"
        assert self._difficulty(9, 5, "complex_multi_char") == "medium"
        assert self._difficulty(15, 5, "complex_multi_char") == "hard"

    def test_difficulty_multi_language(self):
        assert self._difficulty(4, 1, "multi_language_zh") == "easy"
        assert self._difficulty(8, 1, "multi_language_en") == "medium"
        assert self._difficulty(12, 1, "multi_language_es") == "hard"


# ── round_half_up ─────────────────────────────────────────────────────────

class TestRoundHalfUp:

    def test_half_up(self):
        assert round_half_up(2.5, 0) == 3.0
        assert round_half_up(3.5, 0) == 4.0

    def test_two_decimals(self):
        assert round_half_up(0.5211, 2) == 0.52
        assert round_half_up(-0.2852, 2) == -0.29

    def test_percentage(self):
        assert round_half_up(0.3832 * 100.0, 1) == 38.3
        assert round_half_up(0.2294 * 100.0, 1) == 22.9

    def test_negative_digits_raises(self):
        with pytest.raises(ValueError):
            round_half_up(1.0, -1)
