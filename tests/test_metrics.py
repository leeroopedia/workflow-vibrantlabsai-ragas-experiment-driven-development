"""Tests for custom evaluation metrics."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics.accuracy import accuracy_metric
from src.metrics.relevance import relevance_score


def test_accuracy_pass():
    result = accuracy_metric.score(
        response="The capital of France is Paris.",
        expected_answer="Paris",
    )
    assert result.value == "pass"


def test_accuracy_fail():
    result = accuracy_metric.score(
        response="I don't know the answer.",
        expected_answer="Paris",
    )
    assert result.value == "fail"


def test_accuracy_case_insensitive():
    result = accuracy_metric.score(
        response="the answer is PARIS",
        expected_answer="Paris",
    )
    assert result.value == "pass"


def test_relevance_full_overlap():
    result = relevance_score.score(
        question="What is Python?",
        response="Python is a programming language. What is Python used for?",
    )
    assert result.value > 0.5


def test_relevance_no_overlap():
    result = relevance_score.score(
        question="What is Python?",
        response="The sky is blue today.",
    )
    assert result.value < 0.5


def test_relevance_empty_question():
    result = relevance_score.score(
        question="",
        response="Some response",
    )
    assert result.value == 0.0
