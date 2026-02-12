"""Discrete accuracy metric for evaluating exact-match correctness.

This module defines an accuracy metric using Ragas' @discrete_metric decorator.
The metric compares a model response against a reference answer and returns
a pass/fail judgment based on normalized string matching.
"""

from ragas.metrics.discrete import discrete_metric
from ragas.metrics.result import MetricResult


@discrete_metric(name="accuracy", allowed_values=["pass", "fail"])
def accuracy_metric(response: str, expected_answer: str) -> MetricResult:
    """Evaluate whether the response matches the expected answer.

    Performs case-insensitive, whitespace-normalized comparison between
    the model's response and the reference answer. Returns "pass" if
    the expected answer appears within the response.

    Args:
        response: The model-generated answer to evaluate.
        expected_answer: The reference answer to compare against.

    Returns:
        MetricResult with value "pass" or "fail" and a reason string.
    """
    response_normalized = response.lower().strip()
    expected_normalized = expected_answer.lower().strip()

    if expected_normalized in response_normalized:
        return MetricResult(
            value="pass",
            reason=f"Response contains the expected answer '{expected_answer}'",
        )
    else:
        return MetricResult(
            value="fail",
            reason=f"Response does not contain '{expected_answer}'. Got: '{response[:100]}'",
        )
