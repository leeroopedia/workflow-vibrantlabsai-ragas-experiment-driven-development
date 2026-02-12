"""Numeric relevance metric for evaluating response quality.

This module defines a relevance score metric using Ragas' @numeric_metric decorator.
The metric computes a simple word-overlap relevance score between the question and
the generated response, useful as a lightweight proxy for response relevance.
"""

from ragas.metrics.numeric import numeric_metric
from ragas.metrics.result import MetricResult


@numeric_metric(name="relevance_score", allowed_values=(0.0, 1.0))
def relevance_score(question: str, response: str) -> MetricResult:
    """Compute a word-overlap relevance score between question and response.

    Calculates the fraction of unique question words (lowercased) that also
    appear in the response. This is a simple heuristic; for production use,
    consider LLM-based or embedding-based relevance metrics.

    Args:
        question: The original user question.
        response: The model-generated response.

    Returns:
        MetricResult with a float value between 0.0 and 1.0.
    """
    question_words = set(question.lower().split())
    response_words = set(response.lower().split())

    if not question_words:
        return MetricResult(value=0.0, reason="Empty question")

    overlap = len(question_words & response_words)
    score = overlap / len(question_words)

    return MetricResult(
        value=round(score, 4),
        reason=f"Word overlap: {overlap}/{len(question_words)} question words found in response",
    )
