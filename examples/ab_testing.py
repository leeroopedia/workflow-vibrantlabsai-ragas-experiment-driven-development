#!/usr/bin/env python3
"""A/B Testing: Compare two LLM configurations on the same dataset.

This example demonstrates how to use parameterized experiments for
A/B testing different prompt strategies or model configurations.

Usage:
    python examples/ab_testing.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragas import Dataset, experiment
from ragas.metrics.discrete import discrete_metric
from ragas.metrics.result import MetricResult


@discrete_metric(name="correctness", allowed_values=["pass", "fail"])
def correctness(response: str, expected: str) -> MetricResult:
    if expected.lower() in response.lower():
        return MetricResult(value="pass", reason="Correct")
    return MetricResult(value="fail", reason="Incorrect")


# Two different "prompt strategies" (simulated)
def strategy_concise(question: str) -> str:
    """Simulate a concise answering strategy."""
    answers = {
        "capital of france?": "Paris",
        "2+2?": "4",
        "largest ocean?": "Pacific Ocean",
    }
    return answers.get(question.lower(), "Unknown")


def strategy_verbose(question: str) -> str:
    """Simulate a verbose answering strategy."""
    answers = {
        "capital of france?": "The capital of France is Paris, a city known for the Eiffel Tower.",
        "2+2?": "The sum of 2 and 2 equals 4, which is a basic arithmetic operation.",
        "largest ocean?": "The Pacific Ocean is the largest ocean on Earth.",
    }
    return answers.get(question.lower(), "I'm not sure about that question.")


@experiment(backend="local/csv", name_prefix="ab_test")
async def ab_experiment(row, llm_fn=None):
    question = row["question"]
    expected = row["expected_answer"]
    response = llm_fn(question) if llm_fn else "No LLM configured"
    score = correctness.score(response=response, expected=expected)
    return {**row, "response": response, "correctness": score.value}


async def main():
    # Create shared dataset
    dataset = Dataset(name="ab_test_data", backend="local/csv", root_dir=".")
    for sample in [
        {"question": "Capital of France?", "expected_answer": "Paris"},
        {"question": "2+2?", "expected_answer": "4"},
        {"question": "Largest ocean?", "expected_answer": "Pacific"},
    ]:
        dataset.append(sample)
    dataset.save()

    # Run experiment A: concise strategy
    print("--- Running Strategy A (Concise) ---")
    results_a = await ab_experiment.arun(dataset, name="strategy_concise", llm_fn=strategy_concise)
    df_a = results_a.to_pandas()
    print(df_a[["question", "response", "correctness"]].to_string(index=False))

    # Run experiment B: verbose strategy
    print("\n--- Running Strategy B (Verbose) ---")
    results_b = await ab_experiment.arun(dataset, name="strategy_verbose", llm_fn=strategy_verbose)
    df_b = results_b.to_pandas()
    print(df_b[["question", "response", "correctness"]].to_string(index=False))

    # Compare
    pass_a = (df_a["correctness"] == "pass").sum()
    pass_b = (df_b["correctness"] == "pass").sum()
    print(f"\nStrategy A (Concise): {pass_a}/{len(df_a)} pass")
    print(f"Strategy B (Verbose): {pass_b}/{len(df_b)} pass")


if __name__ == "__main__":
    asyncio.run(main())
