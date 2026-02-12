#!/usr/bin/env python3
"""Quickstart: Run an experiment in under 20 lines.

This example demonstrates the minimal code needed to run a Ragas
experiment-driven development workflow from scratch.

Usage:
    python examples/quickstart.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragas import Dataset, experiment
from ragas.metrics.discrete import discrete_metric
from ragas.metrics.result import MetricResult


# 1. Define a metric
@discrete_metric(name="contains_answer", allowed_values=["pass", "fail"])
def contains_answer(response: str, expected: str) -> MetricResult:
    if expected.lower() in response.lower():
        return MetricResult(value="pass", reason="Answer found in response")
    return MetricResult(value="fail", reason="Answer not found in response")


# 2. Define an experiment
@experiment(backend="local/csv")
async def my_experiment(row):
    # Simulate an LLM call (replace with your actual LLM)
    response = f"The answer is {row['expected_answer']}."
    score = contains_answer.score(response=response, expected=row["expected_answer"])
    return {**row, "response": response, "score": score.value}


# 3. Create a dataset and run
async def main():
    dataset = Dataset(name="quickstart_data", backend="local/csv", root_dir=".")
    for sample in [
        {"question": "Capital of France?", "expected_answer": "Paris"},
        {"question": "2+2?", "expected_answer": "4"},
        {"question": "Largest ocean?", "expected_answer": "Pacific"},
    ]:
        dataset.append(sample)
    dataset.save()

    results = await my_experiment.arun(dataset)
    print(f"Experiment: {results.name}")
    print(f"Results: {len(results)} rows")
    print(results.to_pandas().to_string(index=False))


if __name__ == "__main__":
    asyncio.run(main())
