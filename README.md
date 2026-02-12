# Experiment-Driven Development with Ragas

> Structured, reproducible evaluation experiments for LLM applications using the Ragas `@experiment()` decorator with persistent storage and cross-run comparison.

## Overview

### What is this?

This workflow provides a complete framework for running structured evaluation experiments on LLM applications. Instead of writing ad-hoc evaluation scripts, it uses Ragas' `@experiment()` decorator to wrap your evaluation logic into a repeatable pipeline that automatically handles concurrent execution, result persistence, and iterative comparison across runs.

### Why use this?

Without a structured experiment framework, LLM evaluation tends to be scattered across notebooks and one-off scripts with no persistent record of what was tested, what changed, and whether quality improved. This workflow solves that by:

- **Persisting every experiment run** to a storage backend (CSV, JSONL, or in-memory) so results are never lost
- **Standardizing the evaluation loop** with a decorator pattern that separates test data from evaluation logic
- **Enabling A/B testing** by running different model configurations against the same dataset
- **Detecting regressions** through metric comparison between current and baseline runs

### When to use this?

Use this workflow when you want to:

- Systematically evaluate a RAG pipeline, agent, or prompt-based system
- Track quality metrics across development iterations
- Compare different model versions, prompt strategies, or system configurations
- Build a history of evaluation results for your team

**Example use cases:**

- Validating a prompt change doesn't regress answer quality before deployment
- Benchmarking a new LLM model against the current production model
- Tracking accuracy and relevance scores as you iterate on a RAG retrieval strategy
- Running nightly evaluation suites against a test dataset

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip or uv package manager

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-vibrantlabsai-ragas-experiment-driven-development.git
cd workflow-vibrantlabsai-ragas-experiment-driven-development
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run an experiment with built-in example data (no API keys needed)
python scripts/run_experiment.py

# Create a custom dataset first
python scripts/create_dataset.py --name my_dataset

# Run with a specific dataset
python scripts/run_experiment.py --dataset my_dataset --name baseline_v1
```

---

## Project Structure

```
workflow-vibrantlabsai-ragas-experiment-driven-development/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── .gitignore
├── config/
│   └── default.yaml                   # Default experiment parameters
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset_loader.py          # Dataset creation and loading
│   ├── metrics/
│   │   ├── __init__.py
│   │   ├── accuracy.py                # Discrete pass/fail accuracy metric
│   │   └── relevance.py               # Numeric word-overlap relevance metric
│   ├── experiments/
│   │   ├── __init__.py
│   │   ├── qa_experiment.py           # Main QA evaluation experiment
│   │   └── custom_llm_experiment.py   # Parameterized experiment for A/B testing
│   └── backends/
│       ├── __init__.py
│       └── backend_config.py          # Backend selection utilities
├── scripts/
│   ├── run_experiment.py              # Main entry point: run an experiment
│   ├── compare_experiments.py         # Compare two experiment runs
│   └── create_dataset.py             # Create a dataset from examples or CSV
├── examples/
│   ├── quickstart.py                  # Minimal end-to-end example (~20 lines)
│   └── ab_testing.py                  # A/B test two prompt strategies
└── tests/
    ├── __init__.py
    └── test_metrics.py                # Unit tests for custom metrics
```

**Why this structure?** The workflow spans data management, metric definition, experiment execution, and result comparison. The `src/` directory separates these concerns into focused modules. The `scripts/` directory provides CLI entry points for each workflow step. The `examples/` directory shows real usage patterns without mixing them into the library code.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--dataset` | Name of the evaluation dataset | `qa_eval_dataset` |
| `--backend` | Storage backend for datasets and experiments | `local/csv` |
| `--root-dir` | Root directory for file-based backends | `.` (current directory) |
| `--name` | Experiment run name (auto-generated if omitted) | Auto-generated |

### Supported Backends

| Backend | Description | Best For |
|---------|-------------|----------|
| `local/csv` | CSV files in local directories | Simple tabular data, spreadsheet compatibility |
| `local/jsonl` | JSONL files in local directories | Complex data with nested structures |
| `inmemory` | In-memory storage (ephemeral) | Testing and prototyping |

---

## Detailed Usage

### Step 1: Create a Dataset

A dataset contains your fixed test cases. Reuse the same dataset across experiment iterations to ensure fair comparison.

```bash
# Use built-in example QA samples
python scripts/create_dataset.py --name eval_v1

# Or load from a CSV file
python scripts/create_dataset.py --name eval_v1 --from-csv my_test_cases.csv
```

**Programmatically:**

```python
from ragas import Dataset

dataset = Dataset(name="my_eval", backend="local/csv", root_dir=".")
dataset.append({"question": "What is Python?", "expected_answer": "A programming language"})
dataset.save()
```

### Step 2: Define Metrics

Metrics score each experiment row. This workflow includes two built-in metrics:

- **accuracy** (discrete): Pass/fail based on whether the expected answer appears in the response
- **relevance_score** (numeric): Word-overlap score between 0.0 and 1.0

**Creating a custom metric:**

```python
from ragas.metrics.discrete import discrete_metric
from ragas.metrics.result import MetricResult

@discrete_metric(name="tone_check", allowed_values=["professional", "casual"])
def tone_check(response: str) -> MetricResult:
    if any(word in response.lower() for word in ["please", "thank", "regards"]):
        return MetricResult(value="professional", reason="Formal language detected")
    return MetricResult(value="casual", reason="Informal language detected")
```

### Step 3: Write an Experiment Function

The `@experiment()` decorator wraps an async function that processes one dataset row at a time:

```python
from ragas import experiment

@experiment(backend="local/csv")
async def my_experiment(row):
    response = await call_my_llm(row["question"])  # Your LLM call
    score = accuracy_metric.score(response=response, expected_answer=row["expected_answer"])
    return {**row, "response": response, "accuracy": score.value}
```

### Step 4: Run the Experiment

```bash
python scripts/run_experiment.py --dataset eval_v1 --name baseline
```

**Programmatically:**

```python
import asyncio

async def main():
    dataset = Dataset.load(name="eval_v1", backend="local/csv", root_dir=".")
    results = await my_experiment.arun(dataset, name="baseline")
    print(results.to_pandas())

asyncio.run(main())
```

### Step 5: Compare and Iterate

After modifying your system (prompt, model, retrieval strategy), run a new experiment and compare:

```bash
# Run the updated experiment
python scripts/run_experiment.py --dataset eval_v1 --name improved_v2

# Compare against baseline
python scripts/compare_experiments.py --current improved_v2 --baseline baseline --metrics accuracy,relevance

# List all experiment runs
python scripts/compare_experiments.py --list
```

### Advanced: A/B Testing with Parameterized Experiments

Pass different LLM functions to the same experiment:

```python
from src.experiments.custom_llm_experiment import custom_llm_experiment

# Test with model A
results_a = await custom_llm_experiment.arun(dataset, name="model_a", llm_fn=model_a_fn)

# Test with model B
results_b = await custom_llm_experiment.arun(dataset, name="model_b", llm_fn=model_b_fn)
```

See `examples/ab_testing.py` for a complete working example.

---

## Development

### Running Tests

```bash
pytest tests/
```

### Project Dependencies

The core dependency is `ragas>=0.2.0`. For using real LLM providers in experiments, install the appropriate SDK:

```bash
pip install openai          # For OpenAI models
pip install anthropic       # For Anthropic Claude
pip install langchain-openai  # For LangChain integration
```

---

## Workflow Diagram

```
┌──────────────────┐     ┌───────────────┐     ┌────────────────────────┐
│  Create Dataset   │────>│ Define Metrics │────>│ Write Experiment Func  │
│  (scripts/        │     │ (src/metrics/) │     │ (src/experiments/)     │
│   create_dataset) │     │               │     │                        │
└──────────────────┘     └───────────────┘     └───────────┬────────────┘
                                                            │
                                                            v
┌──────────────────┐                           ┌────────────────────────┐
│ Compare & Iterate │<──────────────────────────│   Run Experiment       │
│ (scripts/         │                           │ (scripts/              │
│  compare_         │      Modify system,       │  run_experiment)       │
│  experiments)     │──────re-run──────────────>│                        │
└──────────────────┘                           └────────────────────────┘
```

---

## References

- [Ragas Documentation](https://docs.ragas.io)
- [Ragas Experimentation Guide](https://docs.ragas.io/en/latest/concepts/experimentation/)
- [Ragas GitHub Repository](https://github.com/explodinggradients/ragas)
- [Ragas Metrics Reference](https://docs.ragas.io/en/latest/concepts/metrics/)

---

## License

This workflow implementation is provided under the MIT License.
