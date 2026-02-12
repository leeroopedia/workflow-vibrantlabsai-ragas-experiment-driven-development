#!/usr/bin/env python3
"""Run a QA evaluation experiment using the Ragas @experiment decorator.

This is the main entry point for executing the experiment-driven development
workflow. It creates (or loads) a dataset, runs the experiment function against
all rows, and saves results to the configured storage backend.

Usage:
    python scripts/run_experiment.py
    python scripts/run_experiment.py --dataset my_dataset --backend local/csv
    python scripts/run_experiment.py --name baseline_v1
    python scripts/run_experiment.py --help
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path so imports work
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset_loader import create_dataset, get_example_qa_samples, load_dataset
from src.experiments.qa_experiment import qa_experiment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def run(args: argparse.Namespace) -> None:
    """Execute the experiment workflow."""
    root_dir = args.root_dir

    # Step 1: Create or load dataset
    try:
        dataset = load_dataset(
            name=args.dataset,
            backend=args.backend,
            root_dir=root_dir,
        )
        logger.info("Loaded existing dataset '%s' with %d rows", args.dataset, len(dataset))
    except FileNotFoundError:
        logger.info("Dataset '%s' not found. Creating with example samples...", args.dataset)
        samples = get_example_qa_samples()
        dataset = create_dataset(
            name=args.dataset,
            samples=samples,
            backend=args.backend,
            root_dir=root_dir,
        )
        logger.info("Created dataset '%s' with %d samples", args.dataset, len(dataset))

    # Step 2: Run experiment
    logger.info("Starting experiment run...")
    experiment_result = await qa_experiment.arun(
        dataset,
        name=args.name,
    )

    logger.info("Experiment completed: %s", experiment_result)
    logger.info("Results saved to backend '%s'", args.backend)

    # Step 3: Display summary
    df = experiment_result.to_pandas()
    print("\n--- Experiment Results ---")
    print(df.to_string(index=False))

    # Aggregate metrics
    if "accuracy" in df.columns:
        pass_count = (df["accuracy"] == "pass").sum()
        total = len(df)
        print(f"\nAccuracy: {pass_count}/{total} ({pass_count / total * 100:.1f}%)")

    if "relevance" in df.columns:
        try:
            avg_relevance = df["relevance"].astype(float).mean()
            print(f"Avg Relevance: {avg_relevance:.3f}")
        except (ValueError, TypeError):
            pass

    print("\nExperiment saved. Use 'scripts/compare_experiments.py' to compare runs.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        default="qa_eval_dataset",
        help="Name of the dataset to use (default: qa_eval_dataset)",
    )
    parser.add_argument(
        "--backend",
        default="local/csv",
        help="Storage backend (default: local/csv). Options: local/csv, local/jsonl",
    )
    parser.add_argument(
        "--root-dir",
        default=".",
        help="Root directory for file-based backends (default: current directory)",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Experiment name (auto-generated if not specified)",
    )
    args = parser.parse_args()

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
