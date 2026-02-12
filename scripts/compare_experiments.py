#!/usr/bin/env python3
"""Compare experiment results across multiple runs.

Loads experiment results from the storage backend and displays a side-by-side
comparison of metric scores. Supports both numeric and categorical metrics
with delta calculations for regression detection.

Usage:
    python scripts/compare_experiments.py --current experiment_1 --baseline experiment_2
    python scripts/compare_experiments.py --list
    python scripts/compare_experiments.py --help
"""

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def list_experiments(backend: str, root_dir: str) -> None:
    """List all available experiments in the backend."""
    from ragas.backends import get_registry

    registry = get_registry()
    backend_class = registry[backend]
    backend_instance = backend_class(root_dir=root_dir)

    experiments = backend_instance.list_experiments()
    if not experiments:
        print("No experiments found.")
        return

    print("Available experiments:")
    for name in experiments:
        print(f"  - {name}")


def load_experiment_data(name: str, backend: str, root_dir: str):
    """Load experiment data from backend."""
    from ragas.experiment import Experiment

    return Experiment.load(name=name, backend=backend, root_dir=root_dir)


def compare(current_name: str, baseline_name: str, backend: str, root_dir: str, metrics: str) -> None:
    """Compare two experiment runs and display metric deltas."""
    current = load_experiment_data(current_name, backend, root_dir)
    baseline = load_experiment_data(baseline_name, backend, root_dir)

    metric_fields = [m.strip() for m in metrics.split(",") if m.strip()]

    print(f"\n{'='*60}")
    print(f"  Experiment Comparison")
    print(f"  Current:  {current_name} ({len(current)} rows)")
    print(f"  Baseline: {baseline_name} ({len(baseline)} rows)")
    print(f"{'='*60}\n")

    for field in metric_fields:
        current_values = []
        baseline_values = []

        for row in current:
            val = row.get(field) if isinstance(row, dict) else getattr(row, field, None)
            if val is not None:
                current_values.append(val)

        for row in baseline:
            val = row.get(field) if isinstance(row, dict) else getattr(row, field, None)
            if val is not None:
                baseline_values.append(val)

        if not current_values:
            print(f"  {field}: no data in current experiment")
            continue

        # Determine metric type
        if isinstance(current_values[0], (int, float)):
            # Numeric metric
            try:
                current_avg = sum(float(v) for v in current_values) / len(current_values)
                baseline_avg = sum(float(v) for v in baseline_values) / len(baseline_values) if baseline_values else 0.0
                delta = current_avg - baseline_avg
                arrow = "^" if delta > 0 else "v" if delta < 0 else "="
                status = "IMPROVED" if delta > 0 else "REGRESSED" if delta < 0.01 * -1 else "STABLE"
                print(f"  {field}:")
                print(f"    Current:  {current_avg:.4f}")
                print(f"    Baseline: {baseline_avg:.4f}")
                print(f"    Delta:    {arrow} {delta:+.4f} [{status}]")
            except (ValueError, TypeError):
                print(f"  {field}: could not compute numeric comparison")
        else:
            # Categorical metric
            current_counts = Counter(current_values)
            baseline_counts = Counter(baseline_values)
            all_categories = sorted(set(current_counts.keys()) | set(baseline_counts.keys()))

            print(f"  {field}:")
            for cat in all_categories:
                c = current_counts.get(cat, 0)
                b = baseline_counts.get(cat, 0)
                d = c - b
                delta_str = f"+{d}" if d > 0 else str(d)
                print(f"    {cat}: {c} (baseline: {b}, delta: {delta_str})")

        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--current",
        help="Name of the current experiment run",
    )
    parser.add_argument(
        "--baseline",
        help="Name of the baseline experiment run to compare against",
    )
    parser.add_argument(
        "--metrics",
        default="accuracy,relevance",
        help="Comma-separated metric field names to compare (default: accuracy,relevance)",
    )
    parser.add_argument(
        "--backend",
        default="local/csv",
        help="Storage backend (default: local/csv)",
    )
    parser.add_argument(
        "--root-dir",
        default=".",
        help="Root directory for file-based backends",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        dest="list_experiments",
        help="List all available experiments",
    )
    args = parser.parse_args()

    if args.list_experiments:
        list_experiments(args.backend, args.root_dir)
        return

    if not args.current or not args.baseline:
        parser.error("Both --current and --baseline are required for comparison")

    compare(args.current, args.baseline, args.backend, args.root_dir, args.metrics)


if __name__ == "__main__":
    main()
