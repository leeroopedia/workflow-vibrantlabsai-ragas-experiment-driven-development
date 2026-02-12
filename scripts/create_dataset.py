#!/usr/bin/env python3
"""Create a new evaluation dataset from built-in examples or a CSV file.

Usage:
    python scripts/create_dataset.py --name my_dataset
    python scripts/create_dataset.py --name my_dataset --from-csv data.csv
    python scripts/create_dataset.py --help
"""

import argparse
import csv
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset_loader import create_dataset, get_example_qa_samples

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--name",
        default="qa_eval_dataset",
        help="Name for the dataset (default: qa_eval_dataset)",
    )
    parser.add_argument(
        "--from-csv",
        default=None,
        help="Path to a CSV file to load as dataset. Expected columns: question, expected_answer",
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
    args = parser.parse_args()

    if args.from_csv:
        csv_path = Path(args.from_csv)
        if not csv_path.exists():
            logger.error("CSV file not found: %s", csv_path)
            sys.exit(1)

        samples = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                samples.append(dict(row))

        logger.info("Loaded %d samples from %s", len(samples), csv_path)
    else:
        samples = get_example_qa_samples()
        logger.info("Using %d built-in QA samples", len(samples))

    dataset = create_dataset(
        name=args.name,
        samples=samples,
        backend=args.backend,
        root_dir=args.root_dir,
    )

    print(f"Dataset '{args.name}' created with {len(dataset)} rows")
    print(f"Backend: {args.backend}")
    print(f"Root dir: {args.root_dir}")


if __name__ == "__main__":
    main()
