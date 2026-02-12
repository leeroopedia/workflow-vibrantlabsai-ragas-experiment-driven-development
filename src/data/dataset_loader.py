"""Dataset creation and loading utilities for experiment-driven development.

This module provides functions to create and load datasets using Ragas' Dataset class
with pluggable storage backends. Datasets serve as the fixed test inputs that remain
constant across experiment iterations, enabling fair comparison between runs.
"""

import logging
import typing as t

from pydantic import BaseModel
from ragas import Dataset

logger = logging.getLogger(__name__)


class QATestSample(BaseModel):
    """Schema for a question-answering test sample.

    Attributes:
        question: The user query to evaluate against.
        expected_answer: The reference answer for correctness comparison.
        context: Optional retrieval context relevant to the question.
    """

    question: str
    expected_answer: str
    context: t.Optional[str] = None


def create_dataset(
    name: str,
    samples: t.List[t.Dict[str, t.Any]],
    backend: str = "local/csv",
    root_dir: str = ".",
) -> Dataset:
    """Create and persist a new evaluation dataset.

    Args:
        name: Unique identifier for the dataset.
        samples: List of dictionaries, each representing a test case row.
        backend: Storage backend identifier (e.g., "local/csv", "local/jsonl").
        root_dir: Root directory for file-based backends.

    Returns:
        A Dataset instance with the data saved to the configured backend.

    Example:
        >>> samples = [
        ...     {"question": "What is Python?", "expected_answer": "A programming language"},
        ...     {"question": "What is 2+2?", "expected_answer": "4"},
        ... ]
        >>> dataset = create_dataset("my_eval_set", samples)
    """
    dataset = Dataset(name=name, backend=backend, root_dir=root_dir)

    for sample in samples:
        dataset.append(sample)

    dataset.save()
    logger.info("Created dataset '%s' with %d samples (backend=%s)", name, len(samples), backend)
    return dataset


def load_dataset(
    name: str,
    backend: str = "local/csv",
    root_dir: str = ".",
    data_model: t.Optional[t.Type[BaseModel]] = None,
) -> Dataset:
    """Load an existing dataset from the configured backend.

    Args:
        name: Name of the dataset to load.
        backend: Storage backend identifier.
        root_dir: Root directory for file-based backends.
        data_model: Optional Pydantic model to validate loaded rows.

    Returns:
        A Dataset instance with the loaded data.

    Raises:
        FileNotFoundError: If the dataset does not exist in the backend.
    """
    dataset = Dataset.load(name=name, backend=backend, data_model=data_model, root_dir=root_dir)
    logger.info("Loaded dataset '%s' with %d rows", name, len(dataset))
    return dataset


def get_example_qa_samples() -> t.List[t.Dict[str, str]]:
    """Return a built-in set of QA test samples for quick experimentation.

    Returns:
        A list of dictionaries with question/expected_answer pairs covering
        general knowledge topics.
    """
    return [
        {
            "question": "What is the capital of France?",
            "expected_answer": "Paris",
        },
        {
            "question": "What is 2 + 2?",
            "expected_answer": "4",
        },
        {
            "question": "What is the largest planet in our solar system?",
            "expected_answer": "Jupiter",
        },
        {
            "question": "Who wrote Romeo and Juliet?",
            "expected_answer": "William Shakespeare",
        },
        {
            "question": "What is the chemical symbol for water?",
            "expected_answer": "H2O",
        },
        {
            "question": "What programming language is known for data science?",
            "expected_answer": "Python",
        },
        {
            "question": "What is the speed of light in a vacuum?",
            "expected_answer": "299,792,458 meters per second",
        },
        {
            "question": "Who painted the Mona Lisa?",
            "expected_answer": "Leonardo da Vinci",
        },
        {
            "question": "What is the tallest mountain on Earth?",
            "expected_answer": "Mount Everest",
        },
        {
            "question": "What year did the first moon landing occur?",
            "expected_answer": "1969",
        },
    ]
