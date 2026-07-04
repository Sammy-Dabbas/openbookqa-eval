"""Offline tests for the standalone OpenBookQA evaluation.

These tests are deterministic and do not hit the network. The single
end-to-end test that downloads the Hugging Face dataset is marked
``huggingface`` so it can be excluded by default with
``pytest -m "not huggingface"``.
"""

from typing import Any

import pytest
from inspect_ai import Task
from inspect_ai.dataset import Sample

from openbookqa_eval import openbookqa, record_to_sample
from openbookqa_eval.openbookqa import (
    DATASET_PATH,
    OPENBOOKQA_DATASET_REVISION,
)

SAMPLE_RECORD: dict[str, Any] = {
    "id": "8-343",
    "question_stem": (
        "A person wants to start saving money so that they can afford a nice "
        "vacation at the end of the year. After looking over their budget and "
        "expenses, they decide the best way to save money is to"
    ),
    "choices": {
        "text": [
            "make more phone calls",
            "quit eating lunch out",
            "buy less with monopoly money",
            "have lunch with friends",
        ],
        "label": ["A", "B", "C", "D"],
    },
    "answerKey": "B",
    "fact1": "using less resources usually causes money to be saved",
}


def test_record_to_sample() -> None:
    """A raw record is converted to a four-choice Sample with a letter target."""
    sample = record_to_sample()(SAMPLE_RECORD)

    assert isinstance(sample, Sample)
    assert sample.id == "8-343"
    assert sample.input == SAMPLE_RECORD["question_stem"]
    assert sample.choices == SAMPLE_RECORD["choices"]["text"]
    assert sample.choices is not None and len(sample.choices) == 4
    assert sample.target == "B"


def test_record_to_sample_use_fact_prepends_fact() -> None:
    """With use_fact=True the gold supporting fact is prepended to the question."""
    sample = record_to_sample(use_fact=True)(SAMPLE_RECORD)

    assert isinstance(sample.input, str)
    assert sample.input.startswith("Fact: using less resources usually causes money")
    assert SAMPLE_RECORD["question_stem"] in sample.input
    # The target and choices are unchanged by the open-book framing.
    assert sample.target == "B"
    assert sample.choices == SAMPLE_RECORD["choices"]["text"]


def test_record_to_sample_use_fact_without_fact_field() -> None:
    """use_fact tolerates records that lack a fact1 value."""
    record = {k: v for k, v in SAMPLE_RECORD.items() if k != "fact1"}
    sample = record_to_sample(use_fact=True)(record)

    assert sample.input == record["question_stem"]


def test_record_to_sample_coerces_choice_text_to_str() -> None:
    """Choice text values are coerced to plain strings."""
    record = {**SAMPLE_RECORD, "choices": {"text": [1, 2, 3, 4], "label": list("ABCD")}}
    sample = record_to_sample()(record)

    assert sample.choices == ["1", "2", "3", "4"]


def test_dataset_revision_is_pinned() -> None:
    """The dataset revision is a full 40-char commit SHA for reproducibility."""
    assert DATASET_PATH == "allenai/openbookqa"
    assert len(OPENBOOKQA_DATASET_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in OPENBOOKQA_DATASET_REVISION)


@pytest.mark.huggingface
def test_task_builds_and_has_components() -> None:
    """Constructing the task loads the pinned dataset and wires solver/scorer."""
    obj = openbookqa()
    assert isinstance(obj, Task)
    assert obj.dataset is not None
    assert len(obj.dataset) > 0
    assert obj.solver is not None
    assert obj.scorer is not None


@pytest.mark.huggingface
def test_end_to_end_mock_model() -> None:
    """End-to-end run of the OpenBookQA task against the mock model."""
    from inspect_ai import eval as inspect_eval

    [log] = inspect_eval(
        tasks=openbookqa(),
        limit=1,
        model="mockllm/model",
    )
    assert log.status == "success"
    assert log.results is not None
    assert log.results.scores[0].metrics
