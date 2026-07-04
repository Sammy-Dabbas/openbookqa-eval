"""
OpenBookQA: Can a Suit of Armor Conduct Electricity? A New Dataset for Open Book Question Answering

Todor Mihaylov, Peter Clark, Tushar Khot, Ashish Sabharwal
https://arxiv.org/abs/1809.02789

# eval the full test split (500 questions)
inspect eval src/openbookqa_eval/openbookqa.py@openbookqa

# eval the "open book" setting, prepending the gold supporting fact
inspect eval src/openbookqa_eval/openbookqa.py@openbookqa -T use_fact=true
"""

from collections.abc import Callable
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice

DATASET_PATH = "allenai/openbookqa"
# Pinned to a specific `main` branch commit so results stay reproducible.
OPENBOOKQA_DATASET_REVISION = "388097ea7776314e93a529163e0fea805b8a6454"


@task
def openbookqa(shuffle: bool = True, use_fact: bool = False) -> Task:
    """Inspect task implementing the OpenBookQA benchmark.

    Args:
        shuffle: Whether to shuffle the dataset order (default True).
        use_fact: Whether to prepend the gold supporting science fact to the
            question, reproducing the dataset's "open book" setting (default
            False). The ``additional`` config is loaded when this is enabled,
            since it carries the ``fact1`` field.
    """
    config = "additional" if use_fact else "main"
    dataset = hf_dataset(
        path=DATASET_PATH,
        name=config,
        split="test",
        sample_fields=record_to_sample(use_fact=use_fact),
        shuffle=shuffle,
        revision=OPENBOOKQA_DATASET_REVISION,
    )

    return Task(
        dataset=dataset,
        solver=multiple_choice(),
        scorer=choice(),
        config=GenerateConfig(temperature=0),
    )


def record_to_sample(
    use_fact: bool = False,
) -> Callable[[dict[str, Any]], Sample]:
    """Build a record-to-sample converter, optionally prepending the fact.

    Returns a closure so the ``use_fact`` flag can be applied per record while
    still matching the ``sample_fields`` callable signature expected by
    ``hf_dataset``.
    """

    def converter(record: dict[str, Any]) -> Sample:
        question = record["question_stem"]
        if use_fact and record.get("fact1"):
            question = f"Fact: {record['fact1']}\n\n{question}"
        return Sample(
            id=record["id"],
            input=question,
            choices=[str(text) for text in record["choices"]["text"]],
            target=record["answerKey"],
        )

    return converter
