import csv
from collections.abc import Callable
from dataclasses import asdict, fields
from pathlib import Path

import numpy

from framework.masked_image_evaluator import ImageEvaluation
from framework.reconstruction_metric_calculator import ReconstructionMetrics


class ValidationResultWriter:
    METRIC_NAMES: tuple[str, ...] = tuple(field.name for field in fields(ReconstructionMetrics))

    def __init__(self, experiment_directory: Path) -> None:
        self.experiment_directory: Path = experiment_directory

    def write_metrics_per_image(self, evaluations: list[ImageEvaluation]) -> None:
        self._write_table(
            "validation_metrics_per_image.csv",
            [
                {
                    "image_name": evaluation.image_name,
                    "sequence_name": evaluation.sequence_name,
                    "pattern_name": evaluation.pattern_name,
                    **asdict(evaluation.metrics),
                }
                for evaluation in evaluations
            ],
        )

    def write_summary(self, evaluations: list[ImageEvaluation]) -> list[dict[str, str | float]]:
        summary_rows = [
            *self._summarise_groups("overall", evaluations, lambda evaluation: "all"),
            *self._summarise_groups(
                "pattern", evaluations, lambda evaluation: evaluation.pattern_name
            ),
            *self._summarise_groups(
                "sequence", evaluations, lambda evaluation: evaluation.sequence_name
            ),
        ]
        self._write_table("validation_summary.csv", summary_rows)
        return summary_rows

    def _summarise_groups(
        self,
        grouping: str,
        evaluations: list[ImageEvaluation],
        get_group_name: Callable[[ImageEvaluation], str],
    ) -> list[dict[str, str | float]]:
        groups: dict[str, list[ImageEvaluation]] = {}
        for evaluation in evaluations:
            groups.setdefault(get_group_name(evaluation), []).append(evaluation)
        return [
            {
                "grouping": grouping,
                "group_name": group_name,
                "number_of_reconstructions": len(members),
                **{
                    metric_name: float(
                        numpy.nanmean([getattr(member.metrics, metric_name) for member in members])
                    )
                    for metric_name in self.METRIC_NAMES
                },
            }
            for group_name, members in groups.items()
        ]

    def _write_table(self, file_name: str, rows: list[dict[str, str | float]]) -> None:
        with (self.experiment_directory / file_name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
