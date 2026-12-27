from pathlib import Path

import yaml

from framework.experiment_configuration_loader import (
    ExperimentConfiguration,
)


class ExperimentDirectoryManager:
    def __init__(self, experiments_directory: Path) -> None:
        self.experiments_directory: Path = experiments_directory

    def create_experiment_directory(
        self, experiment_identifier: str, configuration: ExperimentConfiguration
    ) -> Path:
        parent_directory = self.experiments_directory
        if configuration.training.quick_run:
            parent_directory = parent_directory / "quick_runs"
        experiment_directory = parent_directory / experiment_identifier
        experiment_directory.mkdir(parents=True, exist_ok=False)
        self._save_configuration(experiment_directory, configuration)
        return experiment_directory

    @staticmethod
    def _save_configuration(
        experiment_directory: Path, configuration: ExperimentConfiguration
    ) -> None:
        configuration_text = yaml.safe_dump(configuration.to_dictionary(), sort_keys=False)
        (experiment_directory / "configuration.yaml").write_text(
            configuration_text, encoding="utf-8"
        )
