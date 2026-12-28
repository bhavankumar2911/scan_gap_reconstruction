import json
from pathlib import Path

from framework.experiment_configuration_loader import ExperimentConfigurationLoader
from framework.reconstructor_registry import ReconstructorRegistry
from framework.trainable_image_reconstructor import TrainableImageReconstructor


class UpstreamExperimentModelLoader:
    def __init__(self, experiments_directory: Path, registry: ReconstructorRegistry) -> None:
        self.experiments_directory: Path = experiments_directory
        self.registry: ReconstructorRegistry = registry

    def load_trained_reconstructor(
        self, experiment_identifier: str | None, expected_reconstructor_name: str
    ) -> TrainableImageReconstructor:
        if not experiment_identifier:
            raise ValueError(
                f"Give the ID of a finished {expected_reconstructor_name} experiment "
                "with --deep-reconstructor-experiment-id."
            )
        experiment_directory = self.experiments_directory / experiment_identifier
        if not experiment_directory.is_dir():
            raise FileNotFoundError(f"The experiment {experiment_directory} does not exist.")
        self._check_experiment(experiment_directory)
        configuration = ExperimentConfigurationLoader().load_configuration(
            experiment_directory / "configuration.yaml"
        )
        if configuration.reconstructor != expected_reconstructor_name:
            raise ValueError(
                f"The experiment {experiment_identifier} trained {configuration.reconstructor}, "
                f"but {expected_reconstructor_name} is needed."
            )
        reconstructor = self.registry.restore_reconstructor(configuration, experiment_directory)
        if not isinstance(reconstructor, TrainableImageReconstructor):
            raise TypeError(f"The experiment {experiment_identifier} has no trained network.")
        return reconstructor

    @staticmethod
    def _check_experiment(experiment_directory: Path) -> None:
        information = json.loads((experiment_directory / "run_information.json").read_text())
        if information["status"] != "finished" or information["quick_run"]:
            raise ValueError(f"The experiment {experiment_directory.name} is not a finished run.")
        report_path = experiment_directory / "verification_report.json"
        if not report_path.exists():
            raise FileNotFoundError(
                f"Run verify_experiment.py --experiment-id {experiment_directory.name} first."
            )
        if json.loads(report_path.read_text())["verdict"] != "PASS":
            raise ValueError(f"The experiment {experiment_directory.name} failed verification.")
