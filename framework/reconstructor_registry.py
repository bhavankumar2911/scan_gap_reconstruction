from abc import ABC, abstractmethod
from pathlib import Path

from framework.experiment_configuration_loader import (
    ExperimentConfiguration,
)
from framework.image_reconstructor import ImageReconstructor
from framework.trainable_image_reconstructor import TrainableImageReconstructor


class ReconstructorBuilder(ABC):
    @abstractmethod
    def build_reconstructor(self, configuration: ExperimentConfiguration) -> ImageReconstructor:
        raise NotImplementedError

    def restore_reconstructor(
        self, configuration: ExperimentConfiguration, best_model_path: Path | None
    ) -> ImageReconstructor:
        reconstructor = self.build_reconstructor(configuration)
        if isinstance(reconstructor, TrainableImageReconstructor):
            if best_model_path is None:
                raise FileNotFoundError("The experiment has no saved best model.")
            reconstructor.load_best_model(best_model_path)
        return reconstructor


class ReconstructorRegistry:
    def __init__(self) -> None:
        self._builders: dict[str, ReconstructorBuilder] = {}

    def register(self, reconstructor_name: str, builder: ReconstructorBuilder) -> None:
        if reconstructor_name in self._builders:
            raise ValueError(f"The reconstructor {reconstructor_name} is already registered.")
        self._builders[reconstructor_name] = builder

    def build_reconstructor(self, configuration: ExperimentConfiguration) -> ImageReconstructor:
        return self._find_builder(configuration).build_reconstructor(configuration)

    def restore_reconstructor(
        self, configuration: ExperimentConfiguration, experiment_directory: Path
    ) -> ImageReconstructor:
        best_model_path = next(experiment_directory.glob("*__best_model.*"), None)
        return self._find_builder(configuration).restore_reconstructor(
            configuration, best_model_path
        )

    def _find_builder(self, configuration: ExperimentConfiguration) -> ReconstructorBuilder:
        if configuration.reconstructor not in self._builders:
            raise ValueError(
                f"Unknown reconstructor {configuration.reconstructor}. "
                f"Registered reconstructors: {sorted(self._builders)}."
            )
        return self._builders[configuration.reconstructor]
