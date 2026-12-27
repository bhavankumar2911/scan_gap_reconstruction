from abc import ABC, abstractmethod

from framework.experiment_configuration_loader import (
    ExperimentConfiguration,
)
from framework.image_reconstructor import ImageReconstructor


class ReconstructorBuilder(ABC):
    @abstractmethod
    def build_reconstructor(self, configuration: ExperimentConfiguration) -> ImageReconstructor:
        raise NotImplementedError


class ReconstructorRegistry:
    def __init__(self) -> None:
        self._builders: dict[str, ReconstructorBuilder] = {}

    def register(self, reconstructor_name: str, builder: ReconstructorBuilder) -> None:
        if reconstructor_name in self._builders:
            raise ValueError(f"The reconstructor {reconstructor_name} is already registered.")
        self._builders[reconstructor_name] = builder

    def build_reconstructor(self, configuration: ExperimentConfiguration) -> ImageReconstructor:
        if configuration.reconstructor not in self._builders:
            raise ValueError(
                f"Unknown reconstructor {configuration.reconstructor}. "
                f"Registered reconstructors: {sorted(self._builders)}."
            )
        return self._builders[configuration.reconstructor].build_reconstructor(configuration)
