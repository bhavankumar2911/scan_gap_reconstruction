from pathlib import Path

from framework.experiment_configuration_loader import ExperimentConfiguration, check_exact_keys
from framework.reconstructor_registry import ReconstructorBuilder
from pretrained_models.pretrained_weight_downloader import PretrainedWeightDownloader
from reconstructors.big_lama.fine_tuned_big_lama_reconstructor import (
    FineTunedBigLamaReconstructor,
)


class FineTunedBigLamaReconstructorBuilder(ReconstructorBuilder):
    def __init__(self, pretrained_weights_directory: Path) -> None:
        self.weight_downloader: PretrainedWeightDownloader = PretrainedWeightDownloader(
            pretrained_weights_directory
        )

    def build_reconstructor(
        self, configuration: ExperimentConfiguration
    ) -> FineTunedBigLamaReconstructor:
        self._check_configuration(configuration)
        return FineTunedBigLamaReconstructor(
            self.weight_downloader.provide_weight_file(
                configuration.method_settings["pretrained_weights"]
            )
        )

    def restore_reconstructor(
        self, configuration: ExperimentConfiguration, best_model_path: Path | None
    ) -> FineTunedBigLamaReconstructor:
        self._check_configuration(configuration)
        if best_model_path is None:
            raise FileNotFoundError("The experiment has no saved best model.")
        return FineTunedBigLamaReconstructor(best_model_path)

    @staticmethod
    def _check_configuration(configuration: ExperimentConfiguration) -> None:
        check_exact_keys(configuration.upstream, set(), "upstream")
        check_exact_keys(configuration.architecture, {"starting_weights"}, "architecture")
        check_exact_keys(configuration.method_settings, {"pretrained_weights"}, "method_settings")
        if configuration.architecture["starting_weights"] != "pretrained_fine_tuned":
            raise ValueError("Big-LaMa always starts from its pretrained weights.")
