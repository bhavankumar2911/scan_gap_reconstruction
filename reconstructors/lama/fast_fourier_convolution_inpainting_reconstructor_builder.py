import keras

from framework.experiment_configuration_loader import ExperimentConfiguration, check_exact_keys
from framework.reconstructor_registry import ReconstructorBuilder
from reconstructors.lama.fast_fourier_convolution_inpainting_reconstructor import (
    FastFourierConvolutionInpaintingReconstructor,
)


class FastFourierConvolutionInpaintingReconstructorBuilder(ReconstructorBuilder):
    ARCHITECTURE_SETTING_NAMES: frozenset[str] = frozenset({"residual_blocks", "base_channels"})

    def build_reconstructor(
        self, configuration: ExperimentConfiguration
    ) -> FastFourierConvolutionInpaintingReconstructor:
        check_exact_keys(configuration.method_settings, set(), "method_settings")
        check_exact_keys(configuration.loss, set(), "loss")
        check_exact_keys(configuration.upstream, set(), "upstream")
        check_exact_keys(
            configuration.architecture, set(self.ARCHITECTURE_SETTING_NAMES), "architecture"
        )
        for setting_name, value in configuration.architecture.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"The setting {setting_name} must be a positive whole number.")
        keras.utils.set_random_seed(configuration.training.seed)
        return FastFourierConvolutionInpaintingReconstructor(
            number_of_residual_blocks=configuration.architecture["residual_blocks"],
            number_of_base_channels=configuration.architecture["base_channels"],
        )
