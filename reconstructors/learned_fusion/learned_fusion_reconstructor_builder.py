import keras

from experiment_tracking.upstream_experiment_model_loader import UpstreamExperimentModelLoader
from framework.experiment_configuration_loader import ExperimentConfiguration, check_exact_keys
from framework.reconstructor_registry import ReconstructorBuilder
from reconstructors.directional_interpolation.directional_interpolation_reconstructor import (
    DirectionalInterpolationReconstructor,
)
from reconstructors.learned_fusion.learned_fusion_reconstructor import LearnedFusionReconstructor


class LearnedFusionReconstructorBuilder(ReconstructorBuilder):
    def __init__(self, upstream_model_loader: UpstreamExperimentModelLoader) -> None:
        self.upstream_model_loader: UpstreamExperimentModelLoader = upstream_model_loader

    def build_reconstructor(
        self, configuration: ExperimentConfiguration
    ) -> LearnedFusionReconstructor:
        check_exact_keys(
            configuration.architecture, {"deep_reconstructor", "hidden_channels"}, "architecture"
        )
        check_exact_keys(
            configuration.method_settings,
            {"gap_length_exponent", "height_difference_softening"},
            "method_settings",
        )
        check_exact_keys(
            configuration.upstream,
            {"deep_reconstructor_configuration", "deep_reconstructor_experiment_id"},
            "upstream",
        )
        number_of_hidden_channels = configuration.architecture["hidden_channels"]
        if type(number_of_hidden_channels) is not int or number_of_hidden_channels < 1:
            raise ValueError("The setting hidden_channels must be a positive whole number.")
        deep_reconstructor = self.upstream_model_loader.load_trained_reconstructor(
            configuration.upstream["deep_reconstructor_experiment_id"],
            configuration.architecture["deep_reconstructor"],
        )
        keras.utils.set_random_seed(configuration.training.seed)
        return LearnedFusionReconstructor(
            DirectionalInterpolationReconstructor(**configuration.method_settings),
            deep_reconstructor,
            number_of_hidden_channels,
        )
