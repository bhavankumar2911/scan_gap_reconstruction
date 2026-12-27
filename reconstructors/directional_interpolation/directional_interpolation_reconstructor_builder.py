from framework.experiment_configuration_loader import (
    ExperimentConfiguration,
    check_exact_keys,
)
from framework.reconstructor_registry import ReconstructorBuilder
from reconstructors.directional_interpolation.directional_interpolation_reconstructor import (
    DirectionalInterpolationReconstructor,
)


class DirectionalInterpolationReconstructorBuilder(ReconstructorBuilder):
    METHOD_SETTING_NAMES: frozenset[str] = frozenset(
        {"gap_length_exponent", "height_difference_softening"}
    )

    def build_reconstructor(
        self, configuration: ExperimentConfiguration
    ) -> DirectionalInterpolationReconstructor:
        check_exact_keys(configuration.architecture, set(), "architecture")
        check_exact_keys(configuration.loss, set(), "loss")
        check_exact_keys(configuration.upstream, set(), "upstream")
        check_exact_keys(
            configuration.method_settings, set(self.METHOD_SETTING_NAMES), "method_settings"
        )
        for setting_name, value in configuration.method_settings.items():
            if type(value) not in (int, float):
                raise ValueError(f"The setting {setting_name} must be a number.")
        return DirectionalInterpolationReconstructor(**configuration.method_settings)
