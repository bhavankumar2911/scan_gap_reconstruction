from experiment_tracking.upstream_experiment_model_loader import UpstreamExperimentModelLoader
from framework.reconstructor_registry import ReconstructorRegistry
from framework.run_environment_paths import RunEnvironmentPaths
from reconstructors.big_lama.fine_tuned_big_lama_reconstructor_builder import (
    FineTunedBigLamaReconstructorBuilder,
)
from reconstructors.directional_interpolation.directional_interpolation_reconstructor_builder import (
    DirectionalInterpolationReconstructorBuilder,
)
from reconstructors.lama.fast_fourier_convolution_inpainting_reconstructor_builder import (
    FastFourierConvolutionInpaintingReconstructorBuilder,
)
from reconstructors.learned_fusion.learned_fusion_reconstructor_builder import (
    LearnedFusionReconstructorBuilder,
)


def make_reconstructor_registry(paths: RunEnvironmentPaths) -> ReconstructorRegistry:
    registry = ReconstructorRegistry()
    registry.register("directional_interpolation", DirectionalInterpolationReconstructorBuilder())
    registry.register("lama", FastFourierConvolutionInpaintingReconstructorBuilder())
    registry.register(
        "big_lama", FineTunedBigLamaReconstructorBuilder(paths.pretrained_weights_directory)
    )
    registry.register(
        "learned_fusion",
        LearnedFusionReconstructorBuilder(
            UpstreamExperimentModelLoader(paths.experiments_directory, registry)
        ),
    )
    return registry
