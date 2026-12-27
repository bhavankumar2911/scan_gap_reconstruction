from framework.reconstructor_registry import ReconstructorRegistry
from reconstructors.directional_interpolation.directional_interpolation_reconstructor_builder import (
    DirectionalInterpolationReconstructorBuilder,
)
from reconstructors.lama.fast_fourier_convolution_inpainting_reconstructor_builder import (
    FastFourierConvolutionInpaintingReconstructorBuilder,
)


def make_reconstructor_registry() -> ReconstructorRegistry:
    registry = ReconstructorRegistry()
    registry.register("directional_interpolation", DirectionalInterpolationReconstructorBuilder())
    registry.register("lama", FastFourierConvolutionInpaintingReconstructorBuilder())
    return registry
