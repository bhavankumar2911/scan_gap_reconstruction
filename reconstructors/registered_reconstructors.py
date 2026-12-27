from framework.reconstructor_registry import ReconstructorRegistry
from reconstructors.directional_interpolation_reconstructor_builder import (
    DirectionalInterpolationReconstructorBuilder,
)


def make_reconstructor_registry() -> ReconstructorRegistry:
    registry = ReconstructorRegistry()
    registry.register("directional_interpolation", DirectionalInterpolationReconstructorBuilder())
    return registry
