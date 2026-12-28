from dataclasses import dataclass


@dataclass(frozen=True)
class AcceptanceCriteria:
    lowest_accepted_psnr: float
    must_reach_deep_reconstructor_psnr: bool


ACCEPTANCE_CRITERIA_PER_RECONSTRUCTOR: dict[str, AcceptanceCriteria] = {
    "directional_interpolation": AcceptanceCriteria(35.0, False),
    "lama": AcceptanceCriteria(30.0, False),
    "learned_fusion": AcceptanceCriteria(35.0, True),
    "big_lama": AcceptanceCriteria(33.0, False),
}
