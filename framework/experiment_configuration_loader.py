from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TrainingConfiguration:
    seed: int
    quick_run: bool


@dataclass(frozen=True)
class ExperimentConfiguration:
    reconstructor: str
    architecture: dict[str, Any]
    method_settings: dict[str, Any]
    training: TrainingConfiguration
    loss: dict[str, Any]
    upstream: dict[str, Any]

    def to_dictionary(self) -> dict[str, Any]:
        return {
            "reconstructor": self.reconstructor,
            "architecture": dict(self.architecture),
            "method_settings": dict(self.method_settings),
            "training": {
                "seed": self.training.seed,
                "quick_run": self.training.quick_run,
            },
            "loss": dict(self.loss),
            "upstream": dict(self.upstream),
        }


def check_exact_keys(settings: Any, expected_keys: set[str], block_name: str) -> None:
    if not isinstance(settings, dict):
        raise ValueError(f"The {block_name} block must contain named settings.")
    missing_keys = sorted(expected_keys - set(settings))
    unknown_keys = sorted(str(key) for key in set(settings) - expected_keys)
    if missing_keys or unknown_keys:
        raise ValueError(
            f"The {block_name} block has missing keys {missing_keys} "
            f"and unknown keys {unknown_keys}."
        )


class ExperimentConfigurationLoader:
    BLOCK_NAMES: frozenset[str] = frozenset(
        {"reconstructor", "architecture", "method_settings", "training", "loss", "upstream"}
    )
    TRAINING_KEYS: frozenset[str] = frozenset({"seed", "quick_run"})

    def load_configuration(self, configuration_path: Path) -> ExperimentConfiguration:
        settings = yaml.safe_load(configuration_path.read_text(encoding="utf-8"))
        check_exact_keys(settings, set(self.BLOCK_NAMES), "top level")
        if not isinstance(settings["reconstructor"], str):
            raise ValueError("The reconstructor must be a registry name.")
        for block_name in ("architecture", "method_settings", "loss", "upstream"):
            if not isinstance(settings[block_name], dict):
                raise ValueError(f"The {block_name} block must contain named settings or be {{}}.")
        return ExperimentConfiguration(
            reconstructor=settings["reconstructor"],
            architecture=settings["architecture"],
            method_settings=settings["method_settings"],
            training=self._load_training_configuration(settings["training"]),
            loss=settings["loss"],
            upstream=settings["upstream"],
        )

    def _load_training_configuration(self, settings: Any) -> TrainingConfiguration:
        check_exact_keys(settings, set(self.TRAINING_KEYS), "training")
        if type(settings["seed"]) is not int:
            raise ValueError("The seed must be a whole number.")
        if type(settings["quick_run"]) is not bool:
            raise ValueError("The quick_run flag must be true or false.")
        return TrainingConfiguration(seed=settings["seed"], quick_run=settings["quick_run"])
