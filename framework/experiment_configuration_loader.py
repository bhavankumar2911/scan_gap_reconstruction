from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class NetworkTrainingConfiguration:
    learning_rate: float
    batch_size: int
    crop_size: int
    crops_per_image: int
    maximum_epochs: int
    number_of_selection_images: int
    learning_rate_reduction_factor: float
    learning_rate_patience: int
    minimum_learning_rate: float
    early_stopping_patience: int


@dataclass(frozen=True)
class TrainingConfiguration:
    seed: int
    quick_run: bool
    network_training: NetworkTrainingConfiguration | None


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
                **self._list_network_training_settings(),
            },
            "loss": dict(self.loss),
            "upstream": dict(self.upstream),
        }

    def make_quick_variant(self) -> "ExperimentConfiguration":
        network_training = self.training.network_training
        if network_training is not None:
            network_training = replace(
                network_training,
                batch_size=min(network_training.batch_size, 2),
                crops_per_image=1,
                maximum_epochs=2,
                number_of_selection_images=2,
            )
        return replace(
            self,
            training=replace(self.training, quick_run=True, network_training=network_training),
        )

    def use_deep_reconstructor_experiment(
        self, experiment_identifier: str
    ) -> "ExperimentConfiguration":
        if "deep_reconstructor_experiment_id" not in self.upstream:
            raise ValueError("Only fusion configurations use a deep reconstructor experiment.")
        return replace(
            self,
            upstream={**self.upstream, "deep_reconstructor_experiment_id": experiment_identifier},
        )

    def _list_network_training_settings(self) -> dict[str, Any]:
        if self.training.network_training is None:
            return {}
        return asdict(self.training.network_training)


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
        network_training = None
        if isinstance(settings, dict) and set(settings) - self.TRAINING_KEYS:
            network_training = self._load_network_training_configuration(settings)
        else:
            check_exact_keys(settings, set(self.TRAINING_KEYS), "training")
        if type(settings["seed"]) is not int:
            raise ValueError("The seed must be a whole number.")
        if type(settings["quick_run"]) is not bool:
            raise ValueError("The quick_run flag must be true or false.")
        return TrainingConfiguration(settings["seed"], settings["quick_run"], network_training)

    def _load_network_training_configuration(
        self, settings: dict[str, Any]
    ) -> NetworkTrainingConfiguration:
        setting_types = {field.name: field.type for field in fields(NetworkTrainingConfiguration)}
        check_exact_keys(settings, set(setting_types) | self.TRAINING_KEYS, "training")
        for setting_name, setting_type in setting_types.items():
            if type(settings[setting_name]) is not setting_type or settings[setting_name] <= 0:
                raise ValueError(
                    f"The setting {setting_name} must be a positive {setting_type.__name__}."
                )
        return NetworkTrainingConfiguration(**{name: settings[name] for name in setting_types})
