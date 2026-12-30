import json
import os
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from framework.experiment_configuration_loader import (
    ExperimentConfiguration,
)
from framework.run_environment_paths import RunEnvironmentPaths
from framework.sequence_level_split_loader import SequenceLevelSplit


@dataclass(frozen=True)
class GitState:
    branch: str | None
    commit: str | None
    has_uncommitted_changes: bool | None

    @property
    def is_clean_checkout(self) -> bool:
        return self.commit is not None and self.has_uncommitted_changes is False


class GitStateReader:
    def __init__(self, repository_directory: Path) -> None:
        self.repository_directory: Path = repository_directory

    def read_git_state(self) -> GitState:
        changed_files = self._run_git_command("status", "--porcelain")
        return GitState(
            branch=self._run_git_command("rev-parse", "--abbrev-ref", "HEAD"),
            commit=self._run_git_command("rev-parse", "HEAD"),
            has_uncommitted_changes=None if changed_files is None else changed_files != "",
        )

    def _run_git_command(self, *arguments: str) -> str | None:
        completed_process = subprocess.run(
            ["git", *arguments],
            cwd=self.repository_directory,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed_process.returncode != 0:
            return None
        return completed_process.stdout.strip()


class RunInformationRecorder:
    RECORDED_PACKAGES: tuple[str, ...] = ("numpy", "scipy", "scikit-image", "keras", "torch")
    CLOUD_MACHINE_VARIABLES: dict[str, str] = {
        "kaggle": "KAGGLE_KERNEL_RUN_TYPE",
        "colab": "COLAB_RELEASE_TAG",
    }

    def __init__(self, experiment_directory: Path) -> None:
        self.information_path: Path = experiment_directory / "run_information.json"
        self.information: dict[str, Any] = {}

    def record_start(
        self,
        experiment_identifier: str,
        configuration_path: Path,
        configuration: ExperimentConfiguration,
        paths: RunEnvironmentPaths,
        git_state: GitState,
        start_time: datetime,
    ) -> None:
        self.information = {
            "experiment_id": experiment_identifier,
            "configuration_file_name": configuration_path.name,
            "status": "running",
            "start_time": start_time.isoformat(),
            "end_time": None,
            "seed": configuration.training.seed,
            "quick_run": configuration.training.quick_run,
            "is_reportable": git_state.is_clean_checkout and not configuration.training.quick_run,
            "machine_type": self._read_machine_type(),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "package_versions": {name: version(name) for name in self.RECORDED_PACKAGES},
            "git_branch": git_state.branch,
            "git_commit": git_state.commit,
            "git_has_uncommitted_changes": git_state.has_uncommitted_changes,
            "paths": paths.to_dictionary(),
            "upstream_experiment_ids": [
                value for name, value in configuration.upstream.items() if name.endswith("_id")
            ],
            "pretrained_weights": configuration.method_settings.get("pretrained_weights"),
        }
        self._save_information()

    def record_data_and_device(
        self,
        dataset_name: str,
        split: SequenceLevelSplit,
        device_type: str,
        gpu_name: str | None,
    ) -> None:
        self.information["dataset_names"] = [dataset_name]
        self.information["split_fingerprint"] = split.fingerprint
        self.information["device_type"] = device_type
        self.information["gpu_name"] = gpu_name
        self._save_information()

    def record_training_result(
        self,
        best_model_format: str,
        upstream_checksum_before_training: str | None,
        upstream_checksum_after_training: str | None,
    ) -> None:
        self.information["best_model_format"] = best_model_format
        self.information["upstream_weights_checksum_before_training"] = (
            upstream_checksum_before_training
        )
        self.information["upstream_weights_checksum_after_training"] = (
            upstream_checksum_after_training
        )
        self._save_information()

    @property
    def is_running_in_cloud(self) -> bool:
        return self.information["machine_type"] in self.CLOUD_MACHINE_VARIABLES

    def record_end(self, status: str, end_time: datetime) -> None:
        self.information["status"] = status
        self.information["end_time"] = end_time.isoformat()
        self._save_information()

    def _read_machine_type(self) -> str:
        for machine_type, variable_name in self.CLOUD_MACHINE_VARIABLES.items():
            if variable_name in os.environ:
                return machine_type
        return "local"

    def _save_information(self) -> None:
        self.information_path.write_text(
            json.dumps(self.information, indent=2) + "\n", encoding="utf-8"
        )
