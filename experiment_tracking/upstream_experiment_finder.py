import json
from pathlib import Path


class UpstreamExperimentFinder:
    def __init__(self, experiments_directory: Path, split_fingerprint: str) -> None:
        self.experiments_directory: Path = experiments_directory
        self.split_fingerprint: str = split_fingerprint

    def find_newest_passed_experiment(self, configuration_name: str) -> str:
        passed_identifiers = [
            information_path.parent.name
            for information_path in self.experiments_directory.glob("*__*/run_information.json")
            if self._has_passed(information_path, configuration_name)
        ]
        if not passed_identifiers:
            raise FileNotFoundError(
                f"No finished experiment of {configuration_name} has passed verification with the current split."
            )
        return max(passed_identifiers)

    def check_that_experiment_used_current_split(self, experiment_identifier: str) -> None:
        information_path = (
            self.experiments_directory / experiment_identifier / "run_information.json"
        )
        information = json.loads(information_path.read_text(encoding="utf-8"))
        if information.get("split_fingerprint") != self.split_fingerprint:
            raise ValueError(
                f"The experiment {experiment_identifier} used a different split. Train it again."
            )

    def _has_passed(self, information_path: Path, configuration_name: str) -> bool:
        information = json.loads(information_path.read_text(encoding="utf-8"))
        report_path = information_path.with_name("verification_report.json")
        return (
            information["configuration_file_name"] == f"{configuration_name}.yaml"
            and information["status"] == "finished"
            and information.get("split_fingerprint") == self.split_fingerprint
            and not information["quick_run"]
            and report_path.exists()
            and json.loads(report_path.read_text(encoding="utf-8"))["verdict"] == "PASS"
        )
