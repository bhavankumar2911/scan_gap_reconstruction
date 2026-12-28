import json
from pathlib import Path


class UpstreamExperimentFinder:
    def __init__(self, experiments_directory: Path) -> None:
        self.experiments_directory: Path = experiments_directory

    def find_newest_passed_experiment(self, configuration_name: str) -> str:
        passed_identifiers = [
            information_path.parent.name
            for information_path in self.experiments_directory.glob("*__*/run_information.json")
            if self._has_passed(information_path, configuration_name)
        ]
        if not passed_identifiers:
            raise FileNotFoundError(
                f"No finished experiment of {configuration_name} has passed verification yet."
            )
        return max(passed_identifiers)

    @staticmethod
    def _has_passed(information_path: Path, configuration_name: str) -> bool:
        information = json.loads(information_path.read_text(encoding="utf-8"))
        report_path = information_path.with_name("verification_report.json")
        return (
            information["configuration_file_name"] == f"{configuration_name}.yaml"
            and information["status"] == "finished"
            and not information["quick_run"]
            and report_path.exists()
            and json.loads(report_path.read_text(encoding="utf-8"))["verdict"] == "PASS"
        )
