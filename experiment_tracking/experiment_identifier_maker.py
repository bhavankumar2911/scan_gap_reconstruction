import re
from datetime import datetime

from framework.experiment_configuration_loader import (
    ExperimentConfiguration,
)


class ExperimentIdentifierMaker:
    def make_identifier(self, configuration: ExperimentConfiguration, start_time: datetime) -> str:
        timestamp = start_time.strftime("%Y-%m-%d_%H-%M-%S")
        return f"{timestamp}__{self._describe_architecture(configuration)}"

    @staticmethod
    def _describe_architecture(configuration: ExperimentConfiguration) -> str:
        description_parts = [configuration.reconstructor]
        for setting_name, value in configuration.architecture.items():
            if isinstance(value, str):
                description_parts.append(value)
            else:
                description_parts.append(f"{str(value).replace('.', 'p')}_{setting_name}")
        description = "_".join(description_parts)
        if re.fullmatch(r"[a-z0-9_]+", description) is None:
            raise ValueError(
                f"The architecture description {description} may only contain "
                "lowercase letters, digits and underscores."
            )
        return description
