import subprocess

from keras import ops


class ComputeDeviceReader:
    def read_device_type(self) -> str:
        return str(ops.zeros(1).device).split(":")[0]

    def read_gpu_name(self) -> str | None:
        if self.read_device_type() != "cuda":
            return None
        completed_process = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        return completed_process.stdout.strip()
