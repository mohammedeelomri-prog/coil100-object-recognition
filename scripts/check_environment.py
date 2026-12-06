"""Record Python, hardware, and dependency availability before training."""

import json
import os
import platform
import shutil
from pathlib import Path

import torch


def main():
    memory = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:")):
                key, value, *_ = line.split()
                memory[key.rstrip(":")] = int(value) * 1024
    disk = shutil.disk_usage(".")
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "memory_bytes": memory,
        "disk_free_bytes": disk.free,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
    }
    Path("reports/metrics").mkdir(parents=True, exist_ok=True)
    Path("reports/metrics/environment.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
