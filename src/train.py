from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one of the configured detector training entry points.")
    parser.add_argument("--engine", choices=["ultralytics", "torchvision"], required=True)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    parsed = parser.parse_args()

    module = "hardhat_detection.train_ultralytics" if parsed.engine == "ultralytics" else "hardhat_detection.train_torchvision"
    project_dir = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-m", module, *parsed.args]
    subprocess.run(command, cwd=project_dir, check=True)


if __name__ == "__main__":
    main()
