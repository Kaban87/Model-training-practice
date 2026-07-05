from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Print saved test-set metrics for trained detectors.")
    parser.add_argument("--metrics", default="runs/metrics/comparison.csv")
    parsed = parser.parse_args()

    metrics_path = Path(parsed.metrics)
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")

    with metrics_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    rows.sort(key=lambda row: float(row.get("map50_95") or 0.0), reverse=True)
    for index, row in enumerate(rows, start=1):
        print(
            f"{index}. {row['model']}: "
            f"mAP50-95={row['map50_95']}, mAP50={row['map50']}, "
            f"precision={row['precision']}, recall={row['recall']}, fps={row['fps']}"
        )


if __name__ == "__main__":
    main()
