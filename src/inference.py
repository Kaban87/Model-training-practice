from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from hardhat_detection.app_utils import draw_detections, load_predictor
from hardhat_detection.inference_rules import find_no_helmet_violations


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the best detector on a single image.")
    parser.add_argument("image")
    parser.add_argument("--checkpoint", default="models/best.pt")
    parser.add_argument("--output", default="runs/inference_result.jpg")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--engine", default="ultralytics")
    parser.add_argument("--confidence", type=float, default=0.25)
    parsed = parser.parse_args()

    image = Image.open(parsed.image)
    predictor = load_predictor(parsed.checkpoint, device=parsed.device, engine=parsed.engine)
    detections = predictor.predict(image, confidence=parsed.confidence)
    violations = find_no_helmet_violations(detections, min_score=parsed.confidence)
    rendered = draw_detections(image, detections, violations)

    output_path = Path(parsed.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(output_path)
    print(f"Detections: {len(detections)}")
    print(f"Violations: {len(violations)}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
