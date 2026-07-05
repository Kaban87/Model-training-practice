from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .metrics import append_comparison_row, checkpoint_size_mb


ULTRALYTICS_ARCHITECTURES = {
    "yolov8n": {
        "family": "YOLOv8 one-stage anchor-free detector",
        "strengths": "Очень быстрый baseline, удобен для видео и демо-приложения.",
        "weaknesses": "Может хуже держать перекрытия и очень мелкие каски, чем более тяжелые модели.",
    },
    "rtdetr_l": {
        "family": "RT-DETR transformer detector",
        "strengths": "Transformer-подход, часто лучше обрабатывает сложный фон и взаимные перекрытия.",
        "weaknesses": "Тяжелее, медленнее и требовательнее к VRAM.",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Ultralytics hardhat detector.")
    parser.add_argument("--data-dir", default="dataset_hardhat_detection")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", required=True, help="Ultralytics model path/name, e.g. yolov8n.pt or rtdetr-l.pt")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--comparison-csv", default="")
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    try:
        from ultralytics import RTDETR, YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics to train YOLOv8/RT-DETR: pip install ultralytics") from exc

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_yaml = (Path(args.data_dir) / "data.yaml").resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing dataset yaml: {data_yaml}")

    model_cls = RTDETR if "rtdetr" in args.model.lower() else YOLO
    model = model_cls(args.model)
    device = "" if args.device == "auto" else args.device
    train_results = model.train(
        data=str(data_yaml),
        imgsz=args.image_size,
        epochs=args.epochs,
        batch=args.batch_size,
        lr0=args.learning_rate,
        weight_decay=args.weight_decay,
        workers=args.num_workers,
        device=device,
        seed=args.seed,
        pretrained=args.pretrained,
        amp=args.amp,
        project=str(output_dir / "ultralytics_runs"),
        name=args.name,
        exist_ok=True,
        plots=False,
    )

    run_dir = Path(getattr(train_results, "save_dir", output_dir / "ultralytics_runs" / args.name))
    best_path = run_dir / "weights" / "best.pt"
    if not best_path.exists():
        best_path = run_dir / "weights" / "last.pt"
    eval_model = model_cls(str(best_path)) if best_path.exists() else model
    val_results = eval_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.image_size,
        batch=args.batch_size,
        conf=args.confidence,
        iou=args.iou,
        device=device,
        workers=args.num_workers,
        project=str(output_dir / "evaluation"),
        name=f"{args.name}_test",
        exist_ok=True,
        plots=False,
    )
    speed = getattr(val_results, "speed", {}) or {}
    metrics = read_ultralytics_metrics(val_results)
    family = ULTRALYTICS_ARCHITECTURES.get(args.name, {}).get("family", "Ultralytics detector")
    strengths = ULTRALYTICS_ARCHITECTURES.get(args.name, {}).get("strengths", "")
    summary: dict[str, Any] = {
        "model": args.name,
        "engine": "ultralytics",
        "architecture": family,
        **metrics,
        "inference_ms": round(float(speed.get("inference", 0.0)), 3),
        "fps": round(1000.0 / float(speed.get("inference", 1.0)), 3) if speed.get("inference") else "",
        "model_size_mb": checkpoint_size_mb(best_path),
        "checkpoint": str(best_path),
        "notes": strengths,
    }
    (output_dir / "evaluation").mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation" / f"{args.name}_test_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    comparison_csv = Path(args.comparison_csv) if args.comparison_csv else output_dir / "benchmark" / "comparison.csv"
    append_comparison_row(comparison_csv, summary)


def read_ultralytics_metrics(result: Any) -> dict[str, Any]:
    box = getattr(result, "box", None)
    if box is None:
        return {
            "map50_95": "",
            "map50": "",
            "precision": "",
            "recall": "",
            "false_positives": "",
            "misses": "",
        }
    return {
        "map50_95": round(float(getattr(box, "map", 0.0)), 6),
        "map50": round(float(getattr(box, "map50", 0.0)), 6),
        "precision": round(float(getattr(box, "mp", 0.0)), 6),
        "recall": round(float(getattr(box, "mr", 0.0)), 6),
        "false_positives": "",
        "misses": "",
    }


if __name__ == "__main__":
    main()
