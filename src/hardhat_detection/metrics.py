from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import torch


def append_comparison_row(path: str | Path, row: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "engine",
        "architecture",
        "map50_95",
        "map50",
        "precision",
        "recall",
        "false_positives",
        "misses",
        "inference_ms",
        "fps",
        "model_size_mb",
        "checkpoint",
        "notes",
    ]
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def checkpoint_size_mb(path: str | Path) -> float:
    path = Path(path)
    if not path.exists():
        return 0.0
    return round(path.stat().st_size / (1024 * 1024), 3)


@torch.inference_mode()
def benchmark_model(model, loader, device: torch.device, warmup_batches: int = 2, measure_batches: int = 10) -> dict[str, float]:
    model.eval()
    elapsed = 0.0
    images_seen = 0
    for batch_index, (images, _) in enumerate(loader):
        images = [image.to(device) for image in images]
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
        end = time.perf_counter()
        if batch_index >= warmup_batches:
            elapsed += end - start
            images_seen += len(images)
        if batch_index >= warmup_batches + measure_batches - 1:
            break
    if images_seen == 0 or elapsed <= 0:
        return {"inference_ms": 0.0, "fps": 0.0}
    return {"inference_ms": round(elapsed * 1000.0 / images_seen, 3), "fps": round(images_seen / elapsed, 3)}


def detection_counts_at_iou(
    preds: list[dict[str, torch.Tensor]],
    targets: list[dict[str, torch.Tensor]],
    iou_threshold: float = 0.5,
) -> dict[str, int | float]:
    true_positive = 0
    false_positive = 0
    false_negative = 0
    for pred, target in zip(preds, targets):
        pred_boxes = pred["boxes"]
        pred_labels = pred["labels"]
        pred_scores = pred.get("scores", torch.ones(len(pred_boxes)))
        target_boxes = target["boxes"]
        target_labels = target["labels"]
        matched_targets: set[int] = set()
        order = torch.argsort(pred_scores, descending=True)
        for pred_index in order.tolist():
            label = pred_labels[pred_index]
            candidates = [
                target_index
                for target_index, target_label in enumerate(target_labels.tolist())
                if target_label == int(label) and target_index not in matched_targets
            ]
            best_target = -1
            best_iou = 0.0
            for target_index in candidates:
                value = box_iou_single(pred_boxes[pred_index], target_boxes[target_index])
                if value > best_iou:
                    best_iou = value
                    best_target = target_index
            if best_target >= 0 and best_iou >= iou_threshold:
                true_positive += 1
                matched_targets.add(best_target)
            else:
                false_positive += 1
        false_negative += max(0, len(target_boxes) - len(matched_targets))
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
    }


def box_iou_single(a: torch.Tensor, b: torch.Tensor) -> float:
    ax1, ay1, ax2, ay2 = [float(value) for value in a]
    bx1, by1, bx2, by2 = [float(value) for value in b]
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return intersection / union
