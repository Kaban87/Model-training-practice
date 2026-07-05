from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import append_comparison_row, benchmark_model, checkpoint_size_mb, detection_counts_at_iou
from .torch_dataset import CocoDetectionDataset, detection_collate, load_class_names
from .torchvision_models import create_torchvision_detector, detector_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train torchvision hardhat detector.")
    parser.add_argument("--data-dir", default="dataset_hardhat_detection")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--model", required=True, choices=["fasterrcnn_resnet50_fpn", "retinanet_resnet50_fpn", "fcos_resnet50_fpn"])
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--comparison-csv", default="")
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    class_names = load_class_names(args.data_dir)
    train_ds = CocoDetectionDataset(args.data_dir, "train", image_size=args.image_size, augment=True, seed=args.seed)
    val_ds = CocoDetectionDataset(args.data_dir, "val", image_size=args.image_size, augment=False, seed=args.seed)
    test_ds = CocoDetectionDataset(args.data_dir, "test", image_size=args.image_size, augment=False, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=detection_collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=detection_collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=detection_collate)

    model = create_torchvision_detector(args.model, len(class_names), pretrained_backbone=args.pretrained)
    model.to(device)
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    history_dir = output_dir / "training"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)
    best_map = -1.0
    best_path = checkpoint_dir / f"{args.model}_best.pt"
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, scaler, device, epoch, args.epochs, args.model)
        scheduler.step()
        val_metrics = evaluate_map(model, val_loader, device, args.confidence, args.model)
        row = {"epoch": epoch, "loss": loss, **val_metrics}
        history.append(row)
        print(
            f"[{args.model}] epoch {epoch:03d}/{args.epochs} "
            f"loss={loss:.4f} val_mAP50={val_metrics['map50']:.4f} val_mAP50_95={val_metrics['map50_95']:.4f}"
        )
        if val_metrics["map50_95"] > best_map:
            best_map = val_metrics["map50_95"]
            torch.save(
                {
                    "model": args.model,
                    "engine": "torchvision",
                    "class_names": class_names,
                    "image_size": args.image_size,
                    "state_dict": model.state_dict(),
                    "metrics": val_metrics,
                    "args": vars(args),
                },
                best_path,
            )

    (history_dir / f"{args.model}_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    test_metrics = evaluate_map(model, test_loader, device, args.confidence, args.model)
    speed = benchmark_model(model, test_loader, device)
    summary = {
        "model": args.model,
        "engine": "torchvision",
        **detector_summary(args.model),
        **test_metrics,
        **speed,
        "model_size_mb": checkpoint_size_mb(best_path),
        "checkpoint": str(best_path),
    }
    (output_dir / "evaluation").mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation" / f"{args.model}_test_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    comparison_csv = Path(args.comparison_csv) if args.comparison_csv else output_dir / "benchmark" / "comparison.csv"
    append_comparison_row(
        comparison_csv,
        {
            "model": args.model,
            "engine": "torchvision",
            "architecture": summary["family"],
            "map50_95": summary["map50_95"],
            "map50": summary["map50"],
            "precision": summary["precision"],
            "recall": summary["recall"],
            "false_positives": summary["false_positives"],
            "misses": summary["misses"],
            "inference_ms": summary["inference_ms"],
            "fps": summary["fps"],
            "model_size_mb": summary["model_size_mb"],
            "checkpoint": str(best_path),
            "notes": summary["strengths"],
        },
    )


def train_one_epoch(model, loader, optimizer, scaler, device: torch.device, epoch: int, epochs: int, model_name: str) -> float:
    model.train()
    losses: list[float] = []
    progress = tqdm(loader, desc=f"train {epoch}/{epochs}", leave=False)
    for images, targets in progress:
        images = [image.to(device) for image in images]
        targets = prepare_targets_for_model(targets, device, model_name)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            loss_dict = model(images, targets)
            loss = sum(value for value in loss_dict.values())
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss: {loss.item()}")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach().cpu()))
        progress.set_postfix(loss=f"{np.mean(losses[-20:]):.4f}")
    return float(np.mean(losses)) if losses else 0.0


@torch.inference_mode()
def evaluate_map(model, loader, device: torch.device, confidence: float, model_name: str) -> dict[str, Any]:
    try:
        from torchmetrics.detection.mean_ap import MeanAveragePrecision
    except ImportError as exc:
        raise RuntimeError("Install torchmetrics and pycocotools to evaluate detection mAP.") from exc

    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    all_preds: list[dict[str, torch.Tensor]] = []
    all_targets: list[dict[str, torch.Tensor]] = []
    for images, targets in tqdm(loader, desc="eval", leave=False):
        images = [image.to(device) for image in images]
        outputs = model(images)
        preds = []
        cpu_targets = []
        for output, target in zip(outputs, targets):
            keep = output["scores"].detach().cpu() >= confidence
            pred = {
                "boxes": output["boxes"].detach().cpu()[keep],
                "scores": output["scores"].detach().cpu()[keep],
                "labels": output["labels"].detach().cpu()[keep],
            }
            target_cpu = {
                "boxes": target["boxes"].detach().cpu(),
                "labels": labels_for_model(target["labels"].detach().cpu(), model_name),
            }
            preds.append(pred)
            cpu_targets.append(target_cpu)
        metric.update(preds, cpu_targets)
        all_preds.extend(preds)
        all_targets.extend(cpu_targets)
    result = metric.compute()
    counts = detection_counts_at_iou(all_preds, all_targets, iou_threshold=0.5)
    return {
        "map50_95": round(float(result["map"].cpu()), 6),
        "map50": round(float(result["map_50"].cpu()), 6),
        "precision": counts["precision"],
        "recall": counts["recall"],
        "false_positives": counts["false_positive"],
        "misses": counts["false_negative"],
    }


def prepare_targets_for_model(targets, device: torch.device, model_name: str) -> list[dict[str, Any]]:
    prepared = []
    for target in targets:
        item = {key: value.to(device) if torch.is_tensor(value) else value for key, value in target.items()}
        item["labels"] = labels_for_model(item["labels"], model_name)
        prepared.append(item)
    return prepared


def labels_for_model(labels: torch.Tensor, model_name: str) -> torch.Tensor:
    if model_uses_zero_based_labels(model_name):
        labels = labels - 1
        if labels.numel() and int(labels.min().item()) < 0:
            raise ValueError(f"{model_name} received labels below 1 in COCO annotations.")
    return labels


def model_uses_zero_based_labels(model_name: str) -> bool:
    return model_name in {"retinanet_resnet50_fpn", "fcos_resnet50_fpn"}


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(value)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
