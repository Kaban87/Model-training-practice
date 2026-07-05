from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.transforms import functional as F

from .inference_rules import Detection, Violation, find_no_helmet_violations
from .torchvision_models import create_torchvision_detector


COLORS = {
    "helmet": (35, 190, 90),
    "no_helmet_head": (235, 65, 65),
    "person": (75, 140, 235),
    "violation": (255, 40, 40),
}


class TorchvisionPredictor:
    def __init__(self, checkpoint_path: str | Path, device: str = "auto") -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = resolve_device(device)
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.model_name = checkpoint["model"]
        self.class_names = checkpoint["class_names"]
        self.image_size = int(checkpoint.get("image_size", 640))
        self.model = create_torchvision_detector(self.model_name, len(self.class_names), pretrained_backbone=False)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image, confidence: float = 0.25) -> list[Detection]:
        image = ImageOps.exif_transpose(image.convert("RGB"))
        original_width, original_height = image.size
        resized = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        tensor = F.to_tensor(resized).to(self.device)
        output = self.model([tensor])[0]
        detections: list[Detection] = []
        scale_x = original_width / self.image_size
        scale_y = original_height / self.image_size
        for box, label, score in zip(output["boxes"], output["labels"], output["scores"]):
            value = float(score.detach().cpu())
            if value < confidence:
                continue
            class_index = torchvision_label_to_class_index(self.model_name, int(label.detach().cpu()))
            if class_index < 0 or class_index >= len(self.class_names):
                continue
            x1, y1, x2, y2 = [float(item) for item in box.detach().cpu()]
            detections.append(
                Detection(
                    label=self.class_names[class_index],
                    score=value,
                    box=(x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y),
                )
            )
        return detections


def torchvision_label_to_class_index(model_name: str, label: int) -> int:
    if model_name in {"retinanet_resnet50_fpn", "fcos_resnet50_fpn"}:
        return label
    return label - 1


class UltralyticsPredictor:
    def __init__(self, checkpoint_path: str | Path, device: str = "auto") -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install ultralytics to run this checkpoint.") from exc
        self.checkpoint_path = Path(checkpoint_path)
        self.device = None if device == "auto" else device
        self.model = YOLO(str(self.checkpoint_path))
        self.class_names = [self.model.names[index] for index in sorted(self.model.names, key=lambda item: int(item))]

    def predict(self, image: Image.Image, confidence: float = 0.25) -> list[Detection]:
        results = self.model.predict(image.convert("RGB"), conf=confidence, device=self.device, verbose=False)
        detections: list[Detection] = []
        if not results:
            return detections
        boxes = results[0].boxes
        for box in boxes:
            class_id = int(box.cls[0])
            score = float(box.conf[0])
            x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
            detections.append(Detection(label=self.class_names[class_id], score=score, box=(x1, y1, x2, y2)))
        return detections


def load_predictor(checkpoint_path: str | Path, device: str = "auto", engine: str = "auto"):
    checkpoint_path = Path(checkpoint_path)
    if engine == "torchvision":
        return TorchvisionPredictor(checkpoint_path, device)
    if engine == "ultralytics":
        return UltralyticsPredictor(checkpoint_path, device)
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(checkpoint, dict) and checkpoint.get("engine") == "torchvision":
            return TorchvisionPredictor(checkpoint_path, device)
    except Exception:
        pass
    return UltralyticsPredictor(checkpoint_path, device)


def draw_detections(
    image: Image.Image,
    detections: list[Detection],
    violations: list[Violation],
) -> Image.Image:
    output = ImageOps.exif_transpose(image.convert("RGB")).copy()
    draw = ImageDraw.Draw(output)
    for detection in detections:
        color = COLORS.get(detection.label, (240, 200, 70))
        draw.rectangle(detection.box, outline=color, width=3)
        draw.text((detection.box[0] + 4, max(0, detection.box[1] - 16)), f"{detection.label} {detection.score:.2f}", fill=color)
    for violation in violations:
        draw.rectangle(violation.box, outline=COLORS["violation"], width=5)
        draw.text((violation.box[0] + 4, violation.box[1] + 4), "NO HELMET", fill=COLORS["violation"])
    return output


def append_history(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def find_checkpoints(root: str | Path = ".") -> list[Path]:
    root = Path(root)
    candidates = [
        *root.glob("models/best.pt"),
        *root.glob("models/checkpoints/*.pt"),
        *root.glob("artifacts/best_model/*.pt"),
        *root.glob("artifacts/checkpoints/*.pt"),
        *root.glob("artifacts/ultralytics_runs/*/weights/best.pt"),
    ]
    return sorted({path.resolve() for path in candidates if path.exists()})


def find_best_engine(project_root: str | Path = ".") -> str:
    project_root = Path(project_root)
    metadata_path = project_root / "models" / "best_model_metadata.json"
    if not metadata_path.exists():
        metadata_path = project_root / "artifacts" / "best_model" / "best_model_metadata.json"
    if not metadata_path.exists():
        return "auto"
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        return payload.get("best", {}).get("engine", "auto")
    except Exception:
        return "auto"


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(value)
