from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import functional as F


class CocoDetectionDataset(Dataset):
    def __init__(
        self,
        dataset_dir: str | Path,
        split: str,
        image_size: int = 640,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.split = split
        self.image_dir = self.dataset_dir / "images" / split
        self.image_size = int(image_size)
        self.augment = augment
        self.rng = random.Random(seed)
        payload = json.loads((self.dataset_dir / "annotations" / f"{split}.json").read_text(encoding="utf-8"))
        self.images = payload["images"]
        self.categories = payload["categories"]
        self.annotations_by_image: dict[int, list[dict[str, Any]]] = {}
        for ann in payload["annotations"]:
            self.annotations_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image_info = self.images[index]
        image_path = self.image_dir / image_info["file_name"]
        image = ImageOps.exif_transpose(Image.open(image_path).convert("RGB"))
        original_width, original_height = image.size
        boxes: list[list[float]] = []
        labels: list[int] = []
        areas: list[float] = []
        iscrowd: list[int] = []
        for ann in self.annotations_by_image.get(int(image_info["id"]), []):
            x, y, width, height = [float(value) for value in ann["bbox"]]
            if width <= 1 or height <= 1:
                continue
            boxes.append([x, y, x + width, y + height])
            labels.append(int(ann["category_id"]))
            areas.append(float(ann.get("area", width * height)))
            iscrowd.append(int(ann.get("iscrowd", 0)))

        if self.image_size > 0:
            image, boxes = resize_image_and_boxes(image, boxes, self.image_size)

        if self.augment and boxes and self.rng.random() < 0.5:
            image, boxes = horizontal_flip(image, boxes)

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([int(image_info["id"])], dtype=torch.int64),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.as_tensor(iscrowd, dtype=torch.int64),
            "original_size": torch.tensor([original_height, original_width], dtype=torch.int64),
        }
        return F.to_tensor(image), target


def resize_image_and_boxes(
    image: Image.Image,
    boxes: list[list[float]],
    image_size: int,
) -> tuple[Image.Image, list[list[float]]]:
    old_width, old_height = image.size
    image = image.resize((image_size, image_size), Image.BILINEAR)
    scale_x = image_size / old_width
    scale_y = image_size / old_height
    scaled_boxes = [[x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y] for x1, y1, x2, y2 in boxes]
    return image, scaled_boxes


def horizontal_flip(image: Image.Image, boxes: list[list[float]]) -> tuple[Image.Image, list[list[float]]]:
    width, _ = image.size
    image = ImageOps.mirror(image)
    flipped = [[width - x2, y1, width - x1, y2] for x1, y1, x2, y2 in boxes]
    return image, flipped


def detection_collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def load_class_names(dataset_dir: str | Path) -> list[str]:
    payload = json.loads((Path(dataset_dir) / "labels.json").read_text(encoding="utf-8"))
    return list(payload["names"])

