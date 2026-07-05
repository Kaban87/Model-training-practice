from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DetectorInfo:
    name: str
    family: str
    strengths: str
    weaknesses: str


DETECTORS: dict[str, DetectorInfo] = {
    "fasterrcnn_resnet50_fpn": DetectorInfo(
        name="fasterrcnn_resnet50_fpn",
        family="Two-stage Faster R-CNN + FPN",
        strengths="Хорошая локализация объектов и устойчивый baseline для небольших датасетов.",
        weaknesses="Медленнее one-stage моделей, тяжелее для видео в реальном времени.",
    ),
    "retinanet_resnet50_fpn": DetectorInfo(
        name="retinanet_resnet50_fpn",
        family="One-stage RetinaNet + focal loss",
        strengths="Focal loss помогает при дисбалансе классов helmet/no_helmet/person.",
        weaknesses="Может давать больше ложных боксов на сложном фоне без аккуратного threshold tuning.",
    ),
    "fcos_resnet50_fpn": DetectorInfo(
        name="fcos_resnet50_fpn",
        family="Anchor-free FCOS + FPN",
        strengths="Не зависит от anchor-настроек, полезен для разных масштабов голов и людей.",
        weaknesses="Может требовать больше эпох и тонкой настройки confidence/NMS.",
    ),
}


def create_torchvision_detector(model_name: str, num_labels: int, pretrained_backbone: bool = True):
    from torchvision.models import ResNet50_Weights
    from torchvision.models.detection import (
        FCOS_ResNet50_FPN_Weights,
        FasterRCNN_ResNet50_FPN_Weights,
        RetinaNet_ResNet50_FPN_Weights,
        fasterrcnn_resnet50_fpn,
        fcos_resnet50_fpn,
        retinanet_resnet50_fpn,
    )

    model_name = model_name.lower()
    backbone_weights = ResNet50_Weights.DEFAULT if pretrained_backbone else None
    if model_name == "fasterrcnn_resnet50_fpn":
        return fasterrcnn_resnet50_fpn(
            weights=None,
            weights_backbone=backbone_weights,
            num_classes=num_labels + 1,
        )
    if model_name == "retinanet_resnet50_fpn":
        return retinanet_resnet50_fpn(
            weights=None,
            weights_backbone=backbone_weights,
            num_classes=num_labels,
        )
    if model_name == "fcos_resnet50_fpn":
        return fcos_resnet50_fpn(
            weights=None,
            weights_backbone=backbone_weights,
            num_classes=num_labels,
        )
    raise ValueError(f"Unsupported torchvision detector: {model_name}")


def detector_summary(model_name: str) -> dict[str, str]:
    info = DETECTORS.get(model_name)
    if info is None:
        return {"name": model_name, "family": "unknown", "strengths": "", "weaknesses": ""}
    return {
        "name": info.name,
        "family": info.family,
        "strengths": info.strengths,
        "weaknesses": info.weaknesses,
    }

