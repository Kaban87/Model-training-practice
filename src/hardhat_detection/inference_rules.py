from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]


@dataclass
class Violation:
    reason: str
    score: float
    box: tuple[float, float, float, float]
    head_box: tuple[float, float, float, float]
    matched_person: bool


def find_no_helmet_violations(detections: list[Detection], min_score: float = 0.25) -> list[Violation]:
    heads = [det for det in detections if det.label == "no_helmet_head" and det.score >= min_score]
    people = [det for det in detections if det.label == "person" and det.score >= min_score]
    violations: list[Violation] = []
    for head in heads:
        person = best_person_for_head(head, people)
        if person is not None:
            box = person.box
            score = min(head.score, person.score)
            matched = True
        else:
            box = head.box
            score = head.score
            matched = False
        violations.append(
            Violation(
                reason="worker_without_helmet",
                score=score,
                box=box,
                head_box=head.box,
                matched_person=matched,
            )
        )
    return violations


def best_person_for_head(head: Detection, people: list[Detection]) -> Detection | None:
    candidates: list[tuple[float, Detection]] = []
    for person in people:
        if contains_center(person.box, head.box):
            candidates.append((box_area(person.box), person))
        elif box_iou(person.box, head.box) > 0.01:
            candidates.append((box_area(person.box), person))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def contains_center(outer: tuple[float, float, float, float], inner: tuple[float, float, float, float]) -> bool:
    x1, y1, x2, y2 = outer
    ix1, iy1, ix2, iy2 = inner
    cx = (ix1 + ix2) / 2.0
    cy = (iy1 + iy2) / 2.0
    return x1 <= cx <= x2 and y1 <= cy <= y2


def box_area(box: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def detections_to_rows(detections: list[Detection]) -> list[dict[str, Any]]:
    return [
        {
            "label": detection.label,
            "score": round(detection.score, 4),
            "x1": round(detection.box[0], 1),
            "y1": round(detection.box[1], 1),
            "x2": round(detection.box[2], 1),
            "y2": round(detection.box[3], 1),
        }
        for detection in detections
    ]

