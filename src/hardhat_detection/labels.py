from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


CANONICAL_CLASSES = ["helmet", "no_helmet_head", "person"]


def normalize_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"[^a-z0-9а-яё]+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@dataclass(frozen=True)
class LabelInfo:
    canonical: str
    raw: str
    ignored: bool = False
    unknown: bool = False


class LabelNormalizer:
    def __init__(self, config: dict[str, Any]) -> None:
        self.class_names = list(config.get("canonical_classes") or CANONICAL_CLASSES)
        self.ignored_labels = {normalize_text(item) for item in config.get("ignored_labels", [])}
        self.alias_to_class: dict[str, str] = {}
        aliases = config.get("aliases") or {}
        for canonical, values in aliases.items():
            self.alias_to_class[normalize_text(canonical)] = canonical
            for alias in values or []:
                self.alias_to_class[normalize_text(alias)] = canonical

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LabelNormalizer":
        with Path(path).open("r", encoding="utf-8") as file:
            return cls(yaml.safe_load(file) or {})

    def normalize(self, raw_label: Any) -> LabelInfo:
        raw = str(raw_label or "").strip()
        normalized = normalize_text(raw)
        if not normalized:
            return LabelInfo(canonical="unknown_or_other", raw=raw, unknown=True)
        if normalized in self.ignored_labels:
            return LabelInfo(canonical=normalized, raw=raw, ignored=True)
        canonical = self.alias_to_class.get(normalized)
        if canonical:
            return LabelInfo(canonical=canonical, raw=raw)

        for alias, alias_class in sorted(self.alias_to_class.items(), key=lambda item: len(item[0]), reverse=True):
            if alias and alias in normalized:
                return LabelInfo(canonical=alias_class, raw=raw)

        return LabelInfo(canonical="unknown_or_other", raw=raw, unknown=True)

    def class_to_id(self) -> dict[str, int]:
        return {name: idx for idx, name in enumerate(self.class_names)}

    def id_to_class(self) -> dict[int, str]:
        return {idx: name for idx, name in enumerate(self.class_names)}
