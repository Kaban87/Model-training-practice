from __future__ import annotations

import sys
import time
from pathlib import Path

from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

import streamlit as st

from hardhat_detection.app_utils import append_history, draw_detections, find_best_engine, find_checkpoints, load_predictor
from hardhat_detection.inference_rules import detections_to_rows, find_no_helmet_violations


def checkpoint_label(path: str | Path) -> str:
    path = Path(path)
    try:
        relative = path.relative_to(PROJECT_DIR)
    except ValueError:
        relative = Path(path.name)

    if relative.as_posix() in {"models/best.pt", "artifacts/best_model/best.pt"}:
        return "Лучшая модель - RT-DETR-L"
    parts = relative.parts
    if len(parts) >= 4 and parts[:2] == ("artifacts", "ultralytics_runs"):
        return f"{parts[2]} - best.pt"
    if path.name.endswith("_best.pt"):
        return path.name.replace("_best.pt", "")
    return path.name


st.set_page_config(page_title="Контроль касок", layout="wide")
st.title("Контроль наличия каски на строительной площадке")

checkpoints = find_checkpoints(PROJECT_DIR)
with st.sidebar:
    st.header("Модель")
    checkpoint_path = (
        st.selectbox("Чекпойнт", checkpoints, index=0, format_func=checkpoint_label)
        if checkpoints
        else ""
    )
    engine = st.selectbox("Engine", ["auto", "ultralytics", "torchvision"], index=0)
    if engine == "auto":
        engine = find_best_engine(PROJECT_DIR)
    device = st.selectbox("Устройство", ["auto", "cuda", "cpu"], index=0)
    confidence = st.slider("Порог уверенности", 0.05, 0.95, 0.25, 0.05)

uploaded = st.file_uploader("Фото или кадр стройплощадки", type=["jpg", "jpeg", "png", "bmp", "webp"])
st.warning(
    "Ограничения: модель не является официальной системой охраны труда; ошибки возможны при сильных перекрытиях, "
    "мелких людях, необычных ракурсах, сложном фоне, бликах и доменных отличиях от обучающего датасета."
)

if not checkpoint_path:
    st.error("Чекпойнт модели не найден. Сначала обучите модель или укажите путь к .pt.")
elif uploaded is None:
    st.info("Загрузите изображение, чтобы получить результат.")
else:
    image = Image.open(uploaded)
    with st.spinner("Выполняю детекцию..."):
        start = time.perf_counter()
        predictor = load_predictor(checkpoint_path, device=device, engine=engine)
        detections = predictor.predict(image, confidence=confidence)
        violations = find_no_helmet_violations(detections, min_score=confidence)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        rendered = draw_detections(image, detections, violations)

    left, right = st.columns([1.25, 1.0])
    with left:
        st.image(rendered, caption="Результат детекции", width="stretch")
    with right:
        st.metric("Нарушений без каски", len(violations))
        st.metric("Всего детекций", len(detections))
        st.metric("Время обработки, мс", f"{elapsed_ms:.1f}")
        if violations:
            st.error("Найдены люди/головы без каски. Случай сохранен в историю.")
        else:
            st.success("Нарушений по выбранному порогу не найдено.")
        st.dataframe(detections_to_rows(detections), width="stretch")

    history_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "file_name": uploaded.name,
        "checkpoint": checkpoint_label(checkpoint_path),
        "engine": engine,
        "confidence": confidence,
        "detections": detections_to_rows(detections),
        "violations": [
            {
                "reason": violation.reason,
                "score": round(violation.score, 4),
                "box": [round(value, 1) for value in violation.box],
                "matched_person": violation.matched_person,
            }
            for violation in violations
        ],
        "elapsed_ms": round(elapsed_ms, 2),
    }
    append_history(PROJECT_DIR / "runs" / "history" / "violations.jsonl", history_payload)
