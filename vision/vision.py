from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any
import numpy as np


TARGET_LABELS = {"toothbrush", "scissors", "cup", "tie", "mouse"}
CONF_THRESHOLD = 0.6
DEBOUNCE_FRAMES = 3
DARK_LUMA_THRESHOLD = 50.0  # 평균 밝기(0~255) 기준 어두운 조도 판정 임계값


@dataclass
class Detection:
    label: str
    conf: float
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2) 정규화(0~1) 또는 픽셀 좌표


class VisionPipeline:
    def __init__(
        self,
        items_path: str = "items.json",
        scan_roi: tuple[float, float, float, float] = (0.15, 0.25, 0.85, 0.90),
        customer_roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.35),
        conf_threshold: float = CONF_THRESHOLD,
        debounce_frames: int = DEBOUNCE_FRAMES,
        dark_luma_threshold: float = DARK_LUMA_THRESHOLD,
        log_path: str | None = None,
    ) -> None:
        self.items_path = Path(items_path)
        self.scan_roi = scan_roi
        self.customer_roi = customer_roi
        self.conf_threshold = conf_threshold
        self.debounce_frames = debounce_frames
        self.dark_luma_threshold = dark_luma_threshold
        self.log_path = Path(log_path) if log_path else None

        self.valid_labels = self._load_target_labels()
        self._history: deque[str | None] = deque(maxlen=debounce_frames)

    def _load_target_labels(self) -> set[str]:
        if not self.items_path.exists():
            return set(TARGET_LABELS)
        data = json.loads(self.items_path.read_text(encoding="utf-8"))
        labels = {
            row["coco"]
            for row in data
            if isinstance(row, dict) and row.get("coco")
        }
        return labels or set(TARGET_LABELS)

    def _log_timing(self, func_name: str, elapsed_ms: float, extra: dict[str, Any] | None = None) -> None:
        record = {
            "ts": round(time.time(), 3),
            "func": func_name,
            "elapsed_ms": round(elapsed_ms, 3),
            **(extra or {}),
        }
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def _center_in_roi(
        bbox: tuple[float, float, float, float],
        roi: tuple[float, float, float, float],
        frame_shape: tuple[int, ...],
    ) -> bool:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5

        rx1, ry1, rx2, ry2 = roi
        # roi 값이 0~1 사이이면 정규화 좌표로 간주해 프레임 크기에 맞게 변환
        if max(rx1, ry1, rx2, ry2) <= 1.0 and len(frame_shape) >= 2:
            h, w = frame_shape[0], frame_shape[1]
            rx1, rx2 = rx1 * w, rx2 * w
            ry1, ry2 = ry1 * h, ry2 * h

        return (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2)

    def estimate_lighting(self, frame: np.ndarray | None) -> str:
        if frame is None or frame.size == 0:
            return "ok"
        if frame.ndim == 3:
            # BGR 또는 RGB 평균 휘도 근사
            mean_luma = float(np.mean(frame))
        else:
            mean_luma = float(np.mean(frame))
        return "dark" if mean_luma < self.dark_luma_threshold else "ok"

    def scan_item(
        self,
        frame: np.ndarray | None = None,
        detections: list[Detection] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        frame_shape = frame.shape if isinstance(frame, np.ndarray) else (640, 640, 3)
        lighting = self.estimate_lighting(frame)
        dets = detections or []

        candidates = [
            d
            for d in dets
            if d.label in self.valid_labels and self._center_in_roi(d.bbox, self.scan_roi, frame_shape)
        ]

        if not candidates:
            raw_label: str | None = None
            best_conf = 0.0
        else:
            best = max(candidates, key=lambda d: d.conf)
            raw_label = best.label
            best_conf = float(best.conf)

        self._history.append(raw_label)
        debounced_label = (
            raw_label
            if len(self._history) == self.debounce_frames and len(set(self._history)) == 1
            else None
        )

        reliable = (
            raw_label is not None
            and lighting == "ok"
            and best_conf >= self.conf_threshold
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._log_timing(
            "scan_item",
            elapsed_ms,
            {
                "label": raw_label,
                "debounced_label": debounced_label,
                "conf": round(best_conf, 4),
                "lighting": lighting,
                "reliable": reliable,
            },
        )

        return {
            "label": raw_label,
            "debounced_label": debounced_label,
            "conf": round(best_conf, 4),
            "lighting": lighting,
            "reliable": reliable,
            "elapsed_ms": round(elapsed_ms, 3),
        }

    def person_present(
        self,
        frame: np.ndarray | None = None,
        detections: list[Detection] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        frame_shape = frame.shape if isinstance(frame, np.ndarray) else (640, 640, 3)
        dets = detections or []

        present = any(
            d.label == "person"
            and d.conf >= self.conf_threshold
            and self._center_in_roi(d.bbox, self.customer_roi, frame_shape)
            for d in dets
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._log_timing("person_present", elapsed_ms, {"present": present})

        return {
            "present": present,
            "elapsed_ms": round(elapsed_ms, 3),
        }


if __name__ == "__main__":
    # 카메라·엔진 없이 디바운싱, 조도, 신뢰도, ROI, 처리 시간 테스트
    vp = VisionPipeline(items_path="items.json", log_path="vision/vision_timing.jsonl")
    dark_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bright_frame = np.full((480, 640, 3), 140, dtype=np.uint8)

    sample_cup = [Detection(label="cup", conf=0.88, bbox=(250, 220, 380, 360))]
    for step in range(1, 4):
        res = vp.scan_item(frame=bright_frame, detections=sample_cup)
        print(f"frame {step} (bright, cup 0.88):", res)

    low_conf_cup = [Detection(label="cup", conf=0.45, bbox=(250, 220, 380, 360))]
    print("low conf cup:", vp.scan_item(frame=bright_frame, detections=low_conf_cup))
    print("dark frame cup:", vp.scan_item(frame=dark_frame, detections=sample_cup))

    person_top = [Detection(label="person", conf=0.91, bbox=(120, 20, 480, 150))]
    print("person in top ROI:", vp.person_present(frame=bright_frame, detections=person_top))
