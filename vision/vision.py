from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Optional
import cv2
import numpy as np


TARGET_LABELS = {"toothbrush", "scissors", "cup", "tie", "mouse"}
CONF_THRESHOLD = 0.6
DEBOUNCE_FRAMES = 3
DARK_LIGHT_THRESHOLD = 150  # CdS(0~1023) 기준 어두운 조도 임계값 (현장 조도에 맞게 조정)


@dataclass
class Detection:
    label: str
    conf: float
    bbox: tuple[float, float, float, float]


class VisionPipeline:
    def __init__(
        self,
        items_path: str = "items.json",
        scan_roi: tuple[float, float, float, float] = (0.15, 0.25, 0.85, 0.90),
        customer_roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.35),
        conf_threshold: float = CONF_THRESHOLD,
        debounce_frames: int = DEBOUNCE_FRAMES,
        dark_light_threshold: int = DARK_LIGHT_THRESHOLD,
        log_path: str | None = None,
    ) -> None:
        self.items_path = Path(items_path)
        self.scan_roi = scan_roi
        self.customer_roi = customer_roi
        self.conf_threshold = conf_threshold
        self.debounce_frames = debounce_frames
        self.dark_light_threshold = dark_light_threshold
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

    def _log_timing(self, func_name: str, ms: float, extra: dict[str, Any] | None = None) -> None:
        record = {
            "ts": round(time.time(), 3),
            "func": func_name,
            "ms": round(ms, 3),
            **(extra or {}),
        }
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def _center_in_roi(
        box: tuple[float, float, float, float],
        roi: tuple[float, float, float, float],
        frame_shape: tuple[int, ...] = (640, 640, 3),
    ) -> bool:
        x1, y1, x2, y2 = box
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        rx1, ry1, rx2, ry2 = roi
        min_x = min(rx1, rx2)
        max_x = max(rx1, rx2)
        min_y = min(ry1, ry2)
        max_y = max(ry1, ry2)

        # ROI 값이 0~1 범위이면 픽셀 좌표(cx, cy)도 정규화해서 비교
        h = float(frame_shape[0]) if len(frame_shape) >= 1 and frame_shape[0] else 640.0
        w = float(frame_shape[1]) if len(frame_shape) >= 2 and frame_shape[1] else 640.0
        if max(abs(rx1), abs(ry1), abs(rx2), abs(ry2)) <= 1.0 and max(cx, cy) > 1.0:
            cx /= w
            cy /= h

        return (min_x <= cx <= max_x) and (min_y <= cy <= max_y)

    def classify_lighting(self, light: int | float) -> str:
        return "dark" if float(light) < self.dark_light_threshold else "ok"

    def scan_item(
        self,
        light: int | float = 500,
        frame: np.ndarray | None = None,
        detections: list[Detection] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        frame_shape = frame.shape if isinstance(frame, np.ndarray) else (640, 640, 3)
        lighting = self.classify_lighting(light)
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

        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        out_label = debounced_label if debounced_label is not None else raw_label

        self._log_timing(
            "scan_item",
            ms,
            {
                "label": out_label,
                "conf": round(best_conf, 4),
                "lighting": lighting,
                "reliable": reliable,
            },
        )

        return {
            "label": out_label,
            "conf": round(best_conf, 4),
            "lighting": lighting,
            "reliable": reliable,
            "ms": ms,
        }

    def person_present(
        self,
        frame: np.ndarray | None = None,
        detections: list[Detection] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        frame_shape = frame.shape if isinstance(frame, np.ndarray) else (640, 640, 3)
        dets = detections or []

        matched = [
            d
            for d in dets
            if d.label == "person"
            and d.conf >= self.conf_threshold
            and self._center_in_roi(d.bbox, self.customer_roi, frame_shape)
        ]
        person_flag = len(matched) > 0
        best_conf = max((float(d.conf) for d in matched), default=0.0)
        ms = round((time.perf_counter() - t0) * 1000.0, 3)

        self._log_timing("person_present", ms, {"person": person_flag, "conf": round(best_conf, 4)})

        return {
            "person": person_flag,
            "conf": round(best_conf, 4),
            "ms": ms,
        }


class MartVisionClient:
    """
    mart_agent.py / bridge.py 에서 호출하는 단발 조회용 객체.
    항상 최신 프레임을 가져오기 위해 버퍼를 비우고, 동시 호출에 대비해 Lock으로 보호합니다.
    """

    def __init__(
        self,
        pipeline: VisionPipeline,
        detect_fn: Callable[[np.ndarray], list[Detection]],
        camera_source: int | str = 0,
        auto_open: bool = True,
        flush_grabs: int = 3,
    ) -> None:
        self.pipeline = pipeline
        self.detect_fn = detect_fn
        self.camera_source = camera_source
        self.auto_open = auto_open
        self.flush_grabs = max(0, int(flush_grabs))
        self.cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.RLock()

    def open(self) -> bool:
        with self._lock:
            if self.cap is not None and self.cap.isOpened():
                return True
            src = (
                int(self.camera_source)
                if isinstance(self.camera_source, str) and self.camera_source.isdigit()
                else self.camera_source
            )
            cap = cv2.VideoCapture(src)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                self.cap = None
                return False

            # 버퍼를 1로 줄여 오래된 프레임 적체 방지 (백엔드에 따라 무시될 수 있으므로 grab 플러시 병행)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap = cap
            return True

    def close(self) -> None:
        with self._lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def _read_latest_frame(self) -> np.ndarray:
        if self.cap is None or not self.cap.isOpened():
            if not self.auto_open or not self.open():
                raise RuntimeError(f"카메라를 열 수 없습니다: {self.camera_source}")
        assert self.cap is not None

        # 쌓여 있을 수 있는 이전 프레임 버리기
        for _ in range(self.flush_grabs):
            self.cap.grab()

        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError("카메라에서 최신 프레임을 읽지 못했습니다.")
        return frame

    def scan_item(self, light: int | float = 500) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            frame = self._read_latest_frame()
            detections = self.detect_fn(frame)
            res = self.pipeline.scan_item(light=light, frame=frame, detections=detections)
        res["ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return res

    def person_present(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            frame = self._read_latest_frame()
            detections = self.detect_fn(frame)
            res = self.pipeline.person_present(frame=frame, detections=detections)
        res["ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return res
