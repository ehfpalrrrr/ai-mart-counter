import argparse
from pathlib import Path
import time
from typing import Any
import cv2
import numpy as np

from vision.vision import Detection, MartVisionClient, VisionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Camera capture + TensorRT/YOLO inference + VisionPipeline")
    parser.add_argument("--model", type=str, default="", help=".engine, .onnx, 또는 .pt 경로")
    parser.add_argument("--source", type=str, default="0", help="카메라 인덱스(예: 0) 또는 영상/이미지 경로")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25, help="검출기 최소 conf 필터")
    parser.add_argument("--light", type=int, default=600, help="임시 CdS 조도 값(0~1023)")
    parser.add_argument("--items-path", type=str, default="items.json")
    parser.add_argument("--log-path", type=str, default="vision/vision_timing.jsonl")
    parser.add_argument("--max-frames", type=int, default=0, help="0이면 무제한, 양수면 지정 프레임 후 종료")
    parser.add_argument("--mock", action="store_true", help="모델/카메라 없이 더미 프레임으로 파이프라인만 확인")
    return parser.parse_args()


def extract_detections(result: Any) -> list[Detection]:
    dets: list[Detection] = []
    if result is None or getattr(result, "boxes", None) is None:
        return dets

    names = result.names or {}
    boxes = result.boxes
    xyxy_list = boxes.xyxy.cpu().numpy()
    conf_list = boxes.conf.cpu().numpy()
    cls_list = boxes.cls.cpu().numpy()

    for xyxy, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
        idx = int(cls_id)
        label = names.get(idx, str(idx)) if isinstance(names, dict) else str(idx)
        x1, y1, x2, y2 = [float(v) for v in xyxy]
        dets.append(Detection(label=label, conf=float(conf), bbox=(x1, y1, x2, y2)))

    return dets


def open_source(source_str: str):
    if source_str.isdigit():
        cap = cv2.VideoCapture(int(source_str))
        if not cap.isOpened():
            raise RuntimeError(f"카메라를 열 수 없습니다: index={source_str}")
        return ("video", cap)

    path = Path(source_str)
    if not path.exists():
        raise FileNotFoundError(f"입력 경로를 찾을 수 없습니다: {path}")

    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"이미지를 읽을 수 없습니다: {path}")
        return ("image", img)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {path}")
    return ("video", cap)


def main() -> None:
    args = parse_args()
    pipeline = VisionPipeline(
        items_path=args.items_path,
        log_path=args.log_path,
    )

    model = None
    if not args.mock:
        if not args.model:
            raise ValueError("--mock을 쓰지 않는다면 --model 경로를 지정해야 합니다.")
        model_file = Path(args.model)
        if not model_file.exists():
            raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {model_file}")
        from ultralytics import YOLO
        model = YOLO(str(model_file), task="detect")

    mode = "mock"
    handle = None
    if not args.mock:
        mode, handle = open_source(args.source)

    frame_idx = 0
    try:
        while True:
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            if args.mock:
                frame = np.full((480, 640, 3), 150, dtype=np.uint8)
                detections = [Detection(label="cup", conf=0.85, bbox=(250.0, 220.0, 380.0, 360.0))]
            elif mode == "image":
                frame = handle.copy()
                preds = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)
                detections = extract_detections(preds[0] if preds else None)
            else:
                ok, frame = handle.read()
                if not ok or frame is None:
                    break
                preds = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)
                detections = extract_detections(preds[0] if preds else None)

            frame_idx += 1
            scan_res = pipeline.scan_item(light=args.light, frame=frame, detections=detections)
            person_res = pipeline.person_present(frame=frame, detections=detections)

            print(
                f"[frame={frame_idx}] scan={scan_res} | person={person_res}"
            )

            if mode == "image":
                break
            time.sleep(0.01)
    finally:
        if mode == "video" and handle is not None:
            handle.release()


if __name__ == "__main__":
    main()

