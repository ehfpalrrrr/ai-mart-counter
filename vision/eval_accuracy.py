import argparse
import json
from pathlib import Path
import time
from typing import Any
import cv2
import numpy as np

from vision.vision import Detection, VisionPipeline


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VALID_LABELS = {"toothbrush", "scissors", "cup", "tie", "mouse"}


def load_test_samples(test_dir: Path, labels_json: Path | None) -> list[tuple[Path, str | None]]:
    """
    지원 방식:
    1) --labels-json 지정 시: {"img1.jpg": "cup", "img2.jpg": null, ...}
    2) 폴더 구조 방식: test_dir/cup/*.jpg, test_dir/none/*.jpg (none -> None)
    """
    if labels_json and labels_json.exists():
        mapping = json.loads(labels_json.read_text(encoding="utf-8"))
        samples: list[tuple[Path, str | None]] = []
        for rel_path, gt in mapping.items():
            img_path = test_dir / rel_path
            if img_path.exists():
                norm_gt = gt if gt in VALID_LABELS else None
                samples.append((img_path, norm_gt))
        return samples

    samples = []
    for p in sorted(test_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        parent_name = p.parent.name.lower()
        gt = parent_name if parent_name in VALID_LABELS else None
        samples.append((p, gt))
    return samples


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


def evaluate_model(
    model_path: Path,
    samples: list[tuple[Path, str | None]],
    imgsz: int,
    conf_thres: float,
    light: int,
    items_path: str,
) -> dict[str, Any]:
    from ultralytics import YOLO

    model = YOLO(str(model_path), task="detect")
    pipeline = VisionPipeline(items_path=items_path, debounce_frames=1)

    total = len(samples)
    correct = 0
    reliable_correct = 0
    false_positives = 0
    latencies_ms: list[float] = []

    for img_path, gt_label in samples:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        t0 = time.perf_counter()
        preds = model.predict(frame, imgsz=imgsz, conf=conf_thres, verbose=False)
        dets = extract_detections(preds[0] if preds else None)
        res = pipeline.scan_item(light=light, frame=frame, detections=dets)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        pred_label = res["label"]
        if pred_label == gt_label:
            correct += 1
            if gt_label is None or res["reliable"]:
                reliable_correct += 1
        elif gt_label is None and pred_label is not None:
            false_positives += 1

    acc = (correct / total * 100.0) if total > 0 else 0.0
    rel_acc = (reliable_correct / total * 100.0) if total > 0 else 0.0
    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0

    return {
        "model": model_path.name,
        "total": total,
        "correct": correct,
        "accuracy_pct": round(acc, 2),
        "reliable_acc_pct": round(rel_acc, 2),
        "false_positives": false_positives,
        "mean_ms": round(mean_ms, 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FP32 / FP16 / INT8 accuracy on test images")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "vision/engines/yolo11n_fp32.engine",
            "vision/engines/yolo11n_fp16.engine",
            "vision/engines/yolo11n_int8.engine",
        ],
        help="비교할 모델(.engine, .onnx, .pt) 경로 목록",
    )
    parser.add_argument("--test-dir", type=str, default="vision/test_images", help="테스트 이미지 폴더")
    parser.add_argument("--labels-json", type=str, default="", help="선택: 파일명-정답 매핑 JSON 경로")
    parser.add_argument("--items-path", type=str, default="items.json")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--light", type=int, default=600)
    parser.add_argument("--out-json", type=str, default="vision/eval_accuracy_results.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    test_dir = Path(args.test_dir)
    labels_json = Path(args.labels_json) if args.labels_json else None

    samples = load_test_samples(test_dir, labels_json)
    if not samples:
        raise FileNotFoundError(f"테스트 이미지를 찾지 못했습니다: {test_dir}")

    results = []
    for m in args.models:
        m_path = Path(m)
        if not m_path.exists():
            print(f"[SKIP] 모델 파일 없음: {m_path}")
            continue
        summary = evaluate_model(
            model_path=m_path,
            samples=samples,
            imgsz=args.imgsz,
            conf_thres=args.conf,
            light=args.light,
            items_path=args.items_path,
        )
        results.append(summary)
        print(
            f"[{summary['model']}] acc={summary['accuracy_pct']}% "
            f"({summary['correct']}/{summary['total']}) | "
            f"reliable_acc={summary['reliable_acc_pct']}% | "
            f"FP={summary['false_positives']} | mean={summary['mean_ms']} ms"
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] 결과 저장: {out_path}")


if __name__ == "__main__":
    main()
