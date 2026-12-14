import json
import time
from pathlib import Path

import cv2
import numpy as np

from llm.mart_agent import TrtYolo, letterbox, yolo_postprocess
from vision.vision import VisionPipeline
from vision.eval_accuracy import load_test_samples

samples = load_test_samples(Path("vision/test_images"), None)
results = []

print(f"Total test images: {len(samples)}")

for precision in ["fp32", "fp16", "int8"]:
    path = f"vision/engines/yolo11n_{precision}.engine"

    print(f"\n===== {precision.upper()} =====")

    model = TrtYolo(path)
    pipeline = VisionPipeline(
        items_path="items.json",
        debounce_frames=1
    )

    correct = 0
    reliable_correct = 0
    latencies = []
    details = []

    try:
        # GPU warm-up
        dummy = np.zeros(
            (1, 3, model.imgsz, model.imgsz),
            dtype=np.float32
        )

        for _ in range(10):
            model.infer(dummy)

        for img_path, gt in samples:
            frame = cv2.imread(str(img_path))

            if frame is None:
                raise RuntimeError(f"Cannot read: {img_path}")

            t0 = time.perf_counter()

            blob, r, px, py = letterbox(frame, model.imgsz)
            out = model.infer(blob)

            dets = yolo_postprocess(
                out, r, px, py, frame.shape,
                conf_th=0.25, iou_th=0.5
            )

            res = pipeline.scan_item(
                light=600,
                frame=frame,
                detections=dets
            )

            ms = (time.perf_counter() - t0) * 1000
            latencies.append(ms)

            pred = res["label"]
            ok = pred == gt

            correct += int(ok)
            reliable_correct += int(ok and res["reliable"])

            print(
                f"GT={gt} | Pred={pred} | "
                f"Conf={res['conf']:.3f} | "
                f"{'OK' if ok else 'FAIL'} | "
                f"{ms:.2f} ms"
            )

            details.append({
                "image": str(img_path),
                "gt": gt,
                "pred": pred,
                "conf": res["conf"],
                "reliable": res["reliable"],
                "correct": ok,
                "ms": round(ms, 2)
            })

        total = len(samples)

        summary = {
            "precision": precision.upper(),
            "total": total,
            "correct": correct,
            "accuracy_pct": round(correct / total * 100, 2),
            "reliable_acc_pct": round(
                reliable_correct / total * 100, 2
            ),
            "mean_ms": round(float(np.mean(latencies)), 2),
            "p95_ms": round(float(np.percentile(latencies, 95)), 2),
            "details": details
        }

        results.append(summary)

        print(f"Accuracy: {correct}/{total}")
        print(f"Accuracy: {summary['accuracy_pct']}%")
        print(f"Reliable accuracy: {summary['reliable_acc_pct']}%")
        print(f"Mean latency: {summary['mean_ms']} ms")

    finally:
        model.close()

output = Path("vision/eval_accuracy_trt_results.json")
output.write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n===== FINAL RESULTS =====")

for result in results:
    print(
        f"{result['precision']} | "
        f"Accuracy={result['accuracy_pct']}% | "
        f"Reliable={result['reliable_acc_pct']}% | "
        f"Mean={result['mean_ms']} ms | "
        f"p95={result['p95_ms']} ms"
    )

print(f"\n[OK] Saved: {output}")
