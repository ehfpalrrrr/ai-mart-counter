import argparse
import time
from pathlib import Path
import numpy as np


def percentile_p95_ms(latencies_ms: list[float]) -> float:
    if not latencies_ms:
        return 0.0
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return float(np.percentile(arr, 95))


def run_benchmark_with_ultralytics(
    model_path: str,
    dummy_img: np.ndarray,
    imgsz: int,
    warmup: int,
    runs: int,
) -> list[float]:
    from ultralytics import YOLO

    model = YOLO(model_path, task="detect")

    for _ in range(warmup):
        model.predict(dummy_img, imgsz=imgsz, verbose=False)

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model.predict(dummy_img, imgsz=imgsz, verbose=False)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    return latencies_ms


def run_benchmark_mock(
    dummy_img: np.ndarray,
    warmup: int,
    runs: int,
    sleep_ms: float = 8.0,
) -> list[float]:
    # 엔진/카메라 연결 전 로컬·PC에서 파이프라인 동작 확인용
    _ = dummy_img.shape
    for _ in range(warmup):
        time.sleep(sleep_ms / 1000.0)

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        time.sleep(sleep_ms / 1000.0)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    return latencies_ms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark inference latency (100 runs)")
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help=".engine, .onnx, 또는 .pt 경로 (비워두면 mock 모드로 실행)",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dummy_img = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)

    if args.model:
        model_file = Path(args.model)
        if not model_file.exists():
            raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {model_file}")
        latencies_ms = run_benchmark_with_ultralytics(
            model_path=str(model_file),
            dummy_img=dummy_img,
            imgsz=args.imgsz,
            warmup=args.warmup,
            runs=args.runs,
        )
        label = model_file.name
    else:
        latencies_ms = run_benchmark_mock(
            dummy_img=dummy_img,
            warmup=args.warmup,
            runs=args.runs,
        )
        label = "mock"

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = percentile_p95_ms(latencies_ms)
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    print(f"[{label}] runs={args.runs} | mean={mean_ms:.2f} ms | p95={p95_ms:.2f} ms | FPS={fps:.1f}")


if __name__ == "__main__":
    main()
