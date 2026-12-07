import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO nano model to ONNX")
    parser.add_argument(
        "--weights",
        type=str,
        default="yolo11n.pt",
        help="PyTorch YOLO 가중치 경로 (예: yolo11n.pt 또는 yolov8n.pt)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="추론 입력 해상도 (정사각형 기준)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset 버전 (TensorRT 호환성 기준 17 권장)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="vision/models",
        help="생성된 .onnx 파일을 저장할 디렉터리",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    # simplify=True로 불필요한 그래프 노드를 정리해 TensorRT 파싱 안정성을 높임
    exported_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=True,
        dynamic=False,
    )

    src = Path(exported_path)
    dst = out_dir / src.name
    if src.resolve() != dst.resolve():
        dst.write_bytes(src.read_bytes())

    print(f"[OK] ONNX exported: {dst}")


if __name__ == "__main__":
    main()
