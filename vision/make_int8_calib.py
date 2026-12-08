cat << 'EOF' > vision/make_int8_calib.py
import argparse
from pathlib import Path
import cv2
import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401
import tensorrt as trt


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(calib_dir: Path, max_images: int) -> list[Path]:
    if not calib_dir.exists():
        raise FileNotFoundError(f"보정 이미지 폴더를 찾을 수 없습니다: {calib_dir}")
    files = sorted(
        p for p in calib_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        raise FileNotFoundError(f"보정 이미지가 없습니다: {calib_dir}")
    return files[:max_images]


def preprocess_image(img_path: Path, imgsz: int) -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"이미지를 읽을 수 없습니다: {img_path}")
    resized = cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    return np.ascontiguousarray(chw, dtype=np.float32)


class YOLOEntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, image_paths: list[Path], imgsz: int, cache_file: Path) -> None:
        super().__init__()
        self.image_paths = image_paths
        self.imgsz = imgsz
        self.cache_file = cache_file
        self.batch_size = 1
        self.current_idx = 0

        self.host_buf = np.empty((self.batch_size, 3, imgsz, imgsz), dtype=np.float32)
        self.device_buf = cuda.mem_alloc(self.host_buf.nbytes)

    def get_batch_size(self) -> int:
        return self.batch_size

    def get_batch(self, names: list[str]) -> list[int]:
        _ = names
        if self.current_idx >= len(self.image_paths):
            return []

        img_path = self.image_paths[self.current_idx]
        self.current_idx += 1

        self.host_buf[0] = preprocess_image(img_path, self.imgsz)
        cuda.memcpy_htod(self.device_buf, self.host_buf)
        return [int(self.device_buf)]

    def read_calibration_cache(self) -> bytes | None:
        if self.cache_file.exists():
            return self.cache_file.read_bytes()
        return None

    def write_calibration_cache(self, cache: bytes) -> None:
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_bytes(cache)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate TensorRT INT8 calibration cache (IInt8EntropyCalibrator2)")
    parser.add_argument("--calib-dir", type=str, required=True, help="보정용 이미지 폴더 경로")
    parser.add_argument("--num-images", type=int, default=300, help="사용할 이미지 수 (기본 300장)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--cache-out", type=str, default="vision/models/int8_calib.cache")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calib_dir = Path(args.calib_dir)
    cache_out = Path(args.cache_out)

    images = collect_images(calib_dir, args.num_images)
    print(f"[INFO] 보정 이미지 {len(images)}장으로 캐시 생성 시작 -> {cache_out}")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.INT8)

    calibrator = YOLOEntropyCalibrator(images, args.imgsz, cache_out)
    config.int8_calibrator = calibrator

    # 더미 입력 네트워크로 보정 캐시 작성 트리거
    input_tensor = network.add_input("images", trt.float32, (1, 3, args.imgsz, args.imgsz))
    identity = network.add_identity(input_tensor)
    network.mark_output(identity.get_output(0))

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("보정 캐시 생성 중 빌드에 실패했습니다.")

    if cache_out.exists():
        print(f"[OK] INT8 보정 캐시 저장 완료: {cache_out} ({cache_out.stat().st_size} bytes)")
    else:
        raise RuntimeError("캐시 파일이 생성되지 않았습니다.")


if __name__ == "__main__":
    main()
EOF
