import argparse
import glob
import os
from typing import List, Optional

import cv2
import numpy as np
import pycuda.autoinit  # noqa: F401
import pycuda.driver as cuda
import tensorrt as trt


def preprocess_image(img_path: str, imgsz: int) -> np.ndarray:
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {img_path}")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    tensor = resized.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    return np.ascontiguousarray(tensor)


class YoloEntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(
        self,
        image_paths: List[str],
        imgsz: int = 640,
        cache_path: str = "vision/models/int8_calib.cache",
    ):
        super().__init__()
        self.image_paths = image_paths
        self.imgsz = imgsz
        self.cache_path = cache_path
        self.index = 0

        self.data = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
        self.nbytes = self.data.nbytes

        try:
            import pycuda.driver as cuda
            import pycuda.autoinit  # noqa: F401

            self._cuda = cuda
            self.device_input = cuda.mem_alloc(self.nbytes)
        except ImportError as exc:
            raise RuntimeError(
                "PyCUDA가 필요합니다. Jetson 환경에서 pycuda 설치 여부를 확인해 주세요."
            ) from exc

    def get_batch_size(self) -> int:
        return 1

    def get_batch(self, names) -> Optional[List[int]]:
        if self.index >= len(self.image_paths):
            return None

        while self.index < len(self.image_paths):
            path = self.image_paths[self.index]
            self.index += 1
            try:
                batch = preprocess_image(path, self.imgsz)
                np.copyto(self.data[0], batch)
                self._cuda.memcpy_htod(self.device_input, np.ascontiguousarray(self.data))
                return [int(self.device_input)]
            except Exception as exc:
                print(f"[WARN] 보정 이미지 건너뜀 ({path}): {exc}")

        return None

    def read_calibration_cache(self):
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
        with open(self.cache_path, "wb") as f:
            f.write(cache)
        print(f"[INFO] INT8 캘리브레이션 캐시 저장 완료: {self.cache_path}")


def collect_images(calib_dir: str, num_images: int) -> List[str]:
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    paths: List[str] = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(calib_dir, "**", ext), recursive=True))
    paths = sorted(set(paths))
    if not paths:
        raise FileNotFoundError(f"보정용 이미지를 찾을 수 없습니다: {calib_dir}")
    return paths[:num_images]


def build_calibration_cache(
    onnx_path: str,
    calib_dir: str,
    num_images: int = 300,
    imgsz: int = 640,
    cache_out: str = "vision/models/int8_calib.cache",
) -> None:
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX 모델이 없습니다: {onnx_path}")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errors = [parser.get_error(i).desc() for i in range(parser.num_errors)]
            raise RuntimeError(f"ONNX 파싱 실패: {' | '.join(errors)}")

    input_tensor = network.get_input(0)
    input_name = input_tensor.name
    input_shape = tuple(input_tensor.shape)
    if len(input_shape) == 4 and input_shape[2] > 0 and input_shape[3] > 0:
        imgsz = int(input_shape[2])

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 * 1024 * 1024)

    profile = builder.create_optimization_profile()
    profile.set_shape(
        input_name,
        min=(1, 3, imgsz, imgsz),
        opt=(1, 3, imgsz, imgsz),
        max=(1, 3, imgsz, imgsz),
    )
    config.add_optimization_profile(profile)

    image_paths = collect_images(calib_dir, num_images)
    calibrator = YoloEntropyCalibrator(
        image_paths=image_paths,
        imgsz=imgsz,
        cache_path=cache_out,
    )
    config.int8_calibrator = calibrator

    print(f"[INFO] 실제 YOLO ONNX({onnx_path})로 {len(image_paths)}장 보정 시작...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("INT8 캘리브레이션 빌드 실패")

    if not os.path.exists(cache_out):
        raise RuntimeError(f"캐시 파일이 생성되지 않았습니다: {cache_out}")
    print(f"[INFO] 캘리브레이션 완료 ({len(image_paths)}장 사용) -> {cache_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO ONNX 기반 TensorRT INT8 캘리브레이션 캐시 생성")
    parser.add_argument("--onnx", type=str, required=True, help="보정 기준이 될 yolo11n.onnx 경로")
    parser.add_argument("--calib-dir", type=str, required=True, help="보정 이미지 폴더 경로")
    parser.add_argument("--num-images", type=int, default=300, help="사용할 보정 이미지 수")
    parser.add_argument("--imgsz", type=int, default=640, help="입력 해상도")
    parser.add_argument(
        "--cache-out",
        type=str,
        default="vision/models/int8_calib.cache",
        help="출력 캐시 파일 경로",
    )
    args = parser.parse_args()

    build_calibration_cache(
        onnx_path=args.onnx,
        calib_dir=args.calib_dir,
        num_images=args.num_images,
        imgsz=args.imgsz,
        cache_out=args.cache_out,
    )


if __name__ == "__main__":
    main()
