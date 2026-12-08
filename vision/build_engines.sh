#!/usr/bin/env bash
# vision/build_engines.sh
set -euo pipefail

ONNX_PATH="${1:-vision/models/yolo11n.onnx}"
OUT_DIR="${2:-vision/engines}"
CALIB_CACHE="${3:-vision/models/int8_calib.cache}"

if [ ! -f "$ONNX_PATH" ]; then
  echo "[ERROR] ONNX 파일을 찾을 수 없습니다: $ONNX_PATH" >&2
  exit 1
fi

if [ -x "/usr/src/tensorrt/bin/trtexec" ]; then
  TRTEXEC="/usr/src/tensorrt/bin/trtexec"
elif command -v trtexec >/dev/null 2>&1; then
  TRTEXEC="$(command -v trtexec)"
else
  echo "[ERROR] trtexec를 찾을 수 없습니다 (/usr/src/tensorrt/bin/trtexec 확인 필요)." >&2
  exit 1
fi

if [ ! -f "$CALIB_CACHE" ]; then
  echo "[ERROR] INT8 보정 캐시 파일이 없습니다: $CALIB_CACHE" >&2
  echo "300장 이미지로 IInt8EntropyCalibrator2 캐시를 먼저 생성한 뒤 다시 실행하세요." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
STEM="$(basename "$ONNX_PATH" .onnx)"
FP32_ENGINE="${OUT_DIR}/${STEM}_fp32.engine"
FP16_ENGINE="${OUT_DIR}/${STEM}_fp16.engine"
INT8_ENGINE="${OUT_DIR}/${STEM}_int8.engine"

"$TRTEXEC" --onnx="$ONNX_PATH" --saveEngine="$FP32_ENGINE"
"$TRTEXEC" --onnx="$ONNX_PATH" --saveEngine="$FP16_ENGINE" --fp16
"$TRTEXEC" --onnx="$ONNX_PATH" --saveEngine="$INT8_ENGINE" --int8 --calib="$CALIB_CACHE"

ls -lh "$FP32_ENGINE" "$FP16_ENGINE" "$INT8_ENGINE"
