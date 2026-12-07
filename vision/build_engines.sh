#!/usr/bin/env bash
set -euo pipefail

# 사용법:
#   ./vision/build_engines.sh [onnx_경로] [출력_디렉터리] [calib_리스트_파일]
# 예시:
#   ./vision/build_engines.sh vision/models/yolo11n.onnx vision/engines

ONNX_PATH="${1:-vision/models/yolo11n.onnx}"
OUT_DIR="${2:-vision/engines}"
CALIB_LIST="${3:-}"

if [ ! -f "$ONNX_PATH" ]; then
  echo "[ERROR] ONNX 파일을 찾을 수 없습니다: $ONNX_PATH" >&2
  exit 1
fi

if ! command -v trtexec >/dev/null 2>&1; then
  echo "[ERROR] trtexec 명령을 찾을 수 없습니다. Jetson TensorRT 환경을 확인하세요." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

STEM="$(basename "$ONNX_PATH" .onnx)"
FP32_ENGINE="${OUT_DIR}/${STEM}_fp32.engine"
FP16_ENGINE="${OUT_DIR}/${STEM}_fp16.engine"
INT8_ENGINE="${OUT_DIR}/${STEM}_int8.engine"

echo "=== [1/3] Building FP32 engine ==="
trtexec \
  --onnx="$ONNX_PATH" \
  --saveEngine="$FP32_ENGINE"

echo "=== [2/3] Building FP16 engine ==="
trtexec \
  --onnx="$ONNX_PATH" \
  --saveEngine="$FP16_ENGINE" \
  --fp16

echo "=== [3/3] Building INT8 engine ==="
# 캘리브레이션 리스트 파일이 주어지면 --calib 옵션으로 전달, 없으면 기본 INT8 빌드 시도
if [ -n "$CALIB_LIST" ] && [ -f "$CALIB_LIST" ]; then
  trtexec \
    --onnx="$ONNX_PATH" \
    --saveEngine="$INT8_ENGINE" \
    --int8 \
    --calib="$CALIB_LIST"
else
  trtexec \
    --onnx="$ONNX_PATH" \
    --saveEngine="$INT8_ENGINE" \
    --int8
fi

echo "[OK] 엔진 빌드 완료:"
ls -lh "$FP32_ENGINE" "$FP16_ENGINE" "$INT8_ENGINE"
