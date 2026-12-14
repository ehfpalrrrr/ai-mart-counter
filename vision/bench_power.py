import sys
import time
import numpy as np
from llm.mart_agent import TrtYolo

precision = sys.argv[1]
model = TrtYolo(
    f"vision/engines/yolo11n_{precision}.engine"
)

dummy = np.zeros(
    (1, 3, model.imgsz, model.imgsz),
    dtype=np.float32
)

try:
    for _ in range(10):
        model.infer(dummy)

    print(f"[START] {precision.upper()}", flush=True)

    start = time.perf_counter()
    count = 0

    while time.perf_counter() - start < 30:
        model.infer(dummy)
        count += 1

    elapsed = time.perf_counter() - start

    print(f"[DONE] {precision.upper()}")
    print(f"Runs: {count}")
    print(f"Duration: {elapsed:.2f} s")
    print(f"FPS: {count / elapsed:.2f}")

finally:
    model.close()
