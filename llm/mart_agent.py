"""무인 마트 계산대 LLM 에이전트.

손님 말과 센서 이벤트를 LLM이 함수 호출로 바꾸고, Python이 장바구니 계산과
Arduino 제어를 맡는다. 에이전트 루프는 수업 코드 fc_b_tools_api.answer()를 그대로 쓴다.
함수 이름·인자, 이벤트 문장, 시리얼 명령은 약속.md를 따른다.

사용 예:
    python3 mart_agent.py --fake                    # Arduino·카메라 없이 가짜 장치로 개발
    python3 mart_agent.py --port /dev/ttyACM0       # 실제 Arduino, 카메라는 가짜
    python3 mart_agent.py --port /dev/ttyACM0 --real-vision   # 카메라·YOLO 엔진까지 실제로 (vision/vision.py의 MartVisionClient)
    python3 mart_agent.py --fake --real-vision                # Arduino는 가짜, 카메라만 실제로
입력: 손님 말 또는 "[이벤트] 스캔 결과 mouse 0.91" 같은 이벤트 문장
종료: q 또는 Ctrl+C   /   대화·장바구니 초기화: reset
"""
import argparse
import json
import os
import queue
import random
import sys
import threading
import time

import requests

from fc_b_tools_api import answer

HERE = os.path.dirname(os.path.abspath(__file__))
ITEMS_PATH = os.environ.get("MART_ITEMS", os.path.join(HERE, "..", "items.json"))
MAX_QTY = 5             # 한 번에 담고 뺄 수 있는 최대 수량
CONFIRM_TIMEOUT = 15    # 결제 확인 버튼을 기다리는 시간 (초)
GATE_OPEN_SEC = 3       # 차단봉을 올려 두는 시간 (초)
CUSTOMER_ROI = (0.0, 0.0, 1.0, 0.5)   # 손님 영역 (x1, y1, x2, y2, 화면 비율). vision.py 기본 0.35는 우리 카메라 각도에서 사람 중심이 0.35~0.44로 찍혀 넓혔다 (12-14)
PERSON_CONF = 0.45                    # 손님(person) 인식에만 쓰는 신뢰도 기준. 물건 스캔 기준(vision.py 0.6)은 그대로 (12-14 측정: 사람 0.47~0.88)
KEEP_TURNS = 4          # LLM에 넘기는 최근 대화 수 (손님 말 기준). 길면 context(-c)를 넘어 서버가 거부한다
DISCOUNTS = {}          # 할인 규칙. 예: {"toothbrush": (2, 500)} = 칫솔 2개 이상이면 500원 할인


# ---------------- 품목 ----------------
def load_items(path=ITEMS_PATH):
    with open(path, encoding="utf-8") as f:
        return {it["coco"]: it for it in json.load(f)}


ITEMS = load_items()


def won(n):
    return f"{n:,}원"


# ---------------- Arduino 연결 ----------------
EVENTS = ("BTN PRESSED", "BTN RELEASED", "PIR ON", "PIR OFF")


class Arduino:
    """약속.md 1번 프로토콜. 시리얼 포트는 이 객체 하나만 연다 (약속.md 6번).

    읽기 스레드 하나가 모든 줄을 받아서
      - ACK/ERR/LIGHT 응답 → query()로 돌려주고
      - 결제 확인을 기다리는 중의 BTN PRESSED → checkout이 가져가고
      - 그 밖의 이벤트 → on_event(line) 콜백으로 넘긴다 (팀원 1의 bridge.py가 등록).
    """

    def __init__(self, port, baud=115200):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.2)
        self.on_event = None
        self.replies = queue.Queue()
        self.lock = threading.Lock()
        self.button = threading.Event()
        self.waiting_button = False
        time.sleep(2)  # 포트를 열면 Arduino가 리셋되므로 부팅을 기다린다
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while True:
            try:
                line = self.ser.readline().decode(errors="ignore").strip()
            except Exception as e:  # 케이블이 빠지는 등
                print("시리얼 읽기 오류:", e)
                return
            if not line:
                continue
            if line.startswith(("ACK", "ERR", "LIGHT")):
                self.replies.put(line)
            elif line == "BTN PRESSED" and self.waiting_button:
                self.button.set()
            elif line in EVENTS:
                if self.on_event:
                    self.on_event(line)
            else:
                print("아두이노:", line)  # READY 등

    def query(self, cmd, expect=("ACK", "ERR")):
        with self.lock:
            while not self.replies.empty():  # 늦게 온 이전 응답은 버린다
                self.replies.get_nowait()
            self.ser.write((cmd + "\n").encode())
            try:
                line = self.replies.get(timeout=2)
            except queue.Empty:
                line = "TIMEOUT"
        print(f"      시리얼 -> {cmd} | <- {line}")
        return line

    def wait_button(self, timeout):
        """timeout초 안에 BTN PRESSED가 오면 True."""
        self.button.clear()
        self.waiting_button = True
        try:
            return self.button.wait(timeout)
        finally:
            self.waiting_button = False


class FakeArduino:
    """Arduino 없이 개발할 때 쓰는 가짜 장치. 응답 형식은 약속.md와 같다."""

    def __init__(self, light=None):
        self.light = light if light is not None else random.randint(350, 900)
        self.on_event = None
        print(f"가짜 Arduino 사용 (조도 값 {self.light})")

    def fake_event(self, line):
        """테스트용: Arduino가 이벤트를 보낸 것처럼 on_event를 부른다."""
        if self.on_event:
            self.on_event(line)

    def query(self, cmd, expect=("ACK", "ERR")):
        parts = cmd.split()
        if cmd in ("ON", "OFF"):
            reply = f"ACK {cmd}"
        elif cmd == "LIGHT":
            reply = f"LIGHT {self.light}"
        elif len(parts) == 2 and parts[0] in ("SERVO", "BUZZ") and parts[1].isdigit():
            lo, hi = (0, 180) if parts[0] == "SERVO" else (1, 5)
            reply = f"ACK {cmd}" if lo <= int(parts[1]) <= hi else f"ERR {cmd}"
        else:
            reply = f"ERR {cmd}"
        print(f"      (가짜) 시리얼 -> {cmd} | <- {reply}")
        return reply

    def wait_button(self, timeout):
        ans = input(f"      (가짜 버튼) 손님이 결제 확인 버튼을 눌렀나요? [y/N] ").strip().lower()
        return ans == "y"


class FakeVision:
    """카메라 없이 개발할 때 쓰는 가짜 검출기. 반환 형식은 약속.md 3번과 같다."""

    def scan_item(self, light):
        dark = light < 300
        r = random.random()
        if r < 0.15:
            return {"label": None, "conf": 0.0, "lighting": "dark" if dark else "ok", "reliable": False, "ms": 18.0}
        conf = round(random.uniform(0.45, 0.97), 2)
        return {"label": random.choice(list(ITEMS)), "conf": conf, "lighting": "dark" if dark else "ok",
                "reliable": (not dark) and conf >= 0.6, "ms": 18.0}

    def person_present(self):
        return {"person": True, "conf": 0.9, "ms": 18.0}


# ---------------- 도구 정의 ----------------
# 수량·횟수에 JSON Schema의 minimum/maximum을 넣지 않는다. llama-server(--jinja)는 스키마로 출력 문법을 제한해서
# '컵 20개'가 qty 2로 잘려 말없이 2개가 담긴다 (12-07 Jetson 측정에서 확인). 범위는 설명에만 적고 make_functions()가 검사한다.
NAME_ENUM = list(ITEMS)
NAME_DESC = "품목 코드. " + ", ".join(f"{k}={v['name']}" for k, v in ITEMS.items())

TOOLS = [
    {"type": "function", "function": {
        "name": "scan_item",
        "description": "계산대 카메라로 올려진 물건을 인식한다. 손님이 품목 이름 없이 '스캔해줘', '이거 담아줘'처럼 올려 놓은 물건을 가리킬 때만 호출한다. 품목 이름을 말하면 호출하지 않는다.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "add_item",
        "description": "장바구니에 품목을 담는다.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "enum": NAME_ENUM, "description": NAME_DESC},
            "qty": {"type": "integer", "description": f"수량(1~{MAX_QTY}). 말하지 않으면 1"}},
                       "required": ["name", "qty"]}}},
    {"type": "function", "function": {
        "name": "remove_item",
        "description": "장바구니에서 품목을 뺀다.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "enum": NAME_ENUM, "description": NAME_DESC},
            "qty": {"type": "integer", "description": f"뺄 수량(1~{MAX_QTY}). 말하지 않으면 1"}},
                       "required": ["name", "qty"]}}},
    {"type": "function", "function": {
        "name": "get_cart",
        "description": "장바구니에 담긴 품목과 합계 금액을 확인한다. 가격·합계·담긴 물건을 물으면 호출한다.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "checkout",
        "description": "결제를 진행한다. 손님이 확인 버튼을 누르면 결제가 끝나고 출구 차단봉이 열린다.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "buzz",
        "description": "부저를 울린다. 인식 실패 알림이나 경고에 쓴다.",
        "parameters": {"type": "object", "properties": {
            "times": {"type": "integer", "description": "울릴 횟수(1~5)"}},
                       "required": ["times"]}}},
    {"type": "function", "function": {
        "name": "clear_cart",
        "description": "장바구니를 모두 비운다. 손님이 전부 취소하라고 할 때 쓴다.",
        "parameters": {"type": "object", "properties": {}}}},
]

ITEM_LINES = "\n".join(
    f"- {k}: {v['name']} {won(v['price'])}" + (f" (다른 이름: {', '.join(v['aliases'])})" if v.get("aliases") else "")
    for k, v in ITEMS.items())
SYSTEM_PROMPT = f"""너는 무인 마트 계산대의 도우미다. 계산대에는 카메라, 확인 버튼, 부저, 출구 차단봉이 있다.
판매 품목(품목 코드: 이름 가격, 손님이 부르는 다른 이름):
{ITEM_LINES}
규칙:
- 장바구니·결제·부저는 반드시 도구로 처리하고, 도구 결과를 확인한 뒤 한국어로 짧게 답하라.
- 도구의 name 인자에는 한국어 이름이 아니라 품목 코드를 쓴다.
- 손님이 품목 이름을 말하면 scan_item 없이 바로 add_item이나 remove_item을 호출한다. 수량을 말하지 않으면 1이다.
- 손님이 말한 수량은 바꾸지 말고 그대로 넘겨라. 범위 검사는 시스템이 한다.
- 답할 때는 도구 결과의 합계 금액을 함께 알려 준다.
- "[이벤트]"로 시작하는 입력은 센서가 보낸 상황이다.
  - 스캔 결과 → 그 품목을 1개 담는다.
  - 스캔 실패 → 부저를 1번 울리고 다시 올려 달라고 안내한다.
  - 미결제 상태로 손님 이탈 → 부저를 3번 울린다.
  - 손님 도착 → 도구 없이 인사한다.
- 판매하지 않는 품목이나 계산대에 없는 기능을 요청하면 할 수 없다고 답하라."""


# ---------------- 실제 동작 ----------------
def make_functions(dev, vision, on_receipt=print, on_gate=None, on_notify=None):
    """도구 이름 → 실제 동작 함수. LLM이 준 인자는 여기서 다시 검사한다.
    on_receipt(문장): 결제가 끝나면 영수증 문장을 넘긴다.
    on_gate("OPEN"/"CLOSED"): 차단봉 ACK를 받은 뒤에 부른다.
    on_notify(문장): LLM 답을 기다리지 않고 손님에게 바로 알릴 문장 (결제 확인 버튼 안내)."""
    on_gate = on_gate or (lambda state: None)
    on_notify = on_notify or (lambda text: None)
    cart = {}
    # 이번 손님 말(한 턴)에서 인식이 확실하지 않았던 품목. LLM이 그래도 담으려 하면 막는다 (12-10 실제 카메라 시험에서
    # 신뢰도 0.52 마우스를 부저를 울린 뒤 담아 버린 일이 있었다). 다음 손님 말이 들어오면 비운다.
    unsure = set()

    def summary():
        lines, subtotal, discount = [], 0, 0
        for code, qty in cart.items():
            price = ITEMS[code]["price"] * qty
            subtotal += price
            rule = DISCOUNTS.get(code)
            if rule and qty >= rule[0]:
                discount += rule[1]
            lines.append({"name": code, "korean": ITEMS[code]["name"], "qty": qty, "price": price})
        return {"cart": lines, "discount": discount, "total": subtotal - discount}

    def check(name, qty):
        if name not in ITEMS:
            return f"판매하지 않는 품목: {name}"
        if not isinstance(qty, int) or not 1 <= qty <= MAX_QTY:
            return f"수량은 1~{MAX_QTY}개까지 가능합니다 (요청: {qty})"
        return None

    def read_light():
        reply = dev.query("LIGHT", expect=("LIGHT",))
        try:
            return int(reply.split()[1])
        except (IndexError, ValueError):
            return None

    def scan_item():
        light = read_light()
        if light is None:
            return {"error": "조도 값을 읽지 못함"}
        result = vision.scan_item(light)
        if result.get("label") is not None and result["label"] not in ITEMS:
            result = dict(result, label=None, reliable=False)
        if result.get("label") is not None and not result.get("reliable"):
            unsure.add(result["label"])
        return result

    def add_item(name, qty=1):
        qty = int(qty) if str(qty).lstrip("-").isdigit() else qty
        err = check(name, qty)
        if err:
            return {"error": err}
        if name in unsure:
            return {"error": f"방금 인식한 {ITEMS[name]['name']}은(는) 확실하지 않아 담지 않았습니다. 다시 올려 주세요"}
        cart[name] = cart.get(name, 0) + qty
        return {"ok": True, **summary()}

    def remove_item(name, qty=1):
        qty = int(qty) if str(qty).lstrip("-").isdigit() else qty
        err = check(name, qty)
        if err:
            return {"error": err}
        if name not in cart:
            return {"error": f"장바구니에 {ITEMS[name]['name']}이(가) 없습니다"}
        cart[name] -= qty
        if cart[name] <= 0:
            del cart[name]
        return {"ok": True, **summary()}

    def get_cart():
        return summary()

    def checkout():
        if not cart:
            return {"error": "장바구니가 비어 있습니다"}
        s = summary()
        notice = f"합계 {won(s['total'])}입니다. 결제하시려면 {CONFIRM_TIMEOUT}초 안에 확인 버튼을 눌러 주세요."
        print(f"   [결제 확인] {notice}")
        on_notify(notice)   # 버튼을 기다리는 동안 앱에도 알린다 (LLM 답은 버튼 뒤에야 나가므로)
        if not dev.wait_button(CONFIRM_TIMEOUT):  # 사람 확인 단계 (13주차 HITL)
            return {"error": "손님이 확인하지 않음", "total": s["total"]}
        gate = dev.query("SERVO 90")
        if gate.startswith("ACK"):
            on_gate("OPEN")
        dev.query("ON")

        def close_gate():
            if dev.query("SERVO 0").startswith("ACK"):
                on_gate("CLOSED")
            dev.query("OFF")
        threading.Timer(GATE_OPEN_SEC, close_gate).start()
        items = " / ".join(f"{x['korean']} {x['qty']} {won(x['price'])}" for x in s["cart"])
        on_receipt(f"[영수증] {items} / 합계 {won(s['total'])} / {time.strftime('%Y-%m-%d %H:%M')}")
        cart.clear()
        return {"ok": gate.startswith("ACK"), "paid": s["total"], "gate": gate}

    def buzz(times):
        times = int(times) if str(times).lstrip("-").isdigit() else times
        if not isinstance(times, int) or not 1 <= times <= 5:
            return {"error": f"부저 횟수는 1~5회 (요청: {times})"}
        reply = dev.query(f"BUZZ {times}")
        return {"ok": reply.startswith("ACK"), "reply": reply}

    def clear_cart():
        cart.clear()
        return {"ok": True, **summary()}

    funcs = {"scan_item": scan_item, "add_item": add_item, "remove_item": remove_item,
             "get_cart": get_cart, "checkout": checkout, "buzz": buzz, "clear_cart": clear_cart}
    funcs["_cart"] = cart  # 디버그용 (LLM에는 보이지 않음)
    funcs["_unsure"] = unsure  # Agent가 손님 말마다 비우고, 스캔 실패 이벤트의 품목을 넣는다
    return funcs


class Agent:
    """팀원 1의 bridge.py가 쓰는 입구 (약속.md 6번). handle()은 LLM 스레드 하나에서만 부른다."""

    def __init__(self, url, dev, vision, on_receipt=print, on_gate=None, show_json=False, on_notify=None):
        self.url, self.show_json = url, show_json
        funcs = make_functions(dev, vision, on_receipt, on_gate, on_notify)
        self._cart = funcs.pop("_cart")
        self._unsure = funcs.pop("_unsure")
        self.functions = funcs
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def handle(self, text):
        """손님 말 또는 이벤트 문장을 받아 답변 문장을 돌려준다."""
        self._trim()
        self._unsure.clear()
        if text.startswith("[이벤트] 스캔 실패 신뢰도 낮음"):   # 예: [이벤트] 스캔 실패 신뢰도 낮음 cup 0.52
            parts = text.split()             # ['[이벤트]', '스캔', '실패', '신뢰도', '낮음', 'cup', '0.52']
            if len(parts) >= 6:
                self._unsure.add(parts[5])
        before = len(self.messages)
        self.messages.append({"role": "user", "content": text})
        try:
            return answer(self.url, self.messages, TOOLS, self.functions, self.show_json)
        except requests.RequestException as e:  # 서버가 꺼졌거나 죽었을 때 프로그램 전체가 멈추지 않게
            del self.messages[before:]
            print("   LLM 서버 오류:", e)
            return "죄송합니다. 잠시 후 다시 말씀해 주세요."

    def _trim(self):
        """오래된 대화를 지워 context 길이를 넘지 않게 한다. user 메시지 단위로 잘라 도구 호출 쌍이 깨지지 않는다."""
        users = [i for i, msg in enumerate(self.messages) if msg["role"] == "user"]
        if len(users) >= KEEP_TURNS:
            self.messages = self.messages[:1] + self.messages[users[-(KEEP_TURNS - 1)]:]

    def has_unpaid(self):
        """장바구니에 결제 안 한 품목이 있으면 True (손님 이탈 판단용)."""
        return bool(self._cart)

    def cart(self):
        return self.functions["get_cart"]()

    def reset(self):
        """다음 손님을 위해 대화와 장바구니를 지운다."""
        self.messages = self.messages[:1]
        self._cart.clear()
        self._unsure.clear()


# ---------------- TensorRT 엔진 직접 실행 (torch 없이) ----------------
# ultralytics로 .engine을 돌리려면 CUDA용 torch가 필요한데, 공용 Jetson의 GPU torch가 깨져서 CPU torch로 바꿨다 (12-10).
# 그래서 .engine은 수업 Camera 자료 15~17절처럼 tensorrt + pycuda로 직접 실행한다:
#   카메라 프레임 → letterbox 640 → GPU 복사 → TensorRT 엔진 → CPU 복사 → YOLO 후처리(NMS) → Detection 목록
# 전처리·후처리는 ultralytics와 같게 맞췄다 (같은 onnx로 ultralytics 결과와 박스·conf를 비교해 확인).
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"]


def letterbox(frame, size=640):
    """ultralytics LetterBox와 같다: 비율 유지 축소 + 회색(114) 여백 → RGB, 0~1, (1,3,H,W)."""
    import cv2
    import numpy as np
    h, w = frame.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else frame
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    blob = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return blob, r, left, top


def nms(x1, y1, x2, y2, conf, cls, iou_th):
    """클래스별 NMS (torchvision.ops.nms와 같은 계산). conf가 높은 박스부터 남기고, 같은 클래스에서 IoU가 iou_th를 넘는 박스를 지운다."""
    import numpy as np
    order = conf.argsort()[::-1]
    area = (x2 - x1) * (y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih
        iou = inter / (area[i] + area[rest] - inter + 1e-9)
        order = rest[(iou <= iou_th) | (cls[rest] != cls[i])]
    return np.array(keep, dtype=int)


def yolo_postprocess(out, r, pad_x, pad_y, frame_shape, conf_th=0.25, iou_th=0.5, max_det=300):
    """YOLO11 출력 (1, 84, 8400) → Detection 목록. 박스 4개 + COCO 80종 점수, 클래스별 NMS (IoU 0.5, ultralytics 8.4 기본값과 같음)."""
    import cv2
    import numpy as np
    from vision.vision import Detection
    p = out.reshape(out.shape[-2], out.shape[-1]).T          # (8400, 84)
    scores = p[:, 4:]
    cls = scores.argmax(1)
    conf = scores[np.arange(len(p)), cls]
    keep = conf > conf_th
    p, cls, conf = p[keep], cls[keep], conf[keep]
    if len(p) == 0:
        return []
    cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    x1, y1 = cx - bw / 2, cy - bh / 2
    idx = nms(x1, y1, x1 + bw, y1 + bh, conf, cls, iou_th)[:max_det]
    h, w = frame_shape[:2]
    dets = []
    for i in idx:
        bx1 = float(np.clip((x1[i] - pad_x) / r, 0, w))
        by1 = float(np.clip((y1[i] - pad_y) / r, 0, h))
        bx2 = float(np.clip((x1[i] + bw[i] - pad_x) / r, 0, w))
        by2 = float(np.clip((y1[i] + bh[i] - pad_y) / r, 0, h))
        dets.append(Detection(label=COCO_NAMES[int(cls[i])], conf=float(conf[i]), bbox=(bx1, by1, bx2, by2)))
    dets.sort(key=lambda d: d.conf, reverse=True)
    return dets


class TrtYolo:
    """TensorRT 10 엔진을 pycuda로 실행한다. 다른 스레드에서 불러도 되도록 호출마다 CUDA 컨텍스트를 push/pop 한다."""

    def __init__(self, path):
        import atexit
        import numpy as np
        import pycuda.driver as cuda
        import tensorrt as trt
        self.cuda = cuda
        cuda.init()
        self.ctx = cuda.Device(0).retain_primary_context()   # TensorRT(CUDA runtime)와 같은 기본 컨텍스트
        self.ctx.push()
        try:
            self.runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
            with open(path, "rb") as f:
                self.engine = self.runtime.deserialize_cuda_engine(f.read())
            if self.engine is None:
                raise RuntimeError(f"엔진을 열지 못했습니다: {path}")
            self.context = self.engine.create_execution_context()
            self.stream = cuda.Stream()
            self.mem = []
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                shape = tuple(self.engine.get_tensor_shape(name))
                host = cuda.pagelocked_empty(int(np.prod(shape)), trt.nptype(self.engine.get_tensor_dtype(name)))
                dev = cuda.mem_alloc(host.nbytes)
                self.context.set_tensor_address(name, int(dev))
                self.mem.append(dev)
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    self.h_in, self.d_in, self.imgsz = host, dev, shape[2]
                else:
                    self.h_out, self.d_out, self.out_shape = host, dev, shape
        finally:
            self.ctx.pop()
        atexit.register(self.close)

    def infer(self, blob):
        cuda = self.cuda
        self.ctx.push()
        try:
            self.h_in[:] = blob.ravel()
            cuda.memcpy_htod_async(self.d_in, self.h_in, self.stream)
            self.context.execute_async_v3(self.stream.handle)
            cuda.memcpy_dtoh_async(self.h_out, self.d_out, self.stream)
            self.stream.synchronize()
        finally:
            self.ctx.pop()
        return self.h_out.reshape(self.out_shape).astype("float32")

    def close(self):
        if getattr(self, "ctx", None) is None:
            return
        self.ctx.push()
        try:
            for m in self.mem:
                m.free()
            del self.context, self.engine, self.runtime
        finally:
            self.ctx.pop()
            self.ctx.detach()
            self.ctx = None


def make_real_vision(model_path, camera="0", imgsz=640, det_conf=0.25):
    """팀원 2의 vision/vision.py(MartVisionClient)로 실제 카메라 객체를 만든다 (약속.md 3번 형식).
    scan_item(light), person_present()를 부르면 그때 카메라로 한 장 찍어 YOLO로 추론한다.
    .engine → TensorRT 직접 실행 (GPU), 그 밖(.onnx/.pt) → ultralytics."""
    sys.path.insert(0, os.path.join(HERE, ".."))  # 저장소 맨 위 → `vision` 폴더를 패키지로 불러온다
    from vision.vision import MartVisionClient, VisionPipeline

    if not os.path.exists(model_path):
        sys.exit(f"YOLO 모델 파일이 없습니다: {model_path}  (--vision-model로 지정)")
    timing = {"ms": 0.0, "show": True}   # show: 검출할 때마다 [YOLO] 줄 출력 (bridge 스캔·손님 확인에서도 보인다)

    if model_path.endswith(".engine"):
        trt_model = TrtYolo(model_path)
        backend = "TensorRT 엔진 (GPU)"

        def detect(frame):
            blob, r, px, py = letterbox(frame, trt_model.imgsz)
            out = trt_model.infer(blob)
            return yolo_postprocess(out, r, px, py, frame.shape, det_conf)
    else:
        from ultralytics import YOLO
        from vision.run_camera import extract_detections
        model = YOLO(model_path, task="detect")
        backend = "ultralytics (" + os.path.splitext(model_path)[1] + ")"

        def detect(frame):
            preds = model.predict(frame, imgsz=imgsz, conf=det_conf, data="coco.yaml", verbose=False)
            return extract_detections(preds[0] if preds else None)

    def detect_fn(frame):
        t0 = time.perf_counter()
        dets = detect(frame)
        timing["ms"] = (time.perf_counter() - t0) * 1000.0   # 전처리 + 추론 + 후처리 (카메라 읽기 제외)
        if timing["show"]:
            print(f"   [YOLO] {backend} 검출 {timing['ms']:.1f} ms")
        return dets

    client = MartVisionClient(VisionPipeline(items_path=ITEMS_PATH, customer_roi=CUSTOMER_ROI),
                              detect_fn, camera_source=camera)
    # 손님 인식만 낮은 신뢰도 기준으로 판단한다 (같은 카메라·같은 YOLO 결과, 기준값만 다름)
    person_pipe = VisionPipeline(items_path=ITEMS_PATH, customer_roi=CUSTOMER_ROI, conf_threshold=PERSON_CONF)

    def person_present():
        t0 = time.perf_counter()
        with client._lock:
            frame = client._read_latest_frame()
            res = person_pipe.person_present(frame=frame, detections=client.detect_fn(frame))
        res["ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return res
    client.person_present = person_present
    if not client.open():
        sys.exit(f"카메라를 열 수 없습니다: {camera}")
    client.detect_timing, client.backend = timing, backend
    print(f"실제 카메라 사용 (카메라 {camera}, 모델 {os.path.basename(model_path)}, {backend})")
    return client


def vision_test(client, n, light=600):
    """LLM 없이 카메라 + YOLO만 n번 돌려 인식 결과와 시간을 본다 (--vision-test)."""
    times = []
    client.detect_timing["show"] = False      # 아래에서 한 줄로 모아 출력한다
    for i in range(n):
        res = client.scan_item(light)
        times.append(client.detect_timing["ms"])
        who = client.person_present()          # 손님 영역(화면 위쪽 CUSTOMER_ROI)에 사람이 보이는지
        print(f"[{i + 1:2d}] {res['label']!s:<10} conf {res['conf']:.2f}  reliable {res['reliable']!s:<5}  "
              f"검출 {times[-1]:6.1f} ms  (카메라 포함 {res['ms']:.0f} ms)  |  손님 {who['person']} {who['conf']:.2f}")
    if n > 1:
        t = sorted(times[1:])                 # 첫 회는 준비 시간이 섞여 빼고 계산
        print(f"검출 시간 ({client.backend}): 평균 {sum(t) / len(t):.1f} ms, 최소 {t[0]:.1f}, 최대 {t[-1]:.1f} "
              f"(첫 회 제외 {len(t)}회)")


def find_arduino_port():
    from serial.tools import list_ports
    for p in list_ports.comports():
        if "ttyACM" in p.device or "ttyUSB" in p.device:
            return p.device
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080", help="llama-server 주소")
    parser.add_argument("--port", help="예: /dev/ttyACM0 (생략하면 자동 탐색)")
    parser.add_argument("--fake", action="store_true", help="Arduino 없이 가짜 장치 사용")
    parser.add_argument("--real-vision", action="store_true", help="팀원 2의 MartVisionClient로 실제 카메라 사용")
    parser.add_argument("--vision-model", default=os.path.join(HERE, "..", "vision", "engines", "yolo11n_fp16.engine"),
                        help="YOLO 모델 경로 (.engine / .onnx / .pt)")
    parser.add_argument("--camera", default="0", help="카메라 번호 또는 영상 경로")
    parser.add_argument("--show-json", action="store_true", help="LLM 응답 JSON 원문 출력")
    parser.add_argument("--show-pir", action="store_true", help="PIR ON/OFF도 화면에 출력 (센서 시험용)")
    parser.add_argument("--vision-test", type=int, metavar="N",
                        help="LLM·Arduino 없이 카메라 + YOLO만 N번 돌려 인식 결과와 검출 시간 출력")
    args = parser.parse_args()

    if args.vision_test:
        client = make_real_vision(args.vision_model, args.camera)
        try:
            vision_test(client, args.vision_test)
        finally:
            client.close()
        return

    if args.fake:
        dev = FakeArduino()
    else:
        port = args.port or find_arduino_port()
        if port is None:
            sys.exit("아두이노 포트를 찾지 못했습니다. --port로 지정하거나 --fake로 실행하세요.")
        dev = Arduino(port)
    if args.real_vision:
        vision_dev = make_real_vision(args.vision_model, args.camera)
    else:
        vision_dev = FakeVision()
    # PIR은 사람이 앞에 있으면 계속 ON/OFF가 찍혀 입력하기 어렵다 → 기본은 버튼만 보이고, --show-pir면 PIR도 보인다
    dev.on_event = lambda line: (args.show_pir or not line.startswith("PIR")) and print(f"\n   [센서] {line}")
    agent = Agent(args.url, dev, vision_dev, on_gate=lambda s: print(f"   [차단봉] {s}"),
                  show_json=args.show_json)

    codes = list(ITEMS)  # 입력 예시는 items.json의 품목으로 만든다
    names = [ITEMS[c]["name"] for c in codes]
    print(f"입력 예: 스캔해줘 / {names[0]} 두 개 담아줘 / {names[-1]} 빼줘 / 얼마야? / 결제할게 / "
          f"[이벤트] 스캔 결과 {codes[-1]} 0.88")
    print("(reset: 초기화, cart: 장바구니 보기, q: 종료)")
    try:
        while True:
            try:
                text = input("\n입력 > ").strip()
            except EOFError:
                break
            if text.lower() == "q":
                break
            if text.lower() == "reset":
                agent.reset()
                print("대화와 장바구니를 지웠습니다.")
                continue
            if text.lower() == "cart":
                print(agent.cart())
                continue
            if not text:
                continue
            t0 = time.time()
            reply = agent.handle(text)
            print(f"답변: {reply}   (총 {time.time() - t0:.1f}s)")
    except KeyboardInterrupt:
        print("\n중단됨")
    finally:
        dev.query("OFF")      # 끝낼 때 안전 상태로: LED 끄고 차단봉 닫기
        dev.query("SERVO 0")
        if hasattr(vision_dev, "close"):
            vision_dev.close()   # 카메라 놓기


if __name__ == "__main__":
    main()