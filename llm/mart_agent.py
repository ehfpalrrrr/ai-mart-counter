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


def make_real_vision(model_path, camera="0", imgsz=640, det_conf=0.25):
    """팀원 2의 vision/vision.py(MartVisionClient)로 실제 카메라 객체를 만든다 (약속.md 3번 형식).
    scan_item(light), person_present()를 부르면 그때 카메라로 한 장 찍어 YOLO로 추론한다."""
    sys.path.insert(0, os.path.join(HERE, ".."))  # 저장소 맨 위 → `vision` 폴더를 패키지로 불러온다
    from ultralytics import YOLO
    from vision.vision import MartVisionClient, VisionPipeline
    from vision.run_camera import extract_detections

    if not os.path.exists(model_path):
        sys.exit(f"YOLO 모델 파일이 없습니다: {model_path}  (--vision-model로 지정)")
    model = YOLO(model_path, task="detect")

    def detect_fn(frame):
        # trtexec로 만든 .engine에는 클래스 이름이 없어 'class41'처럼 나올 수 있으므로 COCO 이름을 함께 넘긴다
        preds = model.predict(frame, imgsz=imgsz, conf=det_conf, data="coco.yaml", verbose=False)
        return extract_detections(preds[0] if preds else None)

    client = MartVisionClient(VisionPipeline(items_path=ITEMS_PATH), detect_fn, camera_source=camera)
    if not client.open():
        sys.exit(f"카메라를 열 수 없습니다: {camera}")
    print(f"실제 카메라 사용 (카메라 {camera}, 모델 {os.path.basename(model_path)})")
    return client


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
    args = parser.parse_args()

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
    dev.on_event = lambda line: print(f"\n   [센서] {line}")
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