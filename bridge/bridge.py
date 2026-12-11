"""bridge.py — 시리얼 브리지와 전체 루프 (팀원 1)

약속.md를 따른다.
  1번 시리얼: 포트는 ArduinoLink 하나만 연다. Agent도 같은 객체(dev.query)를 쓴다.
  3번 검출:   카메라 객체는 하나만 만들어 손님 감지와 Agent가 같이 쓴다.
  4번 이벤트 문장: 손님 도착 / 스캔 결과 / 스캔 실패 3종 / 미결제 이탈
  5번 MQTT:  mqtt/mqtt_link.py 의 start()가 돌려준 link에 publish 한다.
  6번 Agent: on_event 는 큐에 넣기만 하고, agent.handle()/reset()은 LLM 스레드 하나에서만 부른다.
             SERVO는 보내지 않는다 (차단봉은 Agent의 checkout이 움직이고 on_gate로 알려 줌).

단계 12 요구사항
  - 시리얼 읽기 / 이벤트 처리 / LLM 을 서로 다른 스레드로, 시리얼 쓰기는 Lock 으로 보호
  - 시리얼이 끊기면 자동 재연결
  - 버튼 -> LIGHT -> scan_item(light) -> 이벤트 문장 -> LLM
  - 손님 판단: 카메라 person + PIR 둘 다 있을 때만 손님 있음.
    떠남도 PIR OFF + 카메라에 사람 없음일 때만 (가만히 서 있으면 PIR이 꺼지기 때문)
  - 손님이 떠나거나 새 손님이 오면 agent.reset()
  - 인터넷(MQTT)이 없어도 나머지는 동작

실행 (저장소 맨 위에서, llama-server가 켜져 있어야 함)
  python3 bridge/bridge.py --fake                                  # Arduino·카메라 없이
  python3 bridge/bridge.py --port /dev/ttyACM0                     # 진짜 Arduino, 카메라는 가짜
  python3 bridge/bridge.py --port /dev/ttyACM0 --real-vision       # 전부 진짜
입력: 손님 말을 치면 앱 명령처럼 LLM에 전달 (예: 결제할게)
      --fake 일 때만: b = 버튼 누름, p = PIR ON, o = PIR OFF
"""
import argparse
import inspect
import os
import queue
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "llm"))
sys.path.insert(0, os.path.join(ROOT, "mqtt"))
import mart_agent  # noqa: E402  (팀원 3)

EVENTS = mart_agent.EVENTS     # BTN PRESSED / BTN RELEASED / PIR ON / PIR OFF
RESET = "__RESET__"            # LLM 큐에 넣는 "다음 손님" 표시 (reset도 LLM 스레드에서 하도록)

# 손님 판단 (도착도 이탈도 카메라 + PIR 둘 다 본다)
# PIR(HC-SR501)은 사람이 가만히 서 있으면 몇 초 뒤 PIR OFF를 보낸다. 그래서 PIR OFF만으로 이탈로 보지 않고,
# 카메라에 사람이 계속 보이면 주기적으로 다시 확인한다.
CHECK = "__CHECK__"            # 이벤트 큐에 넣는 "손님 다시 확인" 표시
RECHECK_SEC = 2.0              # 다시 확인하는 간격 (초)
LEAVE_MISSES = 2               # 카메라에 연속 몇 번 사람이 없어야 떠난 걸로 볼지 (검출 깜빡임 대비)
ARRIVE_TRIES = 5               # PIR ON인데 카메라에 사람이 안 보일 때 다시 확인하는 횟수


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


# ---------------------------------------------------------------- Arduino
class ArduinoLink:
    """시리얼 포트를 여는 유일한 객체. mart_agent.Arduino와 같은 모양
    (query, wait_button, on_event)에 자동 재연결을 더했다."""

    def __init__(self, port, baud=115200):
        self.port, self.baud = port, baud
        self.on_event = None
        self.replies = queue.Queue()
        self.lock = threading.Lock()
        self.button = threading.Event()
        self.waiting_button = False
        self.ser = self._open()
        threading.Thread(target=self._reader, daemon=True).start()

    def _open(self):
        import serial
        while True:
            try:
                ser = serial.Serial(self.port, self.baud, timeout=0.2)
                time.sleep(2)              # 포트를 열면 Arduino가 리셋된다 (약속.md 1번)
                log("시리얼 연결:", self.port)
                return ser
            except Exception as e:
                log("시리얼 연결 실패, 2초 뒤 재시도:", e)
                time.sleep(2)

    def _drop(self):
        ser, self.ser = self.ser, None
        try:
            if ser:
                ser.close()
        except Exception:
            pass

    def _reader(self):
        while True:
            if self.ser is None:
                self.ser = self._open()
            try:
                line = self.ser.readline().decode(errors="ignore").strip()
            except Exception as e:         # 케이블이 빠지는 등
                log("시리얼 끊김 -> 재연결:", e)
                self._drop()
                continue
            if line:
                self.dispatch(line)

    def dispatch(self, line):
        if line.startswith(("ACK", "ERR", "LIGHT")):
            self.replies.put(line)
        elif line == "BTN PRESSED" and self.waiting_button:
            self.button.set()              # 결제 확인 중이면 checkout이 가져간다
        elif line in EVENTS:
            if self.on_event:
                self.on_event(line)
        else:
            log("아두이노:", line)          # READY 등

    def send(self, cmd):
        with self.lock:
            if self.ser is None:
                line = "ERR NOCONN"
            else:
                while not self.replies.empty():
                    self.replies.get_nowait()
                try:
                    self.ser.write((cmd + "\n").encode())
                    line = self.replies.get(timeout=2)
                except queue.Empty:
                    line = "TIMEOUT"
                except Exception as e:
                    log("쓰기 실패:", e)
                    self._drop()
                    line = "ERR NOCONN"
        log(f"시리얼 -> {cmd} | <- {line}")
        return line

    def query(self, cmd, expect=None):     # mart_agent.Agent가 부르는 이름
        return self.send(cmd)

    def wait_button(self, timeout):
        self.button.clear()
        self.waiting_button = True
        try:
            return self.button.wait(timeout)
        finally:
            self.waiting_button = False


class FakeLink(ArduinoLink):
    """Arduino 없이 개발할 때. 응답 형식은 약속.md 1번과 같다.
    mart_agent.FakeArduino는 버튼을 input()으로 물어서 이 브리지의 입력과 겹치므로 따로 둔다."""

    def __init__(self, light=None):
        self.on_event = None
        self.lock = threading.Lock()
        self.button = threading.Event()
        self.waiting_button = False
        self.light = light if light is not None else random.randint(350, 900)
        log(f"가짜 Arduino 사용 (조도 값 {self.light})")

    def send(self, cmd):
        parts = cmd.split()
        if cmd in ("ON", "OFF"):
            line = f"ACK {cmd}"
        elif cmd == "LIGHT":
            line = f"LIGHT {self.light}"
        elif len(parts) == 2 and parts[0] in ("SERVO", "BUZZ") and parts[1].isdigit():
            lo, hi = (0, 180) if parts[0] == "SERVO" else (1, 5)
            line = f"ACK {cmd}" if lo <= int(parts[1]) <= hi else f"ERR {cmd}"
        else:
            line = f"ERR {cmd}"
        log(f"(가짜) 시리얼 -> {cmd} | <- {line}")
        return line


# ---------------------------------------------------------------- 이벤트 문장 (약속.md 4번)
def scan_sentence(res):
    label, conf = res.get("label"), float(res.get("conf") or 0.0)
    if res.get("lighting") == "dark":
        return "[이벤트] 스캔 실패 어두움"
    if label is None:
        return "[이벤트] 스캔 실패 인식 안 됨"
    if not res.get("reliable"):
        return f"[이벤트] 스캔 실패 신뢰도 낮음 {label} {conf:.2f}"
    return f"[이벤트] 스캔 결과 {label} {conf:.2f}"


# ---------------------------------------------------------------- 브리지
class Bridge:
    def __init__(self, dev, vision, url):
        self.dev, self.vision = dev, vision
        self.event_q = queue.Queue()       # Arduino 이벤트
        self.llm_q = queue.Queue()         # LLM에 넘길 문장 (또는 RESET)
        self.customer = False              # 손님이 있다고 판단했는지
        self.pir_on = False                # 마지막 PIR 상태
        self.arrive_tries = 0              # 도착 다시 확인 남은 횟수
        self.leave_misses = 0              # 이탈 확인 중 카메라에 사람이 없었던 연속 횟수
        self.check_gen = 0                 # PIR이 바뀔 때마다 올라감 (오래된 다시 확인 무시용)
        self.working = 0                   # 처리 중인 일 수 (종료할 때 끝나기를 기다림)
        self.link = self._start_mqtt()
        callbacks = dict(
            on_receipt=lambda text: self.publish("receipt", text),
            on_gate=lambda state: self.publish("gate/state", state))
        # 결제 확인 안내("확인 버튼을 눌러 주세요")를 웹에도 보낸다.
        # on_notify 가 없는 예전 mart_agent.py 에서도 멈추지 않도록, 받을 수 있을 때만 넘긴다.
        if "on_notify" in inspect.signature(mart_agent.Agent.__init__).parameters:
            callbacks["on_notify"] = lambda text: self.publish("report", text)
        self.agent = mart_agent.Agent(url, dev, vision, **callbacks)
        dev.on_event = self.event_q.put    # 시리얼 읽기 스레드에서는 큐에 넣기만 한다
        threading.Thread(target=self._event_worker, daemon=True).start()
        threading.Thread(target=self._llm_worker, daemon=True).start()

    def _start_mqtt(self):
        try:
            import mqtt_link               # 팀원 3 (mqtt/mqtt_link.py)
            return mqtt_link.start(on_command=self.llm_q.put)   # 큐에 넣기만 (약속.md 5번)
        except Exception as e:
            log("MQTT 없이 실행:", e)
            return None

    def publish(self, kind, text):
        log(f"[{kind}] {text}")
        if self.link:
            self.link.publish(kind, text)  # 인터넷이 끊겨도 에러로 멈추지 않음

    # ---- 이벤트 처리 스레드
    def _event_worker(self):
        while True:
            line = self.event_q.get()
            self.working += 1
            try:
                self._handle_event(line)
            except Exception as e:
                log("이벤트 처리 오류:", line, repr(e))
            finally:
                self.working -= 1

    def _handle_event(self, line):
        if line == "BTN PRESSED":
            self._scan()
        elif line == "PIR ON":
            self.pir_on = True
            self.check_gen += 1                  # 진행 중이던 다시 확인은 무효
            self.leave_misses = 0
            if not self.customer:
                self.arrive_tries = ARRIVE_TRIES
                self._check_customer()
        elif line == "PIR OFF":
            self.pir_on = False
            self.check_gen += 1
            self.arrive_tries = 0
            if self.customer:
                self.leave_misses = 0
                self._check_customer()           # PIR OFF만으로 떠났다고 보지 않는다
        elif isinstance(line, tuple) and line[0] == CHECK:
            if line[1] == self.check_gen:        # 오래된 다시 확인은 버린다 (중복 방지)
                self._check_customer()
        # BTN RELEASED 는 쓰지 않는다

    def _recheck_later(self):
        t = threading.Timer(RECHECK_SEC, self.event_q.put, args=((CHECK, self.check_gen),))
        t.daemon = True
        t.start()

    def _check_customer(self):
        """도착: PIR ON + 카메라에 사람.  이탈: PIR OFF + 카메라에 LEAVE_MISSES번 연속 사람 없음."""
        if not self.customer:
            if not self.pir_on or self.arrive_tries <= 0:
                return
            self.arrive_tries -= 1
            p = self.vision.person_present()
            log(f"도착 확인 person_present {p}")
            if p.get("person"):
                self.customer = True
                self.arrive_tries = 0
                self.llm_q.put(RESET)                        # 새 손님: 앞 손님 기록 지우기
                self.llm_q.put("[이벤트] 손님 도착")
            else:
                self._recheck_later()                        # 카메라가 아직 못 봤으면 조금 뒤 다시
            return

        if self.pir_on:                                      # PIR이 다시 켜졌으면 확인 중단
            return
        p = self.vision.person_present()
        log(f"이탈 확인 person_present {p}")
        if p.get("person"):
            self.leave_misses = 0
            log("PIR OFF지만 카메라에 손님이 보임 -> 아직 있음")
            self._recheck_later()
            return
        self.leave_misses += 1
        if self.leave_misses < LEAVE_MISSES:
            self._recheck_later()
            return
        self.customer = False
        self.leave_misses = 0
        log("손님 이탈 (PIR OFF + 카메라에 사람 없음)")
        if self.agent.has_unpaid():
            self.llm_q.put("[이벤트] 미결제 상태로 손님 이탈")
        self.llm_q.put(RESET)                                # 손님이 떠남

    def _scan(self):
        t0 = time.perf_counter()
        reply = self.dev.query("LIGHT", expect=("LIGHT",))
        try:
            light = int(reply.split()[1])
        except (IndexError, ValueError):
            log("조도 값을 읽지 못해 스캔을 건너뜀:", reply)
            return
        res = self.vision.scan_item(light)
        if res.get("label") is not None and res["label"] not in mart_agent.ITEMS:
            res = dict(res, label=None, reliable=False)      # 판매 품목이 아니면 인식 안 됨
        log(f"scan_item(light={light}) {res} (버튼부터 {(time.perf_counter() - t0) * 1000:.0f} ms)")
        self.llm_q.put(scan_sentence(res))

    # ---- LLM 스레드 (agent.handle / reset 은 여기서만)
    def _llm_worker(self):
        while True:
            item = self.llm_q.get()
            self.working += 1
            try:
                if item == RESET:
                    self.agent.reset()
                    log("다음 손님 준비 (agent.reset)")
                    continue
                log("LLM <-", item)
                t0 = time.perf_counter()
                answer = self.agent.handle(item)
                log(f"LLM -> {answer} ({time.perf_counter() - t0:.1f} s)")
                self.publish("report", answer)
            except Exception as e:         # 에러 하나로 LLM 스레드가 죽으면 계산대 전체가 멈춘다
                log("LLM 처리 오류 (다음 입력은 계속 받음):", item, repr(e))
            finally:
                self.working -= 1

    def wait_idle(self, timeout=30):
        """남은 이벤트·LLM 일이 끝날 때까지 기다린다 (결제 확인 대기 15초 포함)."""
        end = time.time() + timeout
        while time.time() < end:
            if self.event_q.empty() and self.llm_q.empty() and self.working == 0:
                return True
            time.sleep(0.1)
        return False

    def close(self):
        if hasattr(self.vision, "close"):
            self.vision.close()            # 카메라 놓기
        if self.link:
            self.link.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080", help="llama-server 주소")
    ap.add_argument("--port", help="예: /dev/ttyACM0 (생략하면 자동 탐색)")
    ap.add_argument("--fake", action="store_true", help="Arduino 없이 가짜 장치 사용")
    ap.add_argument("--real-vision", action="store_true", help="실제 카메라 사용")
    ap.add_argument("--vision-model",
                    default=os.path.join(ROOT, "vision", "engines", "yolo11n_fp16.engine"),
                    help="YOLO 모델 경로 (.engine / .onnx / .pt)")
    ap.add_argument("--camera", default="0", help="카메라 번호")
    args = ap.parse_args()

    if args.fake:
        dev = FakeLink()
    else:
        port = args.port or mart_agent.find_arduino_port()
        if port is None:
            sys.exit("아두이노 포트를 찾지 못했습니다. --port로 지정하거나 --fake로 실행하세요.")
        dev = ArduinoLink(port)

    # 카메라는 여기서 한 번만 연다 (손님 감지와 Agent가 같은 객체를 쓴다)
    vision = mart_agent.make_real_vision(args.vision_model, args.camera) if args.real_vision \
        else mart_agent.FakeVision()

    bridge = Bridge(dev, vision, args.url)
    keys = {"b": "BTN PRESSED", "p": "PIR ON", "o": "PIR OFF"}
    log("시작. 손님 말을 입력하세요" + (" (b=버튼, p=PIR ON, o=PIR OFF)" if args.fake else "")
        + ", 종료는 q 또는 Ctrl+C")
    try:
        for line in sys.stdin:
            text = line.strip().lstrip("﻿")
            if text.lower() == "q":
                break
            if args.fake and text in keys:
                dev.dispatch(keys[text])
                time.sleep(0.2)            # 이벤트가 큐에 들어갈 틈
            elif text:
                bridge.llm_q.put(text)
        bridge.wait_idle()                 # q를 눌러도 처리 중인 일은 끝내고 종료
        time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        log("종료")
        bridge.close()
        sys.stdout.flush()


if __name__ == "__main__":
    main()
