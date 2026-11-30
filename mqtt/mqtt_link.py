"""MQTT 연결 모듈 (약속.md 5번).

팀원 1의 bridge.py가 불러 쓴다. topic 이름은 이 파일 안에만 둔다.

    import mqtt_link
    link = mqtt_link.start(on_command=handle_cmd)   # 앱에서 온 문장을 handle_cmd(text)로 넘김
    link.publish("report", "음료 2개를 담았습니다.")
    link.publish("gate/state", "OPEN")
    link.stop()

단독 실행 (시험용):
    python3 mqtt_link.py --watch              # 모든 topic을 화면에 출력 (앱 대신 확인)
    python3 mqtt_link.py --send "음료 하나"   # cmd topic으로 손님 명령 보내기 (앱 대신)
"""
import argparse
import time
import uuid

import paho.mqtt.client as mqtt

BROKER = "broker.hivemq.com"
PORT = 1883
PREFIX = "aiot-hs/ai-mart-counter/"

# 종류 → retain 여부. 이 목록에 없는 종류는 publish하지 않는다.
KINDS = {"report": False, "receipt": False, "gate/state": True, "status": True}


class Link:
    def __init__(self, on_command=None, broker=BROKER, port=PORT):
        self.on_command = on_command
        self.connected = False
        self.stopping = False
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                  client_id=f"mart-{uuid.uuid4().hex[:8]}")
        # 비정상 종료(전원 차단·네트워크 끊김) 시 브로커가 대신 offline을 발행한다 (LWT)
        self.client.will_set(PREFIX + "status", "offline", qos=1, retain=True)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        # connect_async: 인터넷이 없어도 여기서 멈추지 않고, 연결될 때까지 뒤에서 재시도한다
        self.client.connect_async(broker, port, keepalive=30)
        self.client.loop_start()

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            print("MQTT 연결 실패:", reason_code)
            return
        self.connected = True
        print("MQTT 연결됨")
        client.subscribe(PREFIX + "cmd", qos=1)  # 다시 연결될 때마다 구독도 다시 한다
        client.publish(PREFIX + "status", "online", qos=1, retain=True)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self.connected = False
        if not self.stopping:
            print("MQTT 연결 끊김:", reason_code, "(자동 재연결 시도)")

    def _on_message(self, client, userdata, msg):
        text = msg.payload.decode("utf-8", errors="ignore").strip()
        if not text or not self.on_command:
            return
        try:
            self.on_command(text)  # 여기서 LLM을 직접 돌리지 말고 큐에 넣기만 할 것 (약속.md 5번)
        except Exception as e:
            print("on_command 오류:", e)

    def publish(self, kind, text):
        """kind: report / receipt / gate/state / status. 연결이 없어도 에러로 멈추지 않는다."""
        if kind not in KINDS:
            print(f"MQTT: 모르는 종류 '{kind}' (가능: {', '.join(KINDS)})")
            return False
        try:
            info = self.client.publish(PREFIX + kind, text, qos=1, retain=KINDS[kind])
            return info.rc == mqtt.MQTT_ERR_SUCCESS
        except Exception as e:
            print("MQTT publish 실패:", e)
            return False

    def stop(self):
        """정상 종료: offline을 남기고 끊는다."""
        self.stopping = True
        try:
            if self.connected:
                self.client.publish(PREFIX + "status", "offline", qos=1, retain=True).wait_for_publish(2)
            self.client.disconnect()
        except Exception:
            pass
        self.client.loop_stop()


def start(on_command=None, broker=BROKER, port=PORT):
    return Link(on_command, broker, port)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true", help="모든 topic 출력")
    parser.add_argument("--send", help="cmd topic으로 보낼 문장")
    parser.add_argument("--broker", default=BROKER)
    args = parser.parse_args()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"mart-test-{uuid.uuid4().hex[:8]}")
    client.connect(args.broker, PORT, keepalive=30)
    client.loop_start()
    if args.send:
        client.publish(PREFIX + "cmd", args.send, qos=1).wait_for_publish(5)
        print("보냄:", args.send)
    if args.watch:
        client.on_message = lambda c, u, m: print(
            f"{m.topic[len(PREFIX):]:<11} {'(retain) ' if m.retain else ''}{m.payload.decode('utf-8', 'ignore')}")
        client.subscribe(PREFIX + "#")
        print("수신 대기 중 (Ctrl+C로 종료)")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    client.loop_stop()
    client.disconnect()


if __name__ == "__main__":
    main()
