// mart_counter.ino — 무인 마트 계산대 Arduino 스케치 (팀원 1)
// Lab.1 배선 그대로 + D8 능동 부저, D2 PIR 추가
// 프로토콜은 저장소의 약속.md 1번을 따른다.
//
// 부팅이 끝나면 READY
// 명령 (줄바꿈으로 끝남, baud 115200)
//   ON / OFF          -> ACK ON / ACK OFF
//   LIGHT             -> LIGHT <0~1023>
//   SERVO <0~180>     -> ACK SERVO <각도>   (범위 밖: ERR SERVO <값>)
//   BUZZ <1~5>        -> ACK BUZZ <횟수>    (범위 밖: ERR BUZZ <값>)
//   그 외             -> ERR <받은 문자열>
// 요청 없이 보내는 이벤트
//   BTN PRESSED / BTN RELEASED (디바운싱 30 ms), PIR ON / PIR OFF

#include <Servo.h>

const int PIN_PIR    = 2;
const int PIN_SW     = 6;   // 버튼 (INPUT_PULLUP, 누르면 LOW)
const int PIN_LED    = 7;
const int PIN_BUZZER = 8;   // 능동 부저
const int PIN_SERVO  = 9;
const int PIN_LIGHT  = A0;

const unsigned long DEBOUNCE_MS = 30;      // 약속.md 1번
const unsigned long PIR_STABLE_MS = 200;   // PIR 값이 이 시간 동안 유지돼야 이벤트 발송

Servo gate;
String buf;

// 버튼 디바운싱
int btnStable = HIGH, btnLastRead = HIGH;
unsigned long btnChangedAt = 0;

// PIR 상태
int pirStable = LOW, pirLastRead = LOW;
unsigned long pirChangedAt = 0;

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_SW, INPUT_PULLUP);
  pinMode(PIN_PIR, INPUT);
  gate.attach(PIN_SERVO);
  gate.write(0);              // 차단봉 닫힘
  Serial.println("READY");    // 약속.md 1번: 부팅이 끝나면 READY
}

bool parseInt(const String& s, long& out) {
  if (s.length() == 0) return false;
  for (unsigned int i = 0; i < s.length(); i++) {
    if (!isDigit(s[i]) && !(i == 0 && s[i] == '-')) return false;
  }
  out = s.toInt();
  return true;
}

// 부저: delay() 없이 millis()로 울린다. 울리는 동안에도 버튼·PIR을 계속 읽기 위해서다.
const unsigned long BUZZ_MS = 120;
int buzzLeft = 0;              // 남은 ON/OFF 단계 수 (한 번 울림 = 2단계)
unsigned long buzzAt = 0;

void buzz(int times) {
  buzzLeft = times * 2 - 1;    // ON, OFF, ON, ... 마지막 ON 다음 OFF로 끝
  digitalWrite(PIN_BUZZER, HIGH);
  buzzAt = millis();
}

void updateBuzzer() {
  if (buzzLeft > 0 && millis() - buzzAt >= BUZZ_MS) {
    buzzLeft--;
    buzzAt = millis();
    digitalWrite(PIN_BUZZER, (buzzLeft % 2 == 1) ? HIGH : LOW);   // 남은 단계가 홀수면 ON
  }
}

void handleCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd == "ON") {
    digitalWrite(PIN_LED, HIGH);
    Serial.println("ACK ON");
  } else if (cmd == "OFF") {
    digitalWrite(PIN_LED, LOW);
    Serial.println("ACK OFF");
  } else if (cmd == "LIGHT") {
    Serial.print("LIGHT ");
    Serial.println(analogRead(PIN_LIGHT));
  } else if (cmd.startsWith("SERVO ")) {
    String arg = cmd.substring(6); arg.trim();
    long v;
    if (parseInt(arg, v) && v >= 0 && v <= 180) {
      gate.write((int)v);
      Serial.print("ACK SERVO "); Serial.println(v);
    } else {
      Serial.print("ERR SERVO "); Serial.println(arg);
    }
  } else if (cmd.startsWith("BUZZ ")) {
    String arg = cmd.substring(5); arg.trim();
    long v;
    if (parseInt(arg, v) && v >= 1 && v <= 5) {
      Serial.print("ACK BUZZ "); Serial.println(v);   // ACK 먼저 보내고 소리
      buzz((int)v);
    } else {
      Serial.print("ERR BUZZ "); Serial.println(arg);
    }
  } else {
    Serial.print("ERR "); Serial.println(cmd);
  }
}

void readSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      handleCommand(buf);
      buf = "";
    } else if (buf.length() < 32) {
      buf += c;
    }
  }
}

void checkButton() {
  int r = digitalRead(PIN_SW);
  if (r != btnLastRead) { btnLastRead = r; btnChangedAt = millis(); }
  if (millis() - btnChangedAt > DEBOUNCE_MS && r != btnStable) {
    btnStable = r;
    Serial.println(btnStable == LOW ? "BTN PRESSED" : "BTN RELEASED");
  }
}

void checkPir() {
  int r = digitalRead(PIN_PIR);
  if (r != pirLastRead) { pirLastRead = r; pirChangedAt = millis(); }
  if (millis() - pirChangedAt > PIR_STABLE_MS && r != pirStable) {
    pirStable = r;
    Serial.println(pirStable == HIGH ? "PIR ON" : "PIR OFF");
  }
}

void loop() {
  readSerial();
  checkButton();
  checkPir();
  updateBuzzer();
}
