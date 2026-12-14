# 무인 마트 계산대 (ai-mart-counter)

Jetson Orin Nano에서 파인튜닝한 소형 LLM(Qwen3 0.6B)이 YOLO 인식 결과·센서 이벤트·손님 말을 종합해 함수 호출로 장바구니·결제·부저·출구 차단봉을 제어하는 무인 마트 계산대이다. (지능형 IoT 통신시스템 2026 기말 프로젝트)

- 시연 영상: (추가 예정)
- 학습한 LLM 모델: [Releases `model-final`](https://github.com/ehfpalrrrr/ai-mart-counter/releases/tag/model-final)
- 사진 test 세트: 샘플은 `vision/test_images/` (품목별 3장), 전체는 팀원 공용 드라이브 https://drive.google.com/drive/folders/11WPE12CZ-hOq5EwIIyXk-UmOv0Uf-yBw?usp=sharing

---

## 1. 시스템 구성

- Jetson 모델 / JetPack 버전: Jetson Orin Nano / JetPack 6.x (정확한 버전 기입 필요: `cat /etc/nv_tegra_release`)

```
 [휴대폰 앱] ──MQTT cmd──┐
                         ▼
 [Arduino Uno] ──시리얼── [Jetson Orin Nano: bridge.py] ──MQTT report·receipt·gate/state──▶ [휴대폰 앱]
  버튼·PIR·CdS             ├─ llm/mart_agent.py   LLM 오케스트레이터 (함수 호출, 장바구니·결제)  ◀── llama-server
  서보·부저·LED            └─ vision/vision.py    전문가 모델 (USB 카메라 + YOLO11, 품목·사람 인식)
```

### LLM 오케스트레이터와 전문가 모델

| 구성 | 역할 |
| --- | --- |
| LLM 오케스트레이터 | Qwen3 0.6B + LoRA 파인튜닝, llama-server로 Jetson에서 실행 (네트워크 불필요). 손님 말과 이벤트 문장을 받아 아래 함수 중 하나를 고르고, 결과를 한국어로 안내 |
| 전문가 모델 | YOLO11 (COCO), TensorRT. 계산대에 올린 품목과 손님(사람)을 인식 |

LLM에 제공하는 함수 (`약속.md` 4번). LLM이 준 인자는 실행 전에 Python이 다시 검사한다.

| 함수 | 하는 일 |
| --- | --- |
| `scan_item()` | CdS 조도를 읽고 카메라로 올려진 물건 인식 |
| `add_item(name, qty)` | 장바구니에 담기 (수량 1~5) |
| `remove_item(name, qty)` | 장바구니에서 빼기 (수량 1~5) |
| `get_cart()` | 담긴 품목과 합계 확인 |
| `checkout()` | 합계 안내 → 확인 버튼 15초 대기 → 차단봉 열기(3초 뒤 닫기), LED, 영수증 |
| `buzz(times)` | 부저 1~5번 |
| `clear_cart()` | 장바구니 비우기 |

- 결제는 사람이 확인 버튼을 눌러야 끝난다 (Human-in-the-loop). 실제 결제 대신 버튼으로 결제한 것으로 본다.
- 판매 품목은 `items.json`의 5개이다: 칫솔(`toothbrush`), 가위(`scissors`), 컵(`cup`), 넥타이(`tie`), 마우스(`mouse`).

### 센서·액추에이터와 핀 연결표

| 부품 | 종류 | Arduino 핀 | 연결 | 하는 일 |
| --- | --- | --- | --- | --- |
| 버튼 | 입력 | D6 | 한 다리 D6, 다른 다리 GND (내부 풀업) | 스캔 요청, 결제 확인 (30 ms 디바운스) |
| PIR 인체감지 HC-SR501 | 입력 | D2 | VCC 5V, OUT D2, GND | 손님 도착·이탈 감지 |
| 조도센서 CdS | 입력 | A0 | 5V – CdS – A0 – 10kΩ – GND | 스캔 전 밝기 확인 (어두우면 스캔 실패) |
| 서보 SG90 | 출력 | D9 | 갈색 GND, 빨강 5V, 주황 D9 | 출구 차단봉 열기·닫기 |
| 능동 부저 | 출력 | D8 | + D8, − GND | 경고음 1~5번 |
| LED | 출력 | D7 | D7 – 330Ω – LED – GND | 결제 완료 표시 |

- 보드: Arduino Uno, USB 시리얼 115200. 스케치는 `arduino/mart_counter/mart_counter.ino` (라이브러리: Servo).
- 브레드보드 전원줄이 가운데서 끊긴 보드는 +끼리, −끼리 점퍼로 이어야 한다.
- PIR은 켠 뒤 약 1분 기다려야 안정된다. 뒤의 Tx 나사로 유지 시간, Sx 나사로 감지 거리를 조절한다.
- 서보 받침과 PIR 받침은 나사 없이 끼우는 3D 출력물을 쓴다.

### 통신

| 구간 | 방식 | 내용 |
| --- | --- | --- |
| Jetson ↔ Arduino | USB 시리얼 115200 | 명령·응답·이벤트 형식은 `약속.md` 1번 |
| Jetson ↔ 휴대폰 앱 | MQTT (`broker.hivemq.com:1883`, topic 앞부분 `aiot-hs/ai-mart-counter/`) | 아래 표 |
| Jetson 내부 | llama-server HTTP (`localhost:8080`, OpenAI 호환) | LLM 호출 |

| topic | 방향 | 내용 |
| --- | --- | --- |
| `cmd` | 앱 → Jetson | 손님 명령 문장 |
| `report` | Jetson → 앱 | LLM 안내 문장 |
| `receipt` | Jetson → 앱 | 영수증 |
| `gate/state` | Jetson → 앱 | 차단봉 `OPEN` / `CLOSED` (retain) |
| `status` | Jetson → 앱 | `online` / `offline` (retain, 비정상 종료 시 LWT로 `offline`) |

## 2. 디렉터리 구조

```
ai-mart-counter/
├─ README.md
├─ 약속.md               팀원 간 약속 (시리얼 명령, 검출 결과 형식, LLM 함수, 이벤트 문장, MQTT, test 세트 형식)
├─ items.json            판매 품목 (코드, 이름, 가격, 별칭)
├─ arduino/              Arduino 스케치
├─ bridge/               메인 앱: 시리얼·카메라·LLM·MQTT 연결
├─ vision/               전문가 모델: 카메라·YOLO 인식, ONNX·TensorRT 변환, 측정
│  └─ test_images/           사진 test 세트 샘플 (품목별 3장, 전체는 드라이브)
├─ llm/                  LLM 오케스트레이터
│  ├─ mart_agent.py          함수 정의·실행, 장바구니·결제, Arduino·카메라 연결
│  ├─ fc_b_tools_api.py      에이전트 루프 (수업 코드)
│  ├─ fc_a_prompt_json.py    〃
│  ├─ start_server.sh        llama-server 켜기·끄기 (수업 스크립트 + ft-mart)
│  ├─ make_train_data_mart.py  학습 데이터 생성기
│  ├─ Finetune_Colab_mart.ipynb  Colab LoRA 학습 → GGUF 변환
│  ├─ fc_eval_mart.py        test 세트 채점
│  └─ eval_set.jsonl         LLM test 세트 200문항
└─ mqtt/
   └─ mqtt_link.py           MQTT 연결 모듈
```

## 3. 전문가 모델 준비

(팀원 2 작성 예정)

## 4. LLM Fine-tuning (Colab)

- 노트북: `llm/Finetune_Colab_mart.ipynb` — [Open in Colab](https://colab.research.google.com/github/ehfpalrrrr/ai-mart-counter/blob/main/llm/Finetune_Colab_mart.ipynb)

### 데이터셋 위치·형식

| 데이터 | 위치 | 형식 |
| --- | --- | --- |
| 학습 데이터 1,500개 | 노트북 ② 셀이 `llm/make_train_data_mart.py`로 생성 (`train.jsonl`) | 한 줄에 `{"messages": [system, user, (assistant 함수 호출, tool 결과)…, 정답 assistant]}` |
| test 세트 200문항 | `llm/eval_set.jsonl` | 한 줄에 `{"text": 입력 문장, "expect": [첫 함수 호출]}`, 호출이 없어야 정답이면 `[]` (`약속.md` 7번) |

- 학습 데이터는 `items.json`의 품목·별칭으로 여러 말투의 손님 말과 이벤트 문장을 만들고, 정답 함수 호출은 `약속.md` 4번 규칙을 따른다. 담기·빼기·합계·결제·스캔·부저·비우기, 범위 밖 수량, 판매하지 않는 품목, 잡담·없는 기능(호출 불필요 사례), 앞 대화가 붙은 경우를 섞는다.
- test 세트와 같은 손님 문장은 학습 데이터에서 자동으로 뺀다.

### 실행 순서

1. Colab에서 노트북 열기 → `런타임 → 런타임 유형 변경 → L4 GPU` (T4는 메모리 부족)
2. ① 셀의 `REPO_URL`은 이 저장소 주소로 되어 있다 → `런타임 → 모두 실행`
3. 셀 순서: ① 준비(저장소 clone) → ② 학습 데이터 생성 → ③ 학습 전 정확도 → ④ LoRA 학습 → ⑤ 학습 후 정확도·저장 → ⑥ GGUF(Q8_0) 변환 → ⑦ 다운로드

학습 설정: Qwen/Qwen3-0.6B, LoRA r=16 · α=32 · dropout 0.05 (q·k·v·o·gate·up·down), lr 2e-4, 2 epoch, 마지막 assistant 출력에만 loss. 최종 모델은 L4에서 BATCH 1 × ACCUM 16으로 약 15분 학습했다.

### GGUF 파일 다운로드·Jetson 전송

- 노트북 마지막 셀이 `qwen3-0.6b-mart-Q8_0.gguf`(약 610 MB)를 PC로 내려받는다.
- 최종 모델은 GitHub Releases `model-final`에 올려 두었다. Jetson에서 바로 받는다.

```bash
mkdir -p ~/models
wget -O ~/models/qwen3-0.6b-mart-Q8_0.gguf https://github.com/ehfpalrrrr/ai-mart-counter/releases/download/model-final/qwen3-0.6b-mart-Q8_0.gguf
```

## 5. Jetson 환경 설치

```bash
git clone https://github.com/ehfpalrrrr/ai-mart-counter.git
cd ai-mart-counter
pip3 install requests pyserial paho-mqtt    # LLM·시리얼·MQTT
```

- 전문가 모델 의존성: (팀원 2 작성 예정)
- llama-server: Docker 이미지 `ghcr.io/nvidia-ai-iot/llama_cpp:r36.4-tegra-aarch64-cu126-22.04`. `llm/start_server.sh`가 아래 옵션으로 실행한다.
  - `--jinja -c 8192 -ngl 99 --port 8080 --reasoning-budget 0` (Qwen3의 생각 단계 끔, 모든 층 GPU)
  - 모델 파일 위치: `~/models/qwen3-0.6b-mart-Q8_0.gguf` (컨테이너 안 `/models`)

```bash
cd ~/ai-mart-counter/llm
chmod +x start_server.sh
./start_server.sh ft-mart       # 학습한 모델 (끄기: ./start_server.sh stop)
./start_server.sh qwen3-0.6b    # 학습 전 모델 (비교용, 처음 실행 때 자동으로 내려받음)
```

## 6. 실행 방법

1. llama-server 켜기: `llm/start_server.sh ft-mart` (5절)
2. 전문가 모델 준비: (팀원 2 작성 예정)
3. 메인 앱 `bridge/bridge.py` 실행: 3. 메인 앱 `bridge/bridge.py` 실행 (llama-server가 켜진 상태에서, 저장소 맨 위에서 실행)

```bash
cd ~/ai-mart-counter
python3 bridge/bridge.py --port /dev/ttyACM0 --real-vision   # Arduino + 카메라 + LLM 전부 실제
python3 bridge/bridge.py --port /dev/ttyACM0                 # Arduino만 실제, 카메라는 가짜
python3 bridge/bridge.py --fake                              # Arduino·카메라 없이 (b=버튼, p=PIR ON, o=PIR OFF)
```

| 옵션 | 내용 | 기본값 |
| --- | --- | --- |
| `--port` | Arduino 시리얼 포트 | 생략하면 자동 탐색 |
| `--fake` | Arduino 없이 가짜 장치 사용 | |
| `--real-vision` | 실제 카메라 + YOLO 사용 | |
| `--vision-model` | YOLO 모델 경로 (`.engine`이면 TensorRT로 실행) | `vision/engines/yolo11n_fp16.engine` |
| `--camera` | 카메라 번호 | `0` |
| `--url` | llama-server 주소 | `http://localhost:8080` |

- 시작하면 `아두이노: READY`, `TensorRT 엔진 (GPU)`, `MQTT 연결됨`이 뜨는지 확인한다.
- 손님 말은 웹페이지(cmd)로 보내거나 이 터미널에 직접 입력한다 (예: `결제할게`). 인터넷이 없을 때도 터미널 입력으로 동작한다.
- 끄기: `q` 또는 `Ctrl+C`


LLM만 따로 시험할 때 (Arduino·카메라 없이):

```bash
cd ~/ai-mart-counter/llm
python3 mart_agent.py --fake
```

| 옵션 | 뜻 |
| --- | --- |
| `--fake` | Arduino 대신 가짜 장치 (결제 버튼은 터미널에서 `y`) |
| `--port /dev/ttyACM0` | 실제 Arduino (생략하면 자동 탐색) |
| `--real-vision` | 실제 카메라와 YOLO 사용. 옵션이 없으면 가짜 카메라 |
| `--vision-model 경로` | YOLO 모델 (기본 `vision/engines/yolo11n_fp16.engine`) |
| `--camera 0` | 카메라 번호 |

입력 예: `칫솔 두 개 담아줘`, `얼마야?`, `결제할게`, `[이벤트] 스캔 결과 mouse 0.88`. `reset`은 대화·장바구니 초기화, `q`는 종료이다.

MQTT만 확인할 때 (휴대폰 앱 대신):

```bash
python3 mqtt/mqtt_link.py --watch              # 모든 topic 보기
python3 mqtt/mqtt_link.py --send "결제할게"    # cmd로 명령 보내기
```

## 7. 검증 방법

### 테스트 시나리오

| 입력 (센서 조건 / 명령) | 전문가 모델 결과 | 기대 함수 호출 | 기대 동작 |
| --- | --- | --- | --- |
| PIR ON + 카메라에 사람 | `person: True` → `[이벤트] 손님 도착` | 없음 | 인사·사용 안내 |
| 마우스를 올리고 버튼, 밝음 | `mouse`, 신뢰도 높음 → `[이벤트] 스캔 결과 mouse 0.91` | `add_item(mouse, 1)` | 장바구니에 담고 합계 안내 |
| 물건을 올리고 버튼, 어두움 (CdS 낮음) | `lighting: dark` → `[이벤트] 스캔 실패 어두움` | `buzz(1)` | 부저 1번, 밝게 하고 다시 올려 달라고 안내 |
| 물건을 올리고 버튼, 신뢰도 낮음 | `reliable: False` → `[이벤트] 스캔 실패 신뢰도 낮음 cup 0.52` | `buzz(1)` | 부저 1번, 다시 올려 달라고 안내 |
| "칫솔 두 개 담아줘" | — | `add_item(toothbrush, 2)` | 장바구니에 담고 합계 안내 |
| "컵 20개 담아줘" | — | `add_item(cup, 20)` | Python이 거부, 1~5개만 가능하다고 안내 |
| "라면 담아줘" | — | 없음 | 판매하지 않는 상품이라고 안내 |
| "결제할게" → 확인 버튼 | — | `checkout()` | 차단봉 열림 → 3초 뒤 닫힘, LED, 영수증 MQTT 발행 |
| 결제 전 PIR OFF + 카메라에 사람 없음 | `person: False` → `[이벤트] 미결제 상태로 손님 이탈` | `buzz(3)` | 부저 3번, 결제 안내 |

### 튜닝 전후 비교

```bash
cd ~/ai-mart-counter/llm
./start_server.sh qwen3-0.6b && python3 fc_eval_mart.py --tag base       # 학습 전
./start_server.sh ft-mart    && python3 fc_eval_mart.py --tag ft-final   # 학습 후
```

test 세트 200문항의 첫 함수 호출을 채점하고, 결과를 `results_<tag>.json`에 저장한다. 기대 결과 (Jetson Orin Nano, Q8_0, 2026-12-07 측정):

| 모델 | 정확도 | no_call | wrong_tool | wrong_args | unwanted_call | 평균 응답 |
| --- | --- | --- | --- | --- | --- | --- |
| 학습 전 Qwen3 0.6B | 101/200 = **50.5%** | 8 | 60 | 14 | 17 | 0.52 s |
| 학습 후 (LoRA) | 185/200 = **92.5%** | 0 | 7 | 3 | 5 | 0.59 s |

- LLM 생성 속도: 약 43~50 tokens/s (학습 후 모델, llama-server 로그의 `eval time`, 2026-12-10). 확인: `docker logs fc_llm 2>&1 | grep "eval time"`
- 측정 중 발견: 도구 설명(JSON Schema)에 수량 범위(`minimum`/`maximum`)를 넣으면 llama-server가 출력 숫자를 범위 안으로 잘라 냈다("컵 20개" → `qty 2`). 범위는 설명 문구로만 남기고 검사는 Python이 하도록 바꿔 86.5% → 92.5%가 됐다.
- 남은 오답: 특정 품목 가격·속성 질문("마우스 얼마야?", "이 마우스 무선이야?")에 물건을 담는 경우, 두 가지를 한 번에 요청하는 경우, 극단적 수량(50, -1).

### FP32/FP16/INT8 정밀도별 추론 지연시간

(팀원 2 작성 예정)

## 8. 팀원 및 역할

| 팀원 | 담당 역할 (구체적 작업·산출물) |
| --- | --- |
| 팀원 1 | 하드웨어 구성·배선(버튼, PIR, CdS, 서보, 부저, LED)과 Arduino 스케치(`arduino/mart_counter/mart_counter.ino`), 메인 앱 `bridge/bridge.py`(시리얼·카메라·LLM·MQTT 연결, PIR+카메라 센서 융합, 결제 안내 웹 전송, 시리얼 자동 재연결), 계산대 모형·설계도와 3D 출력물(서보·PIR 받침, 차단봉), Arduino 단위 시험과 전체 루프 통합 시험 |
| 팀원 2 | (팀원 2 작성 예정) |
| 팀원 3 | LLM 함수·프롬프트 설계와 에이전트(`llm/mart_agent.py`), 학습 데이터 생성기(`make_train_data_mart.py`), Colab LoRA 파인튜닝 노트북·GGUF 배포, Jetson 튜닝 전후 평가(`fc_eval_mart.py`), MQTT 모듈(`mqtt/mqtt_link.py`), GitHub 저장소 관리·README |
| 공동 | 사진 test 세트 촬영 (3명) |
