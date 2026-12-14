# 무인 마트 계산대 (ai-mart-counter)

Jetson Orin Nano에서 파인튜닝한 소형 LLM(Qwen3 0.6B)이 YOLO 인식 결과·센서 이벤트·손님 말을 종합해 함수 호출로 장바구니·결제·부저·출구 차단봉을 제어하는 무인 마트 계산대이다. (지능형 IoT 통신시스템 2026 기말 프로젝트)

- 시연 영상: https\://drive.google.com/file/d/15oxU22iEtbbHWTcXSlTaULvosQXZkUh3/view?usp=sharing  
- 학습한 LLM 모델: [Releases `model-final`](https://github.com/ehfpalrrrr/ai-mart-counter/releases/tag/model-final)  
- 사진 test 세트: 샘플은 `vision/test_images/` (품목별 3장), 전체는 팀원 공용 드라이브 [https\://drive.google.com/drive/folders/11WPE12CZ-hOq5EwIIyXk-UmOv0Uf-yBw?usp=sharing](https://drive.google.com/drive/folders/11WPE12CZ-hOq5EwIIyXk-UmOv0Uf-yBw?usp=sharing)

---

## 1\. 시스템 구성

- Jetson 모델 / JetPack 버전: Jetson Orin Nano / JetPack 6.2 (L4T R36.4.7, `cat /etc/nv_tegra_release`로 확인)

```mermaid
flowchart LR
    web["노트북 웹페이지<br/>(HiveMQ WebSocket Client)"]
    arduino["Arduino Uno<br/>입력: 버튼, PIR, CdS<br/>출력: 서보, 부저, LED"]
    subgraph jetson["Jetson Orin Nano"]
        bridge["bridge/bridge.py<br/>메인 앱"]
        agent["llm/mart_agent.py<br/>LLM 오케스트레이터<br/>함수 호출, 장바구니, 결제"]
        llm["llama-server<br/>Qwen3 0.6B (파인튜닝)"]
        vision["vision/vision.py<br/>전문가 모델<br/>USB 카메라 + YOLO11 (TensorRT)"]
    end
    web -->|"MQTT cmd"| bridge
    bridge -->|"MQTT report, receipt, gate/state"| web
    arduino <-->|"USB 시리얼"| bridge
    bridge --> agent
    bridge --> vision
    agent --> llm
```

&nbsp;

### LLM 오케스트레이터와 전문가 모델

| 구성 | 역할 |
| :---- | :---- |
| LLM 오케스트레이터 | Qwen3 0.6B \+ LoRA 파인튜닝, llama-server로 Jetson에서 실행 (네트워크 불필요). 손님 말과 이벤트 문장을 받아 아래 함수 중 하나를 고르고, 결과를 한국어로 안내 |
| 전문가 모델 | YOLO11 (COCO), TensorRT. 계산대에 올린 품목과 손님(사람)을 인식. `.engine`은 `llm/mart_agent.py`가 tensorrt \+ pycuda로 직접 실행한다 (GPU, torch 불필요) |

LLM에 제공하는 함수 (`약속.md` 4번). LLM이 준 인자는 실행 전에 Python이 다시 검사한다.

| 함수 | 하는 일 |
| :---- | :---- |
| `scan_item()` | CdS 조도를 읽고 카메라로 올려진 물건 인식 |
| `add_item(name, qty)` | 장바구니에 담기 (수량 1\~5) |
| `remove_item(name, qty)` | 장바구니에서 빼기 (수량 1\~5) |
| `get_cart()` | 담긴 품목과 합계 확인 |
| `checkout()` | 합계 안내 → 확인 버튼을 최대 15초 기다림 → 눌리면 차단봉 열기(3초 뒤 닫기), LED, 영수증. 안 눌리면 결제 안 함 |
| `buzz(times)` | 부저 1\~5번 |
| `clear_cart()` | 장바구니 비우기 |

- 결제는 사람이 확인 버튼을 눌러야 끝난다 (Human-in-the-loop). 실제 결제 대신 버튼으로 결제한 것으로 본다.  
- 판매 품목은 `items.json`의 5개이다: 칫솔(`toothbrush`), 가위(`scissors`), 컵(`cup`), 넥타이(`tie`), 마우스(`mouse`).

### 센서·액추에이터와 핀 연결표

&nbsp;

| 부품 | 종류 | Arduino 핀 | 연결 | 하는 일 |
| :---- | :---- | :---- | :---- | :---- |
| 버튼 | 입력 | D6 | 한 다리 D6, 다른 다리 GND (내부 풀업) | 스캔 요청, 결제 확인 (30 ms 디바운스) |
| PIR 인체감지 HC-SR501 | 입력 | D2 | VCC 5V, OUT D2, GND (보드 글씨 기준) | 손님 도착·이탈 감지 |
| 조도센서 CdS | 입력 | A0 | 5V – CdS – A0 – 10kΩ – GND | 스캔 전 밝기 확인 (어두우면 스캔 실패) |
| 서보 SG90 | 출력 | D9 | 갈색 GND, 빨강 5V, 주황 D9 | 출구 차단봉 열기·닫기 |
| 능동 부저 | 출력 | D8 | \+ D8, − GND | 경고음 1\~5번 |
| LED | 출력 | D7 | D7 – 330Ω – LED – GND | 결제 완료 표시 |

&nbsp;

&nbsp;

### 통신

| 구간 | 방식 | 내용 |
| :---- | :---- | :---- |
| Jetson ↔ Arduino | USB 시리얼 115200 | 명령·응답·이벤트 형식은 `약속.md` 1번 |
| Jetson ↔ 노트북 웹페이지 | MQTT (`broker.hivemq.com:1883`, topic 앞부분 `aiot-hs/ai-mart-counter/`) | 아래 표 |
| Jetson 내부 | llama-server HTTP (`localhost:8080`, OpenAI 호환) | LLM 호출 |

&nbsp;

| topic | 방향 | 내용 |
| :---- | :---- | :---- |
| `cmd` | 웹페이지 → Jetson | 손님 명령 문장 |
| `report` | Jetson → 웹페이지 | LLM 안내 문장, 결제 확인 버튼 안내 |
| `receipt` | Jetson → 웹페이지 | 영수증 |
| `gate/state` | Jetson → 웹페이지 | 차단봉 `OPEN` / `CLOSED` (retain) |
| `status` | Jetson → 웹페이지 | `online` / `offline` (retain, 비정상 종료 시 LWT로 `offline`) |

노트북 브라우저에서 [HiveMQ WebSocket Client](https://www.hivemq.com/demos/websocket-client/)를 연다. Host `mqtt-dashboard.com`, Port `8884`, SSL 체크 → Connect → Subscribe `aiot-hs/ai-mart-counter/#` → Publish topic `aiot-hs/ai-mart-counter/cmd`에 손님 말을 보낸다.

## 2\. 디렉터리 구조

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

## 3\. 전문가 모델 준비

### 모델 및 인식 대상

* 모델: YOLO11n (COCO 사전 학습 모델)  
* 입력 이미지 크기: 640 × 640  
* 실행 환경: Jetson Orin Nano, JetPack 6.2, TensorRT 10.3.0  
* 상품 인식 대상: 칫솔(toothbrush), 가위(scissors), 컵(cup), 넥타이(tie), 마우스(mouse)  
* 고객 인식 대상: 사람(person)

### 모델 다운로드 및 ONNX 변환

YOLO11n 사전 학습 모델(yolo11n.pt)을 ONNX 형식으로 변환하여 TensorRT 엔진 생성에 사용하였다.

* 사전 학습 모델 다운로드: [https\://github.com/ultralytics/assets/releases](https://github.com/ultralytics/assets/releases)  
* ONNX 모델 위치: `vision/models/yolo11n.onnx`

프로젝트 최상위 디렉터리에서 다음 명령어를 실행하여 ONNX 모델을 생성한다.

```
python3 vision/export_onnx.py
```

변환된 ONNX 모델은 GitHub 저장소의 `vision/models/`에 포함되어 있으므로, 기존 ONNX 파일을 사용하는 경우 변환 과정을 생략할 수 있다.

### INT8 캘리브레이션

INT8 양자화 과정에서 발생하는 정확도 손실을 줄이기 위해 총 300장의 캘리브레이션 이미지를 사용하였다.

* 캘리브레이션 이미지 수: 300장  
* 캘리브레이션 이미지 위치: `vision/calib_images/`  
* 캘리브레이션 이미지 다운로드: https\://drive.google.com/drive/folders/1ko8aMMPbUuXbKhyqp57WbscewatGgvJi?usp=sharing  
* 캘리브레이션 캐시 위치: `vision/models/int8_calib.cache`

캘리브레이션 이미지는 파일 용량으로 인해 GitHub 저장소에 포함하지 않았으며, Google Drive를 통해 별도로 제공한다.

다운로드한 이미지를 `vision/calib_images/`에 배치한 후 다음 명령어를 실행하여 INT8 캘리브레이션 캐시를 생성한다.

```
python3 vision/make_int8_calib.py --onnx   vision/models/yolo11n.onnx --calib-dir vision/calib_images
```

TensorRT 엔진 생성

YOLO11n 모델을 ONNX 형식으로 변환한 후 Jetson에서 FP32, FP16, INT8 정밀도의 TensorRT 엔진을 생성하였다.

다음 명령어를 실행하여 정밀도별 TensorRT 엔진을 생성한다.

```
bash vision/build_engines.sh
```

&nbsp;

| 정밀도 | 엔진 파일명 | 파일 크기 |
| :---- | :---- | :---- |
| FP32 | yolo11n\_fp32.engine | 13 MB |
| FP16 | yolo11n\_fp16.engine | 8.4 MB |
| INT8 | yolo11n\_int8.engine | 5.3 MB |

* 엔진 저장 위치: `vision/engines/`

TensorRT 엔진 파일(.engine)은 .gitignore에 의해 GitHub 저장소에 포함되지 않으므로, 위의 명령어를 사용하여 Jetson 환경에서 직접 생성해야 한다.

### 상품 및 고객 인식 로직

| 구분 | 내용 |
| :---- | :---- |
| scan\_item() | 상품 인식 영역 내 판매 품목 검출 |
| person\_present() | 고객 인식 영역 내 사람 존재 여부 판단 |
| ROI | 상품 인식 영역과 고객 인식 영역 분리 |
| 상품 인식 신뢰도 기준 | 0.6 |
| 조도 기준값 | 150 |
| Debounce | 기본 3프레임 |

조도가 낮거나 상품 인식 신뢰도가 부족한 경우 스캔 실패로 판단하여 잘못된 상품이 장바구니에 추가되는 것을 방지하도록 구성하였다.

손님(person) 인식은 `llm/mart_agent.py`에서 손님 영역 화면 위쪽 50%, 신뢰도 0.45로 따로 판단한다. 카메라 각도에서 사람 중심이 0.35\~0.44로 검출되어 12월 14일에 조정하였으며, 상품 스캔 신뢰도 기준 0.6은 그대로 유지하였다.

### 테스트 데이터

테스트 데이터는 판매 품목 5종에 대해 각각 3장씩 총 15장의 이미지로 구성하였다. 동일한 테스트 이미지를 사용하여 정밀도별 상품 인식 정확도를 비교하였다.

| 상품 클래스 | 이미지 수 |
| :---- | :---- |
| 칫솔(toothbrush) | 3장 |
| 가위(scissors) | 3장 |
| 컵(cup) | 3장 |
| 넥타이(tie) | 3장 |
| 마우스(mouse) | 3장 |
| **합계** | **15장** |

상품 인식 정확도 평가는 GitHub 저장소의 `vision/test_images/`에 포함된 테스트 이미지 15장을 사용하여 수행하였다. 정확도 평가용 테스트 이미지 15장과 INT8 양자화에 사용한 캘리브레이션 이미지 300장은 별도로 구분된다.

* 테스트 데이터 위치: `vision/test_images/`  
* ONNX 모델 위치: `vision/models/yolo11n.onnx`  
* 최종 사용 모델: `vision/engines/yolo11n_fp16.engine`

FP32, FP16, INT8 모델의 상품 인식 정확도, 추론 지연시간, 모델 크기, FPS 및 자원 사용량을 종합적으로 비교하여 FP16을 최종 전문가 모델로 선정하였다.

&nbsp;

## 4\. LLM Fine-tuning (Colab)

- 노트북: `llm/Finetune_Colab_mart.ipynb` — [Open in Colab](https://colab.research.google.com/github/ehfpalrrrr/ai-mart-counter/blob/main/llm/Finetune_Colab_mart.ipynb)

### 데이터셋 위치·형식

| 데이터 | 위치 | 형식 |
| :---- | :---- | :---- |
| 학습 데이터 1,500개 | 노트북 ② 셀이 `llm/make_train_data_mart.py`로 생성 (`train.jsonl`) | 한 줄에 `{"messages": [system, user, (assistant 함수 호출, tool 결과)…, 정답 assistant]}` |
| test 세트 200문항 | `llm/eval_set.jsonl` | 한 줄에 `{"text": 입력 문장, "expect": [첫 함수 호출]}`, 호출이 없어야 정답이면 `[]` (`약속.md` 7번) |

- 학습 데이터는 `items.json`의 품목·별칭으로 여러 말투의 손님 말과 이벤트 문장을 만들고, 정답 함수 호출은 `약속.md` 4번 규칙을 따른다. 담기·빼기·합계·결제·스캔·부저·비우기, 범위 밖 수량, 판매하지 않는 품목, 잡담·없는 기능(호출 불필요 사례), 앞 대화가 붙은 경우를 섞는다.  
- test 세트와 같은 손님 문장은 학습 데이터에서 자동으로 뺀다.

### 실행 순서

1. Colab에서 노트북 열기 → `런타임 → 런타임 유형 변경 → L4 GPU` (T4는 메모리 부족)  
2. ① 셀의 `REPO_URL`은 이 저장소 주소로 되어 있다 → `런타임 → 모두 실행`  
3. 셀 순서: ① 준비(저장소 clone) → ② 학습 데이터 생성 → ③ 학습 전 정확도 → ④ LoRA 학습 → ⑤ 학습 후 정확도·저장 → ⑥ GGUF(Q8\_0) 변환 → ⑦ 다운로드

학습 설정: Qwen/Qwen3-0.6B, LoRA r=16 · α=32 · dropout 0.05 (q·k·v·o·gate·up·down), lr 2e-4, 2 epoch, 마지막 assistant 출력에만 loss. 최종 모델은 L4에서 유효 배치 16(BATCH × ACCUM)으로 약 15분 학습했다.&nbsp;

### GGUF 파일 다운로드·Jetson 전송

- 노트북 마지막 셀이 `qwen3-0.6b-mart-Q8_0.gguf`(약 610 MB)를 PC로 내려받는다.  
- 최종 모델은 GitHub Releases `model-final`에 올려 두었다. Jetson에서 바로 받는다.

```sh
mkdir -p ~/models
wget -O ~/models/qwen3-0.6b-mart-Q8_0.gguf https://github.com/ehfpalrrrr/ai-mart-counter/releases/download/model-final/qwen3-0.6b-mart-Q8_0.gguf
```

## 5\. Jetson 환경 설치

```sh
git clone https://github.com/ehfpalrrrr/ai-mart-counter.git
cd ai-mart-counter

# Python 가상환경 생성 및 활성화
python3 -m venv --system-site-packages ~/venvs/jetson
source ~/venvs/jetson/bin/activate

# LLM·시리얼·MQTT 의존성 설치
pip3 install requests pyserial paho-mqtt


pip3 install "numpy==1.26.4"
```

전문가 모델 의존성:&nbsp;

| 라이브러리 | 용도 |
| :---- | :---- |
| OpenCV | USB 카메라 입력 및 이미지 전처리 |
| NumPy | 이미지 배열 처리 및 성능 통계 계산 |
| Ultralytics | YOLO11 모델 및 ONNX 변환 |
| TensorRT 10.3.0 | GPU 기반 최적화 추론 |
| PyCUDA | GPU 메모리 관리 및 TensorRT 엔진 실행 |

- Jetson에서 Python 가상환경(jetson)을 생성하여 필요한 라이브러리를 설치한다. JetPack의 시스템 라이브러리를 사용할 수 있도록 \--system-site-packages 옵션을 적용한다. TensorRT와 PyCUDA를 통해 엔진을 직접 실행하므로 추론 시 CUDA 지원 PyTorch를 별도로 설치할 필요가 없다.  
- 가상환경 활성화:

```
source ~/venvs/jetson/bin/activate
```

&nbsp;

\- OpenCV 및 NumPy 확인:

```
python3 -c "import cv2, numpy; print('OK')"
```

&nbsp;

\- TensorRT 엔진 실행: \`tensorrt\`와 \`pycuda\`로 직접 실행한다 (torch 불필요). 둘 다 불러와지는지 확인:

```sh
python3 -c "import tensorrt as trt; print(trt.__version__)"          # 10.3.0
python3 -c "import pycuda.autoinit, pycuda.driver as d; print(d.Device(0).name())"   # Orin
```

llama-server: Docker 이미지 ghcr.io/nvidia-ai-iot/llama\_cpp:r36.4-tegra-aarch64-cu126-22.04. llm/start\_server.sh가 아래 옵션으로 실행한다.

- `--jinja -c 8192 -ngl 99 --port 8080 --reasoning-budget 0` (Qwen3의 생각 단계 끔, 모든 층 GPU)  
  - 모델 파일 위치: `~/models/qwen3-0.6b-mart-Q8_0.gguf` (컨테이너 안 `/models`)

```sh
cd ~/ai-mart-counter/llm
chmod +x start_server.sh
./start_server.sh ft-mart       # 학습한 모델 (끄기: ./start_server.sh stop)
./start_server.sh qwen3-0.6b    # 학습 전 모델 (비교용, 처음 실행 때 자동으로 내려받음)
```

## 6\. 실행 방법

1. llama-server 켜기: `llm/start_server.sh ft-mart` (5절)  
2. 전문가 모델 준비:&nbsp;

Jetson 가상환경을 활성화하고 최종 선정된 FP16 TensorRT 엔진이 존재하는지 확인한다.

```
cd ~/ai-mart-counter
source ~/venvs/jetson/bin/activate
ls -lh vision/engines/yolo11n_fp16.engine
```

카메라와 전문가 모델의 단독 실행을 통해 상품명, 신뢰도, 고객 존재 여부 및 YOLO 검출 시간을 확인한다.

```
cd ~/ai-mart-counter/llm
python3 mart_agent.py --vision-test 10
```

최종 시스템에서는 정확도와 추론 속도를 종합적으로 고려하여 FP16 엔진을 기본 모델로 사용한다.

3. 메인 앱 `bridge/bridge.py` 실행:&nbsp;

&nbsp;

```
cd ~/ai-mart-counter
python3 bridge/bridge.py --port /dev/ttyACM0 --real-vision   # Arduino + 카메라 + LLM 전부 실제
python3 bridge/bridge.py --port /dev/ttyACM0                 # Arduino만 실제, 카메라는 가짜
python3 bridge/bridge.py --fake                              # Arduino·카메라 없이 (b=버튼, p=PIR ON, o=PIR OFF)
```

&nbsp;

&nbsp;

| 옵션 | 내용 | 기본값 |
| :---- | :---- | :---- |
| `--port` | Arduino 시리얼 포트 | 생략하면 자동 탐색 |
| `--fake` | Arduino 없이 가짜 장치 사용 |  |
| `--real-vision` | 실제 카메라 \+ YOLO 사용 |  |
| `--vision-model` | YOLO 모델 경로 (.engine이면 TensorRT로 실행) | `vision/engines/yolo11n_fp16.engine` |
| `--camera` | 카메라 번호 | `0` |
| `--url` | llama-server 주소 | `http://localhost:8080` |

&nbsp;

* 시작하면 `아두이노: READY`, `TensorRT 엔진 (GPU)`, `MQTT 연결됨`이 뜨는지 확인한다.  
* 손님 말은 웹페이지(cmd)로 보내거나 이 터미널에 직접 입력한다 (예: `결제할게`). 인터넷이 없을 때도 터미널 입력으로 동작한다.  
* 끄기: `q` 또는 `Ctrl+C`

&nbsp;

LLM만 따로 시험할 때 (Arduino·카메라 없이):

```sh
cd ~/ai-mart-counter/llm
python3 mart_agent.py --fake
```

&nbsp;

| 옵션 | 뜻 |
| :---- | :---- |
| `--fake` | Arduino 대신 가짜 장치 (결제 버튼은 터미널에서 `y`) |
| `--port /dev/ttyACM0` | 실제 Arduino (생략하면 자동 탐색) |
| `--real-vision` | 실제 카메라와 YOLO 사용. 옵션이 없으면 가짜 카메라 |
| `--vision-model 경로` | YOLO 모델 (기본 `vision/engines/yolo11n_fp16.engine`). `.engine`은 TensorRT로 직접 실행(GPU), `.onnx`는 ultralytics(CPU) |
| `--camera 0` | 카메라 번호 |
| `--vision-test N` | LLM·Arduino 없이 카메라와 YOLO만 N번 실행해 품목, conf, 손님 인식, 검출 시간 출력 |
| `--show-pir` | PIR ON/OFF를 화면에 출력 (기본은 숨김) |

입력 예: `칫솔 두 개 담아줘`, `얼마야?`, `결제할게`, `[이벤트] 스캔 결과 mouse 0.88`. `reset`은 대화·장바구니 초기화, `q`는 종료이다.

카메라와 엔진만 확인할 때 (물건을 올려 두고):

```sh
cd ~/ai-mart-counter/llm
python3 mart_agent.py --vision-test 10
```

마지막 줄에 첫 회를 뺀 평균 검출 시간이 나온다.

MQTT만 확인할 때 (웹페이지 대신):

```sh
python3 mqtt/mqtt_link.py --watch              # 모든 topic 보기
python3 mqtt/mqtt_link.py --send "결제할게"    # cmd로 명령 보내기
```

## 7\. 검증 방법

### 테스트 시나리오

| 입력 (센서 조건 / 명령) | 전문가 모델 결과 | 기대 함수 호출 | 기대 동작 |
| :---- | :---- | :---- | :---- |
| PIR ON \+ 카메라에 사람 | `person: True` → `[이벤트] 손님 도착` | 없음 | 인사·사용 안내 |
| 마우스를 올리고 버튼, 밝음 | `mouse`, 신뢰도 높음 → `[이벤트] 스캔 결과 mouse 0.91` | `add_item(mouse, 1)` | 장바구니에 담고 합계 안내 |
| 물건을 올리고 버튼, 어두움 (CdS 낮음) | `lighting: dark` → `[이벤트] 스캔 실패 어두움` | `buzz(1)` | 부저 1번, 밝게 하고 다시 올려 달라고 안내 |
| 물건을 올리고 버튼, 신뢰도 낮음 | `reliable: False` → `[이벤트] 스캔 실패 신뢰도 낮음 cup 0.52` | `buzz(1)` | 부저 1번, 다시 올려 달라고 안내 |
| "칫솔 두 개 담아줘" | — | `add_item(toothbrush, 2)` | 장바구니에 담고 합계 안내 |
| "컵 20개 담아줘" | — | `add_item(cup, 20)` | Python이 거부, 1\~5개만 가능하다고 안내 |
| "라면 담아줘" | — | 없음 | 판매하지 않는 상품이라고 안내 |
| "결제할게" → 확인 버튼 | — | `checkout()` | 차단봉 열림 → 3초 뒤 닫힘, LED, 영수증 MQTT 발행 |
| 결제 전 PIR OFF \+ 카메라에 사람 없음 | `person: False` → `[이벤트] 미결제 상태로 손님 이탈` | `buzz(3)` | 부저 3번, 결제 안내 |

### 튜닝 전후 비교

```sh
cd ~/ai-mart-counter/llm
./start_server.sh qwen3-0.6b && python3 fc_eval_mart.py --tag base       # 학습 전
./start_server.sh ft-mart    && python3 fc_eval_mart.py --tag ft-final   # 학습 후
```

test 세트 200문항의 첫 함수 호출을 채점하고, 결과를 `results_<tag>.json`에 저장한다. 기대 결과 (Jetson Orin Nano, Q8\_0, 2026-12-07 측정):

| 모델 | 정확도 | no\_call | wrong\_tool | wrong\_args | unwanted\_call | 평균 응답 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 학습 전 Qwen3 0.6B | 101/200 \= **50.5%** | 8 | 60 | 14 | 17 | 0.52 s |
| 학습 후 (LoRA) | 185/200 \= **92.5%** | 0 | 7 | 3 | 5 | 0.59 s |

- LLM 생성 속도: 약 43\~50 tokens/s (학습 후 모델, llama-server 로그의 `eval time`, 2026-12-10). 확인: `docker logs fc_llm 2>&1 | grep "eval time"`  
- &nbsp;측정 중 발견: 도구 설명(JSON Schema)에 수량 범위(minimum/maximum)를 넣으면 출력 수량이 범위 안 숫자로 바뀌었다("컵 20개" → qty 2). 범위는 설명 문구로만 남기고 검사는 Python이 하도록 바꿔 86.5% → 92.5%가 됐다.  
- 남은 오답: 특정 품목 가격·속성 질문("마우스 얼마야?", "이 마우스 무선이야?")에 물건을 담는 경우, 두 가지를 한 번에 요청하는 경우, 극단적 수량(50, \-1).

### FP32/FP16/INT8 정밀도별 성능 비교

측정 환경: Jetson Orin Nano, JetPack 6.2, TensorRT 10.3.0

측정 일자: 2026년 12월 14일

### 상품 인식 정확도 및 추론 지연시간

판매 품목 5종의 테스트 이미지 총 15장을 대상으로 FP32, FP16, INT8 엔진의 상품 인식 정확도 및 지연시간을 비교하였다.

실행 명령어:

```
cd ~/ai-mart-counter
PYTHONPATH="$PWD/llm:$PWD:$PYTHONPATH" python3 -m vision.eval_accuracy_trt
```

&nbsp;

| 측정 항목 | FP32 | FP16 | INT8 |
| :---- | :---- | :---- | :---- |
| 엔진 크기 | 13 MB | 8.4 MB | 5.3 MB |
| 정답 개수 | 8/15 | 8/15 | 6/15 |
| 상품 인식 정확도 | 53.33% | 53.33% | 40.00% |
| 신뢰도 충족 정확도 | 40.00% | 40.00% | 20.00% |
| 평균 지연시간 | 32.60 ms | 22.47 ms | 20.38 ms |
| p95 지연시간 | 34.77 ms | 23.74 ms | 21.43 ms |

### 상품별 인식 정확도

| 상품 | FP32 | FP16 | INT8 |
| :---- | :---- | :---- | :---- |
| 컵 | 0/3 | 0/3 | 0/3 |
| 마우스 | 1/3 | 1/3 | 0/3 |
| 가위 | 3/3 | 3/3 | 3/3 |
| 넥타이 | 3/3 | 3/3 | 3/3 |
| 칫솔 | 1/3 | 1/3 | 0/3 |
| 합계 | 8/15 | 8/15 | 6/15 |

동일한 테스트 이미지, 조도 입력값 600, debounce 1프레임 조건에서 측정하였다. 지연시간에는 이미지 전처리, TensorRT 추론, 후처리 및 상품 인식 로직의 처리 시간이 포함된다.

결과 저장 위치: vision/eval\_accuracy\_trt\_results.json

### RAM 및 소비 전력 측정

각 TensorRT 엔진을 30초 동안 연속 실행하고 tegrastats를 이용하여 1초 간격으로 RAM 사용량, GPU 사용률 및 소비 전력을 측정하였다.

측정 명령어:

```
tegrastats --interval 1000
```

연속 추론 측정 코드: vision/bench\_power.py

| 측정 항목 | 대기 상태 | FP32 | FP16 | INT8 |
| :---- | :---- | :---- | :---- | :---- |
| 추론 횟수 | \- | 3,340 | 5,478 | 5,335 |
| 연속 추론 FPS | \- | 111.32 | 182.58 | 177.81 |
| 평균 RAM (MB) | 1,002 | 1,146 | 1,238.8 | 1,171.97 |
| 최대 RAM (MB) | 1,002 | 1,146 | 1,246 | 1,175 |
| RAM 증가량 (MB) | 0 | 144 | 236.8 | 169.97 |
| 평균 전력 (W) | 4.651 | 15.579 | 14.076 | 10.353 |
| 최대 전력 (W) | 4.651 | 16.045 | 15.163 | 10.691 |
| 평균 GPU 사용률 | 0% | 81.73% | 77.07% | 71.57% |

정밀도별 30개의 측정 데이터를 수집하였으며, 총 90개의 자원 사용량 측정값을 확보하였다. 연속 추론 FPS는 전처리 및 후처리를 제외한 더미 입력 기반 측정값이다. RAM 및 소비 전력은 Jetson 전체 시스템을 기준으로 측정하였다.

결과 저장 위치: vision/power\_logs/

### 최종 모델 선정

**최종 모델: YOLO11n FP16 TensorRT**

* FP32 대비 동일한 상품 인식 정확도 유지  
* FP32 대비 평균 상품 인식 지연시간 약 31.1% 감소  
* FP32 대비 엔진 크기 약 35.4% 감소  
* FP32 대비 평균 소비 전력 약 9.6% 감소  
* INT8 대비 상품 인식 정확도 13.33%p 향상  
* 연속 추론 시험에서 가장 높은 FPS(182.58) 기록

INT8은 엔진 크기와 소비 전력 측면에서 유리하였으나 상품 인식 정확도가 감소하였다. FP16은 FP32보다 RAM 사용량이 높았지만, 동일한 정확도를 유지하면서 추론 속도와 전력 효율이 개선되었다. 따라서 정확도, 속도, 엔진 크기 및 소비 전력을 종합적으로 고려하여 FP16을 최종 모델로 선정하였다.

### **한계 및 개선 방향**

테스트 이미지가 15장으로 제한되어 있으며 컵, 마우스, 칫솔의 인식 성능이 상대적으로 낮게 나타났다. 향후 테스트 데이터 확대, 상품 인식 ROI 조정, 촬영 각도 및 조명 조건 개선을 통해 인식 성능을 향상할 수 있다. 또한 RAM 및 소비 전력에 대한 반복 측정을 통해 결과의 신뢰성을 높일 필요가 있다.

&nbsp;

&nbsp;

## 8\. 팀원 및 역할

| 팀원 | 담당 역할 (구체적 작업·산출물) |
| :---- | :---- |
| 박지은 | 하드웨어 구성·배선(버튼, PIR, 조도센서, 서보, 부저, LED)과 Arduino 스케치(arduino/mart\_counter/mart\_counter.ino, 시리얼 명령·이벤트), 메인 앱(bridge/bridge.py: 시리얼·카메라·LLM·MQTT 연결, PIR+카메라 센서 융합으로 손님 도착·이탈 판단, 결제 안내 웹 전송, 시리얼 자동 재연결), 계산대 모형·설계도와 3D 출력물(서보·PIR 받침, 차단봉), Arduino 동작 시험·전체 루프 통합 시험&nbsp;&nbsp; |
| 박혜령&nbsp; | YOLO11n 전문가 모델 준비 및 ONNX 변환, TensorRT FP32·FP16·INT8 엔진 생성, 상품 및 고객 인식 로직 구현(`vision/vision.py`), ROI 설정, 조도 및 신뢰도 기반 상품 인식 처리, INT8 캘리브레이션 데이터 준비(300장), 정밀도별 엔진 크기·추론 지연시간·FPS·상품 인식 정확도 비교, Jetson RAM 및 소비 전력 측정, 정확도 평가 코드(`eval_accuracy_trt.py`)와 연속 추론 측정 코드(`bench_power.py`) 작성, 실험 결과 분석 및 최종 FP16 모델 선정, 사진 test 세트 촬영(3명 공동).&nbsp; |
| 민수연 | LLM 함수 7개 설계와 에이전트 코드(llm/mart\_agent.py: 실행 전 검증, 결제 HITL, 신뢰도 낮은 품목 담기 방지, TensorRT 엔진 직접 실행), 학습 데이터 생성기(make\_train\_data\_mart.py)와 학습 데이터 1,500개, Colab LoRA 노트북(Finetune\_Colab\_mart.ipynb)으로 Qwen3 0.6B 학습, GGUF 변환, Releases 배포, Jetson 평가(fc\_eval\_mart.py)로 튜닝 전후 비교(50.5% → 92.5%)와 도구 스키마 문제 발견, llama-server 실행 스크립트(start\_server.sh), MQTT 모듈(mqtt/mqtt\_link.py), README 작성, 사진 test 세트 촬영(3명 공동), 백업 시연 영상의 시연 진행&nbsp; |
| 공동 | 사진 test 세트 촬영 (3명) |

&nbsp;