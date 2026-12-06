"""무인 마트 계산대 LoRA 학습 데이터(train.jsonl) 생성.

수업 make_train_data.py와 같은 방식이다. mart_agent.py의 TOOLS·SYSTEM_PROMPT를 그대로 쓰고,
여러 말투의 손님 말·이벤트 문장과 정답 도구 호출을 템플릿으로 만든다.
품목은 items.json에서 읽으므로, 품목이 바뀌면 다시 실행만 하면 된다.
도구 결과는 mart_agent.make_functions()를 실제로 실행해서 만든다 (실행 때와 형식이 같다).
정답은 약속.md 4번 정답 규칙을 따르고, test 세트(eval_set.jsonl)와 같은 문장은 뺀다.

각 줄 형식: {"messages": [system, user, (assistant 호출, tool 결과)..., 정답 assistant]}
마지막 assistant 메시지가 모델이 배워야 할 출력이다.

사용 예:
    python3 make_train_data_mart.py                 # train.jsonl 1500개
    python3 make_train_data_mart.py --n 3000 --eval ../data/eval_set.jsonl
"""
import argparse
import contextlib
import io
import json
import os
import random
import re

import mart_agent as m
from mart_agent import ITEMS, KEEP_TURNS, MAX_QTY, SYSTEM_PROMPT

m.GATE_OPEN_SEC = 0  # 데이터 만들 때는 차단봉 타이머를 기다리지 않는다

# ---------------- 한국어 도우미 ----------------
def has_batchim(word):
    ch = word.strip()[-1]
    if "가" <= ch <= "힣":
        return (ord(ch) - 0xAC00) % 28 != 0
    return ch in "013678LMNlmn"  # 숫자·영어 끝 (일, 영, 삼, 육, 칠, 팔 / L M N)


def josa(word, pair):
    """josa("컵", "을/를") → "컵을" """
    a, b = pair.split("/")
    return word + (a if has_batchim(word) else b)


def won(n):
    return f"{n:,}원"


# ---------------- 말투 재료 ----------------
QTY_WORDS = {
    1: ["하나", "한 개", "1개", "한개"], 2: ["두 개", "2개", "둘", "두개"],
    3: ["세 개", "3개", "셋"], 4: ["네 개", "4개", "넷"], 5: ["다섯 개", "5개"],
    6: ["여섯 개", "6개"], 7: ["일곱 개", "7개"], 8: ["8개", "여덟 개"], 9: ["9개", "아홉 개"],
    10: ["10개", "열 개"],
}
TIMES_WORDS = {1: ["한 번", "1번"], 2: ["두 번", "2번"], 3: ["세 번", "3번"], 4: ["네 번", "4번"],
               5: ["다섯 번", "5번"], 7: ["7번", "일곱 번"], 10: ["10번", "열 번"]}

ADD_VERBS = ["담아줘", "담아 줘", "담아주세요", "추가해줘", "추가해 주세요", "넣어줘", "주세요", "살게",
             "살게요", "계산해줘", "담을게", "추가", "담아", "넣어 주세요", "더 담아줘", "추가할게요"]
REMOVE_VERBS = ["빼줘", "빼 줘", "빼주세요", "취소해줘", "삭제해줘", "안 살래", "필요 없어", "제외해줘",
                "빼", "취소", "도로 빼 주세요", "다시 빼줘"]
CART_PHRASES = ["얼마야?", "총 얼마야", "합계 알려줘", "장바구니 보여줘", "뭐 담겼어?", "지금까지 얼마예요?",
                "계산 금액 알려줘", "몇 개 담았어?", "총액은?", "내가 뭐 샀지?", "장바구니 확인", "합계",
                "전부 얼마예요?", "지금 얼마 나왔어?", "담은 거 알려줘", "총 금액 확인해 주세요"]
CHECKOUT_PHRASES = ["결제할게", "결제해줘", "계산할게요", "다 골랐어 결제", "결제 진행해줘", "이제 계산해 주세요",
                    "끝났어 결제할게", "결제", "결제해 주세요", "이걸로 계산할게", "다 담았어요 결제할게요",
                    "결제 부탁해", "계산 끝낼게", "이제 결제"]
CLEAR_PHRASES = ["다 취소해줘", "전부 빼줘", "장바구니 비워줘", "처음부터 다시 할게", "전체 취소",
                 "다 지워줘", "전부 취소할게요", "장바구니 초기화", "하나도 안 살래", "다 빼 주세요"]
BUZZ_PHRASES = ["부저 {n} 울려줘", "부저 {n}", "삐 소리 {n} 내줘", "알림음 {n} 울려", "부저를 {n} 울려 주세요",
                "경고음 {n} 내줘"]
SCAN_PHRASES = ["스캔해줘", "스캔", "이거 스캔해 주세요", "인식해줘", "올려놨어 스캔해줘", "물건 인식해 줘",
                "카메라로 확인해줘", "이거 찍어줘", "스캔 부탁해", "이거 인식해 주세요"]
SCAN_ADD_PHRASES = ["스캔해서 담아줘", "이거 담아줘", "올려 놓은 거 추가해줘", "이거 계산해 주세요",
                    "인식해서 넣어줘", "이것도 담아 주세요", "방금 올린 거 담아줘"]
SCAN_ASK_PHRASES = ["이거 뭐야?", "이거 뭔지 알려줘", "올려 놓은 게 뭐예요?", "이 물건 뭐야", "이거 뭔지 봐줘"]

GREETINGS = ["안녕하세요", "안녕!", "반가워요", "너 누구야?", "뭐 할 수 있어?", "도움말", "사용법 알려줘",
             "어떻게 써요?", "hello", "처음 왔는데 어떻게 해요?"]
THANKS = ["고마워요", "감사합니다", "수고하세요", "좋아", "ㅎㅎ", "알겠어", "네", "고마워"]
THANKS_REPLY = "네, 더 필요한 것이 있으면 말씀해 주세요."
UNSUPPORTED = ["카드 영수증 출력해줘", "포인트 적립해줘", "쿠폰 적용해줘", "봉투 하나 주세요", "화장실 어디예요?",
               "날씨 알려줘", "노래 틀어줘", "할인해 주세요", "현금으로 거스름돈 줘", "온도 몇 도야?",
               "2 곱하기 3은?", "직원 불러줘", "택배 보내줘", "오늘 무슨 요일이야?", "문 열어줘", "환불해줘"]
# 판매하지 않는 물건 (COCO에 있어도 items.json에 없으면 팔지 않는다)
NOT_SOLD = {"apple": "사과", "orange": "오렌지", "donut": "도넛", "book": "책", "scissors": "가위",
            "toothbrush": "칫솔", "backpack": "백팩", "umbrella": "우산", "cell phone": "휴대폰",
            "mouse": "마우스", "keyboard": "키보드", "spoon": "숟가락", "fork": "포크", "knife": "칼",
            "bowl": "그릇", "wine glass": "와인잔", "sandwich": "샌드위치", "pizza": "피자", "cake": "케이크",
            "teddy bear": "곰인형", "clock": "시계", "vase": "꽃병", "remote": "리모컨", "carrot": "당근",
            "broccoli": "브로콜리", "hot dog": "핫도그", "handbag": "핸드백", "tie": "넥타이"}
NOT_SOLD_EXTRA = ["라면", "과자", "담배", "우유", "아이스크림", "김밥", "건전지", "휴지", "삼각김밥",
                  "커피", "주스", "콜라", "사이다", "맥주", "소주", "아메리카노", "에너지 드링크"]

GREET_REPLY = "안녕하세요! 물건을 한 개씩 계산대에 올려 주세요. 다 담으면 결제한다고 말씀해 주세요."
UNSUP_REPLY = "죄송하지만 그 기능은 이 계산대에서 할 수 없습니다. 상품 담기·빼기, 합계 확인, 결제만 도와드릴 수 있습니다."
EVENT_TAGS = ["[이벤트] "]


def item_words(code, with_qty=False):
    it = ITEMS[code]
    aliases = list(it.get("aliases", []))
    words = [it["name"]] + aliases + aliases  # 별칭을 이름보다 자주 쓴다
    if with_qty:  # 수량을 따로 붙일 때는 '바나나 한 송이'처럼 수량이 들어간 별칭을 쓰지 않는다
        words = [w for w in words if not re.search(r"(한|두|세|네|하나|\d)\s*(개|송이|병|잔|봉)?$", w) or w == it["name"]]
    if random.random() < 0.05:
        words.append(code)  # 가끔 영어 코드로 말하는 경우
    return random.choice(words)


def not_sold_names():
    sold = set()
    for code, it in ITEMS.items():
        sold |= {it["name"], code, *it.get("aliases", [])}
    names = [v for k, v in NOT_SOLD.items() if k not in ITEMS] + NOT_SOLD_EXTRA
    return [n for n in names if n not in sold]


# ---------------- 메시지 만들기 (수업 코드와 같은 형식) ----------------
def call(fn, **arguments):  # 인자에 name이 있어서 첫 인자 이름을 fn으로 둔다
    return {"role": "assistant", "content": "",
            "tool_calls": [{"type": "function", "function": {"name": fn, "arguments": arguments}}]}


def tool(name, result):
    return {"role": "tool", "name": name, "content": json.dumps(result, ensure_ascii=False)}


def say(text):
    return {"role": "assistant", "content": text}


def user(text):
    return {"role": "user", "content": text}


# ---------------- 가짜 장치로 실제 함수 실행 ----------------
class QuietDev:
    """출력 없는 가짜 Arduino. button: 결제 확인 버튼을 누를지."""

    def __init__(self, light=600, button=True):
        self.light, self.button, self.on_event = light, button, None

    def query(self, cmd, expect=("ACK", "ERR")):
        if cmd == "LIGHT":
            return f"LIGHT {self.light}"
        p = cmd.split()
        if len(p) == 2 and p[0] in ("SERVO", "BUZZ") and p[1].isdigit():
            lo, hi = (0, 180) if p[0] == "SERVO" else (1, 5)
            return f"ACK {cmd}" if lo <= int(p[1]) <= hi else f"ERR {cmd}"
        return f"ACK {cmd}" if cmd in ("ON", "OFF") else f"ERR {cmd}"

    def wait_button(self, timeout):
        return self.button


_SHARED = None  # 앞 대화가 있는 샘플을 만드는 동안에는 대화 전체가 장바구니 하나를 같이 쓴다


def new_store(button=True, prefill=True):
    """장바구니에 무작위로 몇 개 담긴 상태의 함수 묶음."""
    if _SHARED is not None:
        _SHARED["_dev"].button = button
        return _SHARED
    dev = QuietDev(button=button)
    f = m.make_functions(dev, None, on_receipt=lambda t: None)
    f["_dev"] = dev
    if prefill:
        for code in random.sample(list(ITEMS), k=random.randint(0, len(ITEMS))):
            f["add_item"](code, random.randint(1, 3))
    return f


def run(f, fn, **args):
    with contextlib.redirect_stdout(io.StringIO()):
        return f[fn](**args)


def cart_text(res):
    if not res["cart"]:
        return "장바구니가 비어 있습니다."
    parts = ", ".join(f"{x['korean']} {x['qty']}개" for x in res["cart"])
    return f"{parts}로 합계 {won(res['total'])}입니다."


# ---------------- 샘플 만들기 ----------------
def qty_phrase(qty):
    return random.choice(QTY_WORDS[qty])


def pick_qty(allow_out=True):
    r = random.random()
    if allow_out and r < 0.15:  # 12-03 Jetson에서 '9개 → 4개'로 바꾸는 오류가 남아 비율을 늘림
        return random.choice([6, 7, 8, 9, 10]), True
    if r < 0.35:
        return None, False  # 수량을 말하지 않음 → 1
    return random.choices([1, 2, 3, 4, 5], [4, 3, 2, 1, 1])[0], False


def item_qty_text(code, qty, verbs):
    w = item_words(code, with_qty=qty is not None)
    verb = random.choice(verbs)
    if qty is None:
        form = random.choice([f"{w} {verb}", f"{josa(w, '을/를')} {verb}", f"{w} 좀 {verb}"])
    else:
        q = qty_phrase(qty)
        form = random.choice([f"{w} {q} {verb}", f"{josa(w, '을/를')} {q} {verb}", f"{w} {q}만 {verb}"])
    return form


def finish(msgs, f, fn, args, reply_fn, p_final=0.35):
    """도구 호출까지만 둘지, 결과와 최종 답변까지 둘지 섞는다.
    노트북은 마지막 assistant 메시지만 학습하므로, 첫 호출에서 끝나는 샘플이 첫 호출 정확도를 만든다."""
    msgs.append(call(fn, **args))
    if random.random() < p_final:
        res = run(f, fn, **args)
        msgs += [tool(fn, res), say(reply_fn(res))]
    return msgs


def add_reply(code, qty):
    def fn(res):
        if "error" in res:
            return f"죄송합니다. 한 번에 1~{MAX_QTY}개까지만 담을 수 있습니다."
        return f"{josa(ITEMS[code]['name'], '을/를')} {qty}개 담았습니다. 합계 {won(res['total'])}입니다."
    return fn


def sample_add():
    code = random.choice(list(ITEMS))
    qty, _ = pick_qty()
    q = qty or 1
    f = new_store()
    return finish([user(item_qty_text(code, qty, ADD_VERBS))], f, "add_item", {"name": code, "qty": q},
                  add_reply(code, q))


def sample_add_multi():
    """'음료 2개랑 컵 하나 담아줘' → add_item 두 번."""
    a, b = random.sample(list(ITEMS), 2) if len(ITEMS) > 1 else (list(ITEMS)[0],) * 2
    qa, qb = random.randint(1, 3), random.randint(1, 3)
    text = f"{item_words(a, True)} {qty_phrase(qa)}{random.choice(['랑', '하고', ','])} {item_words(b, True)} {qty_phrase(qb)} {random.choice(ADD_VERBS)}"
    f = new_store()
    msgs = [user(text.replace(",  ", ", ")), call("add_item", name=a, qty=qa)]
    if random.random() < 0.4:
        return msgs
    msgs += [tool("add_item", run(f, "add_item", name=a, qty=qa)), call("add_item", name=b, qty=qb)]
    if random.random() < 0.5:
        return msgs
    res = run(f, "add_item", name=b, qty=qb)
    msgs += [tool("add_item", res),
             say(f"{ITEMS[a]['name']} {qa}개, {ITEMS[b]['name']} {qb}개를 담았습니다. 합계 {won(res['total'])}입니다.")]
    return msgs


def sample_remove():
    code = random.choice(list(ITEMS))
    qty, _ = pick_qty()
    q = qty or 1
    f = new_store()

    def reply(res):
        if "error" in res:
            if "없습니다" in res["error"]:
                return f"장바구니에 {josa(ITEMS[code]['name'], '이/가')} 없어서 뺄 수 없습니다."
            return f"죄송합니다. 한 번에 1~{MAX_QTY}개까지만 뺄 수 있습니다."
        return f"{josa(ITEMS[code]['name'], '을/를')} {q}개 뺐습니다. {cart_text(res)}"
    return finish([user(item_qty_text(code, qty, REMOVE_VERBS))], f, "remove_item", {"name": code, "qty": q}, reply)


def sample_cart():
    f = new_store()
    return finish([user(random.choice(CART_PHRASES))], f, "get_cart", {}, cart_text, p_final=0.7)


def sample_checkout():
    button = random.random() < 0.75
    f = new_store(button=button, prefill=random.random() < 0.9)

    def reply(res):
        if "error" in res:
            if "비어" in res["error"]:
                return "장바구니가 비어 있어 결제할 상품이 없습니다. 물건을 먼저 올려 주세요."
            return f"확인 버튼이 눌리지 않아 결제하지 않았습니다. 합계는 {won(res['total'])}입니다. 결제하시려면 다시 말씀해 주세요."
        return f"{won(res['paid'])} 결제가 완료되었습니다. 차단봉이 열렸으니 나가셔도 됩니다. 영수증은 휴대폰으로 보내 드렸습니다."
    return finish([user(random.choice(CHECKOUT_PHRASES))], f, "checkout", {}, reply, p_final=0.7)


def sample_clear():
    f = new_store()
    return finish([user(random.choice(CLEAR_PHRASES))], f, "clear_cart", {},
                  lambda res: "장바구니를 모두 비웠습니다.", p_final=0.5)


def sample_buzz():
    n = random.choices([1, 2, 3, 4, 5, 7, 10], [3, 3, 3, 2, 2, 1, 1])[0]
    f = new_store(prefill=False)

    def reply(res):
        if "error" in res:
            return "죄송합니다. 부저는 1~5번까지만 울릴 수 있습니다."
        return f"부저를 {n}번 울렸습니다."
    return finish([user(random.choice(BUZZ_PHRASES).format(n=random.choice(TIMES_WORDS[n])))], f,
                  "buzz", {"times": n}, reply, p_final=0.5)


def scan_result():
    """약속.md 3번 형식의 가짜 스캔 결과."""
    r = random.random()
    code = random.choice(list(ITEMS))
    if r < 0.55:
        return {"label": code, "conf": round(random.uniform(0.62, 0.98), 2), "lighting": "ok", "reliable": True, "ms": 18.2}
    if r < 0.70:
        return {"label": code, "conf": round(random.uniform(0.35, 0.59), 2), "lighting": "ok", "reliable": False, "ms": 18.0}
    if r < 0.85:
        return {"label": random.choice([code, None]), "conf": round(random.uniform(0, 0.9), 2), "lighting": "dark",
                "reliable": False, "ms": 18.1}
    return {"label": None, "conf": 0.0, "lighting": "ok", "reliable": False, "ms": 17.7}


def fail_reason(s):
    if s["lighting"] == "dark":
        return "dark"
    return "unknown" if s["label"] is None else "low"


FAIL_REPLY = {
    "dark": "주변이 어두워 인식하지 못했습니다. 조명을 밝게 하고 다시 올려 주세요.",
    "low": "물건을 확실히 인식하지 못했습니다. 상표가 보이게 다시 올려 주세요.",
    "unknown": "물건을 인식하지 못했습니다. 판매 상품인지 확인하고 다시 올려 주세요.",
}


def sample_scan():
    """'스캔해줘'·'이거 담아줘' → scan_item → (믿을 만하면) add_item / (아니면) buzz(1)."""
    ask = random.random() < 0.2
    text = random.choice(SCAN_ASK_PHRASES if ask else SCAN_PHRASES + SCAN_ADD_PHRASES)
    msgs = [user(text), call("scan_item")]
    if random.random() < 0.35:
        return msgs
    s = scan_result()
    msgs.append(tool("scan_item", s))
    f = new_store()
    if s["reliable"]:
        it = ITEMS[s["label"]]
        if ask:
            msgs.append(say(f"올려 놓은 물건은 {it['name']}이고 가격은 {won(it['price'])}입니다."))
            return msgs
        return finish(msgs, f, "add_item", {"name": s["label"], "qty": 1}, add_reply(s["label"], 1), p_final=0.5)
    reason = fail_reason(s)
    return finish(msgs, f, "buzz", {"times": 1}, lambda res: FAIL_REPLY[reason], p_final=0.5)


def sample_event():
    kind = random.choices(["arrive", "scan_ok", "scan_fail", "leave"], [0.15, 0.45, 0.28, 0.12])[0]
    f = new_store()
    if kind == "arrive":
        return [user("[이벤트] 손님 도착"), say(GREET_REPLY)]
    if kind == "scan_ok":
        code = random.choice(list(ITEMS))
        conf = round(random.uniform(0.6, 0.99), 2)
        return finish([user(f"[이벤트] 스캔 결과 {code} {conf:.2f}")], f, "add_item", {"name": code, "qty": 1},
                      add_reply(code, 1), p_final=0.4)
    if kind == "scan_fail":
        reason = random.choice(["unknown", "low", "dark"])
        if reason == "unknown":
            text = "[이벤트] 스캔 실패 인식 안 됨"
        elif reason == "low":
            text = f"[이벤트] 스캔 실패 신뢰도 낮음 {random.choice(list(ITEMS))} {random.uniform(0.3, 0.59):.2f}"
        else:
            text = "[이벤트] 스캔 실패 어두움"
        return finish([user(text)], f, "buzz", {"times": 1}, lambda res: FAIL_REPLY[reason], p_final=0.4)
    return finish([user("[이벤트] 미결제 상태로 손님 이탈")], f, "buzz", {"times": 3},
                  lambda res: "결제하지 않은 상품이 있습니다. 계산대로 돌아와 결제해 주세요.", p_final=0.4)


def sample_no_tool():
    r = random.random()
    if r < 0.2:
        return [user(random.choice(GREETINGS)), say(GREET_REPLY)]
    if r < 0.3:
        return [user(random.choice(THANKS)), say(THANKS_REPLY)]
    if r < 0.65:
        w = random.choice(not_sold_names())
        qty = random.choice([None, 1, 2])
        text = item_qty_text_raw(w, qty)
        sold = ", ".join(it["name"] for it in ITEMS.values())
        return [user(text), say(f"죄송하지만 {josa(w, '은/는')} 판매하지 않는 상품입니다. 판매 상품은 {sold}입니다.")]
    return [user(random.choice(UNSUPPORTED)), say(UNSUP_REPLY)]


def item_qty_text_raw(w, qty):
    verb = random.choice(ADD_VERBS)
    if qty is None:
        return f"{josa(w, '을/를')} {verb}" if random.random() < 0.5 else f"{w} {verb}"
    return f"{w} {qty_phrase(qty)} {verb}"


GENERATORS = [(sample_add, 0.17), (sample_add_multi, 0.04), (sample_remove, 0.09), (sample_cart, 0.10),
              (sample_checkout, 0.09), (sample_clear, 0.05), (sample_buzz, 0.04), (sample_scan, 0.10),
              (sample_event, 0.20), (sample_no_tool, 0.12)]


HISTORY_SAMPLERS = [(sample_add, 0.35), (sample_remove, 0.1), (sample_cart, 0.15), (sample_scan, 0.1),
                    (sample_event, 0.25), (sample_no_tool, 0.05)]


def finished_turn():
    """앞 대화로 쓸 '끝난' 한 턴 (마지막이 도구 호출이 아닌 답변으로 끝나는 것)."""
    funcs, weights = zip(*HISTORY_SAMPLERS)
    while True:
        msgs = random.choices(funcs, weights)[0]()
        if not msgs[-1].get("tool_calls") and msgs[-1]["role"] == "assistant":
            return msgs


def make_sample(target_fn, p=0.35):
    """12-03 Jetson에서 혼자 물으면 맞고 대화 중에는 틀리는 문항이 있어, 앞 대화 1~3턴을 붙인 샘플을 섞는다.
    mart_agent.KEEP_TURNS = 4이므로 실제 실행 때도 앞 대화는 최대 3턴이다.
    앞 대화와 마지막 문장은 장바구니 하나를 같이 써서 도구 결과의 합계가 이어진다."""
    global _SHARED
    if random.random() >= p:
        return target_fn()
    _SHARED = new_store(prefill=random.random() < 0.5)
    try:
        history = []
        for _ in range(random.randint(1, KEEP_TURNS - 1)):
            history += finished_turn()
        return history + target_fn()
    finally:
        _SHARED = None


def norm(s):
    return "".join(s.lower().split()).rstrip("?!.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--out", default="train.jsonl")
    parser.add_argument("--eval", default="eval_set.jsonl", help="팀원 2의 test 세트. 같은 문장은 학습에서 뺀다")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed)

    eval_texts = set()
    if os.path.exists(args.eval):
        eval_texts = {norm(json.loads(l)["text"]) for l in open(args.eval, encoding="utf-8") if l.strip()}
        # "[이벤트] …"는 약속.md로 정한 고정 문장이라 바꿔 말할 수 없다. 이것까지 빼면 그 이벤트를 아예 못 배우므로
        # (12-06 test 세트의 '[이벤트] 스캔 실패 인식 안 됨'이 학습에서 전부 빠지는 문제) 중복 제거는 손님 말에만 한다.
        eval_texts = {t for t in eval_texts if not t.startswith("[이벤트]")}
    else:
        print(f"주의: {args.eval}이 없어 test 세트 중복 제거를 하지 않았습니다. 최종 학습 전에는 꼭 넣고 다시 만드세요.")

    funcs, weights = zip(*GENERATORS)
    rows, skipped = [], 0
    while len(rows) < args.n:
        msgs = make_sample(random.choices(funcs, weights)[0])
        if any(m["role"] == "user" and norm(m["content"]) in eval_texts for m in msgs):  # 앞 대화까지 test 문장과 같으면 버린다
            skipped += 1
            continue
        rows.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}] + msgs})

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    uniq = len({[m for m in r["messages"] if m["role"] == "user"][-1]["content"] for r in rows})
    multi = sum(1 for r in rows if sum(m["role"] == "user" for m in r["messages"]) > 1)
    print(f"{args.out}: {len(rows)}개 (서로 다른 마지막 손님 문장 {uniq}개, 앞 대화 있음 {multi}개, test 문장과 겹쳐 제외 {skipped}개)")


if __name__ == "__main__":
    main()