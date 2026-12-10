"""
AI① 모델 선택 화면: 다리 설계 조건(구조·센서·가진)을 넣으면 맞는 모델을 추천하고, 모델별 성능도 골라 본다.

  .\\select_model.cmd        메뉴 (d = 설계 조건으로 추천)
  .\\select_model.cmd C1     바로 보기

저장된 공개 데이터 결과만 읽는다 (판정을 새로 하거나 AI②로 보내지 않는다). HW 실시간 판정은 B2 이고 run_ai1.cmd 로 켠다.
성능 숫자는 docs/AI1_MODEL_CARDS.md 1절 표, 손상별 결과는 results/public/for_AI2_common/ 에서 읽는다.
"""
import re
import sys

import pandas as pd

from config import ROOT

CARDS = ROOT / "docs" / "AI1_MODEL_CARDS.md"
COMMON = ROOT / "results" / "public" / "for_AI2_common"
# 우리 교량: 트러스 모형, 가속도 1개(S1) + 온도, 손으로 타격. 근거: AI1_MODEL_CARDS.md 2-1절
HW_FIT = {
    "A1": "적용 안 함: 진동기로 계속 흔드는 조건이고, 다른 날 정상을 모두 이상으로 판정",
    "A2": "적용 안 함: 진동기 가진과 가속도 2개 필요 (고유진동수 비교 방식은 B2 와 같음)",
    "A3": "적용 안 함: 진동기 횡방향 가진과 가속도 2개 필요",
    "B1": "적용 안 함: 가속도 8개와 차량 통과 데이터 필요",
    "B2": "적용 중: 두드린 뒤 자유 진동으로 판정 (.\\run_ai1.cmd). 정상 기준을 확정하기 전까지는 판정 보류",
    "C1": "적용 안 함: 변형률 센서와 매번 같은 반복 하중 필요",
    "D1": "적용 안 함: 변형률 센서 3개와 몇 달치 정상 데이터 필요",
    "E1": "적용 안 함: 가속도 3개 필요",
}


STRUCTURES = ("트러스", "박스 거더", "그 밖의 구조")
LOADS = ("두드리거나 하중이 빠진 뒤의 자유 진동", "매번 같은 하중을 반복", "진동기로 계속 흔듦", "차량이 지나가는 중", "평상시 진동만")
# 모델별 필요 조건 (2-1절). B2 의 가속도 최소 1개는 docs/AI1_HW_B2_SETUP.md 센서 1개 규칙
NEEDS = {
    "A1": dict(accel=2, strain=0, temp=False, load=2, tested=0), "A2": dict(accel=2, strain=0, temp=False, load=2, tested=0),
    "A3": dict(accel=2, strain=0, temp=False, load=2, tested=0), "B1": dict(accel=8, strain=0, temp=False, load=3, tested=0),
    "B2": dict(accel=1, strain=0, temp=False, load=0, tested=0), "C1": dict(accel=0, strain=2, temp=True, load=1, tested=0),
    "D1": dict(accel=0, strain=3, temp=True, load=4, tested=2), "E1": dict(accel=3, strain=0, temp=False, load=4, tested=1),
}
OUR_BRIDGE = dict(structure=0, accel=1, strain=0, temp=True, load=0)


def recommend(design, cards):
    """반환: (추천, 조건만 맞음, {제외 모델: 이유}). 순서: 센서 → 가진 조건 → 검증 상태. '개발 시험' 이상만 추천한다"""
    good, weak, out = [], [], {}
    for k, n in NEEDS.items():
        why = [f"{name} {n[key]}개 이상 필요" for key, name in (("accel", "가속도"), ("strain", "변형률")) if design[key] < n[key]]
        if n["temp"] and not design["temp"]:
            why.append("온도 센서 필요")
        if design["load"] != n["load"]:
            why.append(f"가진 조건이 다름 ({LOADS[n['load']]})")
        if why:
            out[k] = ", ".join(why)
        else:
            (good if cards[k]["status"].startswith(("개발 시험",)) or cards[k]["status"] == "통과" else weak).append(k)
    return good, weak, out


def show_recommend(design, cards):
    good, weak, out = recommend(design, cards)
    print(f"\n===== 설계 조건 =====\n{STRUCTURES[design['structure']]} | 가속도 {design['accel']}개 | 변형률 {design['strain']}개 | "
          f"온도 {'있음' if design['temp'] else '없음'} | {LOADS[design['load']]}")
    for k in good:
        same = design["structure"] == NEEDS[k]["tested"]
        print(f"\n>> 추천 모델: {k}  {cards[k]['method']}\n   센서·가진 조건이 맞음 | 검증 상태: {cards[k]['status']}\n"
              f"   오경보 {cards[k]['fa']} | 손상 탐지 {cards[k]['det']}\n"
              f"   {'같은 종류의 구조에서 시험함' if same else '이 구조에서는 시험한 적 없음'} → 이 다리의 정상 데이터로 기준을 다시 정한 뒤 적용")
    if not good:
        print("\n>> 추천할 모델 없음 (판정 보류). 센서나 가진 조건을 바꿔야 함")
    for k in weak:
        print(f"\n   조건은 맞지만 추천 안 함: {k}  {cards[k]['method']} ({cards[k]['status']})")
    print("\n제외한 모델")
    for k, why in out.items():
        print(f"  {k}  {why}")


def ask_design():
    def num(q, default, hi=99):
        while True:
            t = input(f"{q} [{default}]: ").strip() or str(default)
            if t.isdecimal() and int(t) <= hi:
                return int(t)
            print("  숫자로 입력해 주세요")

    def choice(q, items, default):
        print(q)
        for i, x in enumerate(items, 1):
            print(f"  {i}. {x}")
        while True:
            n = num("  번호", default + 1, len(items))
            if n:
                return n - 1

    print("\n설계도를 보고 입력 (그냥 Enter = 우리 교량)")
    o = OUR_BRIDGE
    return dict(structure=choice("구조", STRUCTURES, o["structure"]), accel=num("가속도 센서 개수", o["accel"]),
                strain=num("변형률 센서 개수", o["strain"]), temp=bool(num("온도 센서 (1 있음, 0 없음)", int(o["temp"]), 1)),
                load=choice("진동·하중 조건", LOADS, o["load"]))


def load_cards():
    """모델 카드 1절 표 → {"B2": {"id", "data", "sensor", "method", "fa", "det", "auc", "status"}}"""
    out = {}
    for line in CARDS.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*\**([A-E]\d)\**\s*\(`(\w+)`\)\s*\|(.*)\|\s*$", line)
        if m:
            c = [x.strip().replace("**", "") for x in m[3].split("|")]
            out[m[1]] = dict(zip(("data", "sensor", "method", "fa", "det", "auc", "status"), c), id=m[2])
    return out


def breakdown(model_id):
    """저장 결과에서 버전·손상 상태별 (이상, 보류, 전체). 학습·보정에 쓴 기록은 뺀다"""
    d = pd.read_csv(COMMON / "ai1_results.csv", low_memory=False)
    d = d[(d.ai1_model == model_id) & d.ai1_role.isin(["test_normal", "damage"])]
    if d.empty:
        return None
    lab = pd.read_csv(COMMON / "experiment_labels.csv")[["dataset", "experiment_id", "damage_state"]]
    d = d.merge(lab.drop_duplicates(["dataset", "experiment_id"]), on=["dataset", "experiment_id"], how="left", validate="m:1")
    d["state"] = d.damage_state.fillna("손상").astype(str).where(d.ai1_role == "damage", "시험 정상")
    for c in ("ai1_anomaly", "hold"):
        d[c] = d[c].astype(str).str.lower().eq("true")
    g = d.groupby(["ai1_model_version", "state"]).agg(alarm=("ai1_anomaly", "sum"), hold=("hold", "sum"), n=("hold", "size")).reset_index()
    g["order"] = g.state.ne("시험 정상")
    return g.sort_values(["ai1_model_version", "order", "state"])


def show(k, c):
    print(f"\n===== {k} | {c['method']} =====")
    print(f"데이터      {c['data']}\n센서        {c['sensor']}\n오경보      {c['fa']}\n손상 탐지   {c['det']}\nAUC         {c['auc']}\n검증 상태   {c['status']}")
    print(f"우리 교량   {HW_FIT[k]}")
    g = breakdown(c["id"])
    if g is None:
        print("\n손상별 결과: 구간별 점수를 저장하지 않아 없음")
        return
    for ver, v in g.groupby("ai1_model_version", sort=False):
        print(f"\n공개 데이터 결과 (버전 {ver})")
        for r in v.itertuples():
            p = r.alarm / r.n
            print(f"  이상 {p * 100:5.1f}% [{'#' * round(p * 20):<20}] {r.alarm}/{r.n}  {r.state}" + (f"  (판정 보류 {r.hold})" if r.hold else ""))


def menu(cards):
    print("\nAI① 모델 선택\n  d. 다리 설계 조건으로 모델 추천받기\n  -- 모델별 공개 데이터 결과 --")
    for i, (k, c) in enumerate(cards.items(), 1):
        print(f"  {i}. {k}  {c['method']}" + ("   ← 우리 교량에 적용" if k == "B2" else ""))
    print("  q. 끝내기")


def pick(text, cards):
    text = text.strip().upper()
    if text in cards:
        return text
    return list(cards)[int(text) - 1] if text.isdecimal() and 1 <= int(text) <= len(cards) else None


def main(argv):
    cards = load_cards()
    if argv:
        k = pick(argv[0], cards)
        if not k:
            raise SystemExit(f"모델 이름은 {', '.join(cards)} 중 하나")
        return show(k, cards[k])
    while True:
        menu(cards)
        try:
            s = input("선택 (Enter = d): ").strip() or "d"
            if s.lower() == "d":
                show_recommend(ask_design(), cards)
                continue
        except (EOFError, KeyboardInterrupt):
            return
        if s.lower() == "q":
            return
        k = pick(s, cards)
        show(k, cards[k]) if k else print("목록에 없는 번호입니다")


def _self_test():
    cards = load_cards()
    assert set(cards) == set(HW_FIT) and len(cards) == 8
    for k, want in {"B2": (20, 32, 0, 3), "C1": (7, 7, 0, 17), "A3": (6, 16, 0, 2)}.items():      # 손상, 시험 정상
        g = breakdown(cards[k]["id"])
        n, d = g[g.state == "시험 정상"], g[g.state != "시험 정상"]
        assert (d.alarm.sum(), d.n.sum(), n.alarm.sum(), n.n.sum()) == want, k
    assert breakdown(cards["B1"]["id"]) is None
    assert pick("5", cards) == "B2" and pick("c1", cards) == "C1" and pick("9", cards) is None and pick("0", cards) is None
    assert set(NEEDS) == set(cards)
    rec = lambda **kw: recommend({**OUR_BRIDGE, **kw}, cards)[:2]
    assert rec() == (["B2"], [])
    assert rec(accel=0, strain=2, load=1) == (["C1"], []) and rec(accel=0, strain=2, load=1, temp=False) == ([], [])
    assert rec(accel=8, load=3) == ([], ["B1"]) and rec(accel=3, load=4) == ([], ["E1"]) and rec(accel=2, load=2) == ([], ["A1", "A2", "A3"])
    print("모델 선택 점검 통과")


if __name__ == "__main__":
    _self_test() if "--test" in sys.argv else main(sys.argv[1:])
