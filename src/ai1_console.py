"""
AI① 실행기 화면: 맨 아래 한 줄은 1초마다 갱신되는 현황, 그 위에는 충격·B2·전송·오류만 쌓인다 (시각은 KST).
표시만 담당하고 판정·전송 값은 바꾸지 않는다. 화면이 아닌 파일로 출력하면 현황은 10초마다 한 줄씩 남긴다.
"""
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
RED, ORANGE, YELLOW, GREEN, CYAN = "1;31", "38;5;208", "33", "32", "36"
GRADE_COLOR = {"정상": GREEN, "주의": YELLOW, "경고": ORANGE, "위험": RED}
HW_STALE_S, AI2_STALE_S, LAG_S = 10, 30, 10
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z")
_lock = threading.Lock()
_line = ""                                                  # 지금 맨 아래에 떠 있는 현황 줄
info = {"ai2_ok": None, "ai2_err": "", "shock": 0, "b2": 0}


def tty():
    return sys.stdout.isatty()


def paint(text, color):
    return f"\033[{color}m{text}\033[0m" if tty() and color else text


def kst(text):
    """문장 안의 UTC 시각을 KST 시:분:초로"""
    return _ISO.sub(lambda m: datetime.fromisoformat(m[0].replace("Z", "+00:00")).astimezone(KST).strftime("%H:%M:%S"), text)


def fit(text, width):
    """한글 2칸 기준으로 자르기 (줄이 넘어가면 제자리 갱신이 깨진다)"""
    out, used = "", 0
    for ch in text:
        used += 2 if unicodedata.east_asian_width(ch) in "WFA" else 1
        if used > width:
            break
        out += ch
    return out


def color_of(m):
    if m.startswith("[SHOCK_EVENT]"):
        return GREEN if re.search(r"HTTP 20\d", m) else RED
    if "기준 확정" in m:
        return GREEN
    g = re.match(r"\[충격\] (주의|경고|위험) ", m)
    if g:
        return GRADE_COLOR[g[1]]
    if re.search(r"\b(422|503)\b|실패|찾을 수 없음", m):
        return RED
    return YELLOW if "보류" in m else CYAN


def say(m, color=None):
    """남겨 둘 소식 한 줄"""
    if m.startswith("[충격]") and "~" in m:
        info["shock"] += 1
    text = f"{datetime.now(KST):%H:%M:%S}  {kst(m)}"
    with _lock:
        if tty():
            sys.stdout.write("\r\033[K" + paint(text, color or color_of(m)) + "\n" + _line)
        else:
            sys.stdout.write(text + "\n")
        sys.stdout.flush()


def ai2_result(ok):
    """AI1_STATUS 전송 결과. 끊기거나 다시 연결될 때만 소식으로 남긴다"""
    if ok:
        if info["ai2_err"]:
            say("AI② 다시 연결됨", GREEN)
        info.update(ai2_ok=time.time(), ai2_err="")
    elif not info["ai2_err"]:
        info["ai2_err"] = "실패"
        say("AI② 전송 실패: 지훈에게 AI② 서버가 켜져 있는지 확인 (자세한 내용 results/hw/b2_messages/failed.jsonl)", RED)


def status_text(bid, latest, now=None):
    """현황 한 줄. 반환: (문장, 색). latest = ai1_shock.latest[bid] 또는 None"""
    from ai1_shock import grade
    now = time.time() if now is None else now
    if latest is None:
        head, color = "○ HW 1초 값 기다리는 중", YELLOW
    elif now - latest["rx"] > HW_STALE_S:
        head, color = f"× HW 값 끊김 ({now - latest['rx']:.0f}초째)", RED
    elif latest["state"] == "BASELINE_COLLECTING":
        head, color = f"○ 정상 학습 중 {latest['collected_s']}/{latest['need_s']}", YELLOW
    else:
        r = latest["score_ratio"]
        bar = "#" * min(10, int(r * 10)) + "-" * (10 - min(10, int(r * 10)))
        head = (f"{'▲ 충격! ' + grade(r) if latest['anomaly'] else '● 정상'} {latest['top_sensor']} {latest['peak_g']:.3f}g "
                f"[{bar}] 기준의 {r * 100:.0f}%")
        color = GRADE_COLOR[grade(r)]
    lag = latest["rx"] - latest["at"] if latest else 0
    if lag > LAG_S:                                         # 밀린 값: 지금 상태가 아니라 그때 상태
        head = f"[{f'{lag / 60:.0f}분' if lag >= 60 else f'{lag:.0f}초'} 지연] " + head
        color = YELLOW if color == GREEN else color
    ok = info["ai2_ok"]
    if info["ai2_err"] or (ok and now - ok > AI2_STALE_S):
        ai2 = "AI② 끊김"
        color = RED
    else:
        ai2 = "AI② 연결됨" if ok else "AI② 확인 중"
    return f"{datetime.fromtimestamp(now, KST):%H:%M:%S}  {bid} {head} | {ai2} | 충격 {info['shock']} B2 {info['b2']}", color


def run(stop, bids):
    """현황 줄 갱신 스레드"""
    global _line
    import ai1_shock
    if tty():
        os.system("")                                       # Windows 콘솔에서 색·줄 지우기 켜기
    n = 0
    while not stop.is_set():
        parts = [status_text(b, ai1_shock.latest.get(b)) for b in bids]
        text = "  ||  ".join(p[0] for p in parts)
        color = next((c for c in (RED, ORANGE, YELLOW) if any(p[1] == c for p in parts)), GREEN)
        with _lock:
            if tty():
                _line = paint(fit(text, shutil.get_terminal_size().columns - 1), color)
                sys.stdout.write("\r\033[K" + _line)
            elif n % 10 == 0:
                sys.stdout.write(text + "\n")
            sys.stdout.flush()
        n += 1
        stop.wait(1)


def _self_test():
    t = 1_800_000_000.0
    ok = {"rx": t, "at": t - 1, "state": "OK", "anomaly": False, "score_ratio": 0.33, "top_sensor": "S1", "peak_g": 0.012}
    info["ai2_ok"] = t
    cases = [(None, "기다리는 중", YELLOW), (dict(ok, state="BASELINE_COLLECTING", collected_s=120, need_s=300), "120/300", YELLOW),
             (ok, "● 정상", GREEN), (dict(ok, anomaly=True, score_ratio=39.8, peak_g=1.475), "▲ 충격! 위험", RED),
             (dict(ok, anomaly=True, score_ratio=2.5, peak_g=0.093), "▲ 충격! 경고", ORANGE),
             (dict(ok, anomaly=True, score_ratio=1.4, peak_g=0.053), "▲ 충격! 주의", YELLOW),
             (dict(ok, at=t - 480), "[8분 지연] ● 정상", YELLOW),
             (dict(ok, rx=t - 25), "끊김 (25초째)", RED)]
    for latest, want, color in cases:
        text, c = status_text("BRIDGE_DEV", latest, t)
        assert want in text and c == color, text
        print(text)
    assert "AI② 끊김" in status_text("BRIDGE_DEV", ok, t + 31)[0]
    assert kst("2026-12-09T17:39:00.740Z") == "02:39:00" and fit("가나다", 4) == "가나"
    assert color_of("[SHOCK_EVENT] x HTTP 201") == GREEN and color_of("[SHOCK_EVENT] x HTTP 422") == RED
    print("화면 점검 통과")


if __name__ == "__main__" and "--test" in sys.argv:
    _self_test()
