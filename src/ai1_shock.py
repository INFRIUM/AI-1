"""
AI① 충격 감지 (B2 와 별개): HW 가 1초마다 보내는 요약값으로 평상시 범위를 학습하고, 벗어난 충격을 이상으로 잡는다.

입력 (1초 1건, JSON 객체 또는 배열)
  measured_at : ISO 8601 UTC 밀리초 'YYYY-MM-DDTHH:MM:SS.sssZ' (그 1초의 시작)
  bridge, bridge_id
  S1_peak_g   : 그 1초 안 z축 |가속도 − 평균| 최대값 (g)   ← 필수
  S1_rms_g    : 그 1초 z축 RMS (평균 제거, g)              ← 선택
  S2_peak_g, S2_rms_g                                         ← S2 가 있으면

판정 (센서별)
  - 처음 BASELINE_N 초(기본 300초 = 5분)를 정상으로 학습: peak 의 중앙값 m, MAD.
  - 임계값 = max(m + K·1.4826·MAD, RATIO·m, FLOOR_G)   (K=8, RATIO=3, FLOOR_G=0.03 g)
  - 학습 후에는 기준을 고정(충격을 정상으로 배우지 않게). 기준은 results/hw/shock/baseline.json 에 저장해 재시작해도 유지.
  - 어느 센서든 peak > 임계값 → 그 1초 이상. 이상 초가 2초 이내로 이어지면 한 충격 이벤트로 묶는다.
출력: results/hw/shock/events.jsonl (이벤트 시작·끝·최대 점수), 실행기 창에 표시.
AI② 운영 수신 준비 후 AI1_SHOCK_SEND=1로 실행하면 기존 B2 주소·토큰으로 SHOCK_EVENT를 보낸다.
B2 용 의도 타격도 여기서는 충격으로 잡힌다 (B2 판정과는 무관).
"""
import json
import os
import re
import statistics
import threading
import time
from datetime import datetime, timezone

from config import ROOT

OUT = ROOT / "results" / "hw" / "shock"
BASELINE_N = int(os.environ.get("AI1_SHOCK_BASELINE_S", "300"))
K, RATIO, FLOOR_G, MERGE_GAP_S = 8.0, 3.0, 0.03, 2.0
ISO_MS_Z = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
SENSORS = ("S1", "S2")

_lock = threading.Lock()
_state = None          # {"baseline": {bid: {sensor: {...}}}, "collect": {bid: {sensor: [...]}}}
_open = {}             # bid -> 진행 중 이벤트
_seen = {}             # bid -> ({measured_at: 결과}, 순서)  중복 방지 (최근 SEEN_MAX 건)
_last_t = {}           # bid -> 마지막으로 순서대로 처리한 시각
SEEN_MAX = 7200
IDLE_CLOSE_S = 10      # 값이 이만큼 안 들어오면 열린 이벤트를 닫는다 (받은 시각 기준)
latest = {}            # bid -> 마지막 1초 판정 (화면 표시용, ai1_console)


def status():
    """학습 진행률·임계값 (GET /api/v1/live/status)"""
    with _lock:
        st = _load()
        out = {}
        for bid, base in st["baseline"].items():
            out[bid] = {"state": "OK", "thresholds_g": {s: round(b["threshold_g"], 4) for s, b in base.items()},
                        "baseline": base}
        for bid, col in st["collect"].items():
            out[bid] = {"state": "BASELINE_COLLECTING", "collected_s": len(col.get("S1", [])), "need_s": BASELINE_N}
        return out


def grade(ratio):
    """화면 표시용 등급. AI② 기준(#27, 2026-12-10)과 같은 경계이며 공식 등급은 AI②가 정한다"""
    return "정상" if ratio <= 1 else "주의" if ratio <= 2 else "경고" if ratio <= 3 else "위험"


def _t(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc).timestamp()


def _load():
    global _state
    if _state is None:
        f = OUT / "baseline.json"
        _state = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"baseline": {}, "collect": {}}
    return _state


def _save():
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "baseline.json.tmp"
    tmp.write_text(json.dumps(_state, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, OUT / "baseline.json")


def _emit(ev, log):
    ev = dict(ev, judged_at=datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "events.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    log(f"[충격] {grade(ev['score_ratio'])} {ev['bridge']} ({ev['bridge_id']}) {ev['start_at']} ~ {ev['end_at']} "
        f"{ev['duration_s']:.0f}초 최대 {ev['max_peak_g']:.3f}g (임계 {ev['threshold_g']:.3f}g, x{ev['score_ratio']:.1f}) {ev['top_sensor']}")


_last_failure = [None]


def send_pending(log):
    """AI②가 받은 마지막 위치를 저장하고, 실패하면 같은 이벤트부터 재시도한다."""
    from ai1_b2_messages import post, shock_event

    events = OUT / "events.jsonl"
    if not events.exists():
        return
    checkpoint = OUT / "sent_offset"
    offset = int(checkpoint.read_text(encoding="ascii")) if checkpoint.exists() else 0
    with events.open("rb") as stream:
        if offset > stream.seek(0, os.SEEK_END):
            raise ValueError("SHOCK events.jsonl is shorter than its send checkpoint")
        stream.seek(offset)
        while line := stream.readline():
            if not line.endswith(b"\n"):
                break
            message = shock_event(json.loads(line))
            ok, result = post(message)
            failure = None if ok else (message["shock_event_id"], result)
            if ok or failure != _last_failure[0]:              # 같은 실패는 한 번만 표시 (재시도는 계속)
                log(f"[SHOCK_EVENT] {message['bridge_id']} {message['start_at']} {message['shock_event_id']} {result}"
                    + ("" if ok else " 전송 실패, 보관하고 계속 재시도"))
            _last_failure[0] = failure
            if not ok:
                break
            tmp = checkpoint.with_suffix(".tmp")
            tmp.write_text(str(stream.tell()), encoding="ascii")
            os.replace(tmp, checkpoint)


def run_sender(stop, log):
    from ai1_b2_messages import TOKEN, URL

    if os.environ.get("AI1_SHOCK_SEND") != "1" or not URL or not TOKEN:
        return
    while not stop.is_set():
        try:
            send_pending(log)
        except (OSError, ValueError, KeyError) as exc:
            log(f"[SHOCK_EVENT] {type(exc).__name__}: {exc}")
        stop.wait(5)


def validate(r):
    errs = [{"field": k, "msg": "필수"} for k in ("measured_at", "bridge", "bridge_id", "S1_peak_g") if r.get(k) in (None, "")]
    if r.get("measured_at") and not ISO_MS_Z.match(str(r["measured_at"])):
        errs.append({"field": "measured_at", "msg": "ISO 8601 UTC 밀리초 'YYYY-MM-DDTHH:MM:SS.sssZ'"})
    for s in SENSORS:
        v = r.get(f"{s}_peak_g")
        if v is not None:
            try:
                float(v)
            except (TypeError, ValueError):
                errs.append({"field": f"{s}_peak_g", "msg": "숫자"})
    return errs


def judge(r, log=print):
    """1초 1건 판정. 반환: {"state": BASELINE_COLLECTING|OK, "anomaly": bool, ...}"""
    with _lock:
        st = _load()
        bid = str(r["bridge_id"])
        seen = _seen.setdefault(bid, ({}, []))
        if r["measured_at"] in seen[0]:                       # 같은 bridge_id·measured_at 중복 → 다시 판정 안 함
            return dict(seen[0][r["measured_at"]], duplicate=True)
        res = _judge(st, bid, r, log)
        if not res.get("late"):
            latest[bid] = dict(res, rx=time.time(), at=_t(r["measured_at"]), peak_g=float(r[f"{res.get('top_sensor', 'S1')}_peak_g"]))
        seen[0][r["measured_at"]] = res
        seen[1].append(r["measured_at"])
        if len(seen[1]) > SEEN_MAX:
            seen[0].pop(seen[1].pop(0), None)
        return res


def _judge(st, bid, r, log):
    if True:
        peaks = {s: float(r[f"{s}_peak_g"]) for s in SENSORS if r.get(f"{s}_peak_g") is not None}
        base = st["baseline"].get(bid)
        if base is None:
            col = st["collect"].setdefault(bid, {})
            for s, v in peaks.items():
                col.setdefault(s, []).append(v)
            n = len(col.get("S1", []))
            if n >= BASELINE_N:
                base = {}
                for s, vals in col.items():
                    m = statistics.median(vals)
                    mad = statistics.median(abs(v - m) for v in vals)
                    base[s] = {"median_g": m, "mad_g": mad, "n": len(vals),
                               "threshold_g": max(m + K * 1.4826 * mad, RATIO * m, FLOOR_G)}
                st["baseline"][bid] = base
                st["collect"].pop(bid, None)
                log(f"[충격] {bid} 정상 기준 확정 ({n}초): " + ", ".join(f"{s} 임계 {b['threshold_g']:.3f}g" for s, b in base.items()))
            if n % 30 == 0 or base is not None:
                _save()
            if base is None:
                return {"state": "BASELINE_COLLECTING", "anomaly": False, "collected_s": n, "need_s": BASELINE_N}

        ratios = {s: peaks[s] / base[s]["threshold_g"] for s in peaks if s in base}
        top = max(ratios, key=ratios.get)
        anomaly = ratios[top] > 1.0
        t = _t(r["measured_at"])
        last = _last_t.get(bid)
        if last is not None and t < last:                      # 늦게 재전송된 값: 따로 1초짜리 이벤트로 기록
            if anomaly:
                _emit({"bridge": r["bridge"], "bridge_id": bid, "start_at": r["measured_at"], "end_at": r["measured_at"],
                       "duration_s": 1, "max_peak_g": peaks[top], "threshold_g": base[top]["threshold_g"],
                       "score_ratio": ratios[top], "top_sensor": top, "late": True}, log)
            return {"state": "OK", "anomaly": anomaly, "score_ratio": round(ratios[top], 3), "top_sensor": top, "late": True}
        _last_t[bid] = t
        ev = _open.get(bid)
        if ev and t - ev["_t_end"] > MERGE_GAP_S:            # 이전 이벤트 닫기
            _close(bid, log)
            ev = None
        if anomaly:
            if ev is None:
                ev = _open[bid] = {"bridge": r["bridge"], "bridge_id": bid, "start_at": r["measured_at"], "_t_start": t,
                                   "max_peak_g": 0.0, "score_ratio": 0.0}
                log(f"[충격] {grade(ratios[top])} 감지 시작 {r['bridge']} ({bid}) {r['measured_at']} {top} {peaks[top]:.3f}g (x{ratios[top]:.1f})")
            ev["end_at"], ev["_t_end"] = r["measured_at"], t
            if ratios[top] > ev["score_ratio"]:
                ev.update(score_ratio=ratios[top], max_peak_g=peaks[top], top_sensor=top, threshold_g=base[top]["threshold_g"])
        return {"state": "OK", "anomaly": anomaly, "score_ratio": round(ratios[top], 3), "top_sensor": top}


def _close(bid, log):
    ev = _open.pop(bid)
    ev["duration_s"] = ev["_t_end"] - ev["_t_start"] + 1
    ev = {k: v for k, v in ev.items() if not k.startswith("_")}
    _emit(ev, log)


def flush(log=print, now=None):
    """값이 끊겼을 때만 열린 이벤트를 닫는다 (실행기 루프에서 주기적으로 호출).
    값이 들어오는 동안은 _judge 가 계측 시각으로 닫는다. 계측 시각을 지금과 비교하면 밀려서 온 값이 1초씩 쪼개진다."""
    now = now if now is not None else time.time()
    with _lock:
        for bid in [b for b in _open if now - latest[b]["rx"] > IDLE_CLOSE_S]:
            _close(bid, log)


def _self_test():
    import random
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    global OUT, BASELINE_N, _state
    OUT, BASELINE_N, _state = Path(tempfile.mkdtemp()), 60, None
    logs = []
    rnd = random.Random(0)
    t0 = _t("2026-12-10T00:00:00.000Z")

    def rec(i, p):
        ts = datetime.fromtimestamp(t0 + i, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + "000Z"
        return {"measured_at": ts, "bridge": "TRUSS", "bridge_id": "BRIDGE_DEV", "S1_peak_g": p}

    out = [judge(rec(i, 0.008 + rnd.random() * 0.004), logs.append) for i in range(60)]
    assert out[0]["state"] == "BASELINE_COLLECTING" and out[-1]["state"] == "OK"
    normal = [judge(rec(i, 0.008 + rnd.random() * 0.004), logs.append) for i in range(60, 120)]
    assert not any(o["anomaly"] for o in normal)
    hit = [judge(rec(i, p), logs.append) for i, p in ((120, 0.4), (121, 0.12), (122, 0.01))]
    assert hit[0]["anomaly"] and hit[1]["anomaly"] and not hit[2]["anomaly"]
    judge(rec(130, 0.01), logs.append)                       # 2초 넘게 조용 → 이벤트 닫힘
    _state = None                                            # 재시작해도 기준 유지
    assert judge(rec(131, 0.5), logs.append)["anomaly"]
    assert judge(rec(131, 0.5), logs.append).get("duplicate")          # 중복
    late = judge(rec(125, 0.6), logs.append)                            # 늦은 재전송
    assert late["anomaly"] and late["late"]
    assert status()["BRIDGE_DEV"]["state"] == "OK"
    flush(logs.append)                                                  # 계측 시각이 오래됐어도 값이 들어오는 중이면 안 닫음
    assert "BRIDGE_DEV" in _open
    judge(rec(132, 0.1), logs.append)
    flush(logs.append, now=time.time() + IDLE_CLOSE_S + 1)
    assert not _open
    assert [grade(x) for x in (1, 1.01, 2, 2.01, 3, 3.01)] == ["정상", "주의", "주의", "경고", "경고", "위험"]
    evs = [json.loads(x) for x in (OUT / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(evs) == 3 and evs[1].get("late") and evs[0]["duration_s"] == 2 and abs(evs[0]["max_peak_g"] - 0.4) < 1e-9
    with patch("ai1_b2_messages.post", side_effect=[(False, "HTTP 422"), (True, "HTTP 201"),
                                                   (True, "HTTP 200"), (True, "HTTP 201")]) as post:
        send_pending(logs.append)
        assert not (OUT / "sent_offset").exists()
        send_pending(logs.append)
        send_pending(logs.append)
        messages = [call.args[0] for call in post.call_args_list]
        assert len(messages) == 4 and messages[0] == messages[1]
        assert all(m["message_type"] == "SHOCK_EVENT" and not m["demo"] for m in messages)
        assert len({m["shock_event_id"] for m in messages}) == 3
        assert messages[0]["max_peak_g"] == evs[0]["max_peak_g"]
    print("\n".join(logs))
    print("충격 감지 점검 통과")


if __name__ == "__main__":
    import sys
    if "--test" in sys.argv:
        _self_test()
    elif "--reset" in sys.argv:                               # 센서 설정이 바뀌면 학습 다시 (실행기 끈 상태에서)
        f = OUT / "baseline.json"
        if f.exists():
            f.rename(OUT / f"baseline_old_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json")
        print("충격 감지 기준 초기화: 다음 300초를 다시 학습합니다")
