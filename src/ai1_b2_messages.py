"""
AI① → AI② 실시간 메시지 (#27 AI② 답변 7555347539 3-1·3-2, AI① 답변 7555501347)

  B2_RESULT   충격 판정 1건마다, 판정 직후 (정상·이상·판정 보류 모두)
  AI1_STATUS  10초마다, 교량마다 (AI① 동작 상태와 마지막 판정)

- 중복 키 impact_event_id, 정렬 impact_at (ISO 8601 UTC 밀리초 "…Z"). impact_at 은 HW 값을 바꾸지 않는다.
- 전송: JSON HTTP POST. 주소·토큰은 환경변수 AI2_B2_URL, AI2_B2_TOKEN (메신저로 받음, 저장소에 적지 않음).
  주소가 비어 있으면 보내지 않고 results/hw/b2_messages/outbox.jsonl 에 쌓는다 (나중에 --flush 로 전송).
- 응답: 201 새로 받음 / 200 이미 받음 → 성공. 422 등 4xx → 재전송하지 않고 실패 기록. 5xx·연결 실패 → 1·2·4…초(최대 60초) 재전송.

실행:
  python src/ai1_b2_messages.py --test                                   → 로컬 가짜 AI② 서버로 점검
  python src/ai1_b2_messages.py --from-csv <ai1_results.csv> [--fake-start 2026-12-10T05:00:00Z]
        → 결과 CSV 의 판정을 impact_at 순서로 B2_RESULT 로 보냄 (impact_at·impact_event_id 가 없으면 --fake-start 로 임시 생성)
  python src/ai1_b2_messages.py --status --bridge BOX --bridge-id BRIDGE_DEV [--state OK] [--count 6]   → AI1_STATUS 10초마다
  python src/ai1_b2_messages.py --flush                                  → outbox 에 쌓인 메시지 전송
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from config import ROOT

def load_env(path=ROOT / ".env.ai1"):
    """프로젝트 폴더의 .env.ai1 (KEY=VALUE, git 제외) 을 읽어 환경변수가 비어 있으면 채운다. 토큰은 저장소에 올리지 않는다"""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


load_env()
URL = os.environ.get("AI2_B2_URL", "")
TOKEN = os.environ.get("AI2_B2_TOKEN", "")
OUTBOX = ROOT / "results" / "hw" / "b2_messages" / "outbox.jsonl"
FAILED = ROOT / "results" / "hw" / "b2_messages" / "failed.jsonl"
STATES = ("OK", "BASELINE_COLLECTING", "ERROR")          # ai1_state 값 (#27 AI① 답변에서 확정)
MAX_RETRIES, MAX_BACKOFF_S, TIMEOUT_S = 6, 60, 5


def iso_utc(ts):
    """datetime/Timestamp → '2026-12-15T05:12:30.123Z'"""
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond // 1000:03d}Z"


def now_utc():
    return iso_utc(datetime.now(timezone.utc))


def shock_event(event):
    """확정된 충격 기록을 AI② 계약 형식으로 변환한다."""
    event_key = json.dumps([event["bridge_id"], event["start_at"]])
    event_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"ai1:shock:{event_key}"))
    fields = ("bridge", "bridge_id", "start_at", "end_at", "duration_s",
              "max_peak_g", "threshold_g", "score_ratio", "top_sensor")
    return {
        "message_type": "SHOCK_EVENT",
        "shock_event_id": event_id,
        **{key: event[key] for key in fields},
        "ai1_model": "SHOCK",
        "ai1_model_version": "1.0",
        "judged_at": event.get("judged_at", event["end_at"]),
        "demo": False,
    }


def _num(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v) else float(v)


def b2_result(row, judged_at=None):
    """공통 형식 결과 1행 (ai1_hw_b2.to_common 출력) → B2_RESULT"""
    hold = str(row.get("hold")).lower() == "true"
    anomaly = None if hold else (str(row.get("ai1_anomaly")).lower() == "true")
    ev = str(row["impact_event_id"])
    return {
        "message_type": "B2_RESULT",
        "message_id": f"ai1-{ev}-{row.get('ai1_model_version', '')}",       # 재전송해도 같은 값
        "impact_event_id": ev,
        "bridge": str(row["dataset"]).replace("demo_", "").replace("hw_", "").upper(),
        "bridge_id": "" if pd.isna(row.get("bridge_id")) else str(row.get("bridge_id", "")),   # BE 교량 ID, HW 값 그대로
        "ai1_model": row.get("ai1_model", "B2_HW_FREEDECAY_FREQ"),
        "ai1_model_version": str(row.get("ai1_model_version", "")),
        "ai1_baseline_id": str(row.get("ai1_baseline_id", "")),
        "impact_at": str(row["impact_at"]),
        "judged_at": judged_at or now_utc(),
        "score_ratio": None if hold else _num(row.get("score_ratio")),
        "anomaly_score": _num(row.get("anomaly_score")),
        "ai1_threshold": _num(row.get("ai1_threshold")),
        "ai1_anomaly": anomaly,
        "hold": hold,
        "hold_code": "" if pd.isna(row.get("hold_code")) else str(row.get("hold_code")),
        "hold_reason": "" if pd.isna(row.get("hold_reason")) else str(row.get("hold_reason")),
        **{k: _num(row.get(k)) for k in ("ind_f1_hz", "ind_f2_hz", "ind_d_f1_pct", "ind_d_f2_pct", "ind_decay_s", "ind_peak_ratio1")},
        "demo": "시연" in str(row.get("ai1_validation", "")) or str(row.get("ai1_model_version")) == "demo",
    }


def ai1_status(bridge, state="OK", version="1.0", last=None, status_at=None, bridge_id="", demo=False):
    assert state in STATES, state
    st = status_at or now_utc()
    return {"message_type": "AI1_STATUS", "message_id": f"ai1-status-{bridge}-{st.replace(':', '').replace('-', '')}",
            "bridge": bridge, "bridge_id": bridge_id or (last or {}).get("bridge_id", ""), "status_at": st, "ai1_state": state, "ai1_model_version": version,
            "last_impact_event_id": (last or {}).get("impact_event_id", ""), "last_impact_at": (last or {}).get("impact_at", ""),
            "demo": bool(demo)}                                    # AI② 수신 서버 필수 필드 (2026-12-10 확인)


def post(msg, url=None, token=None):
    """1건 POST. 반환: (성공 여부, 상태 문자열)"""
    url = URL if url is None else url
    token = TOKEN if token is None else token
    data = json.dumps(msg, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    err = ""
    for attempt in range(MAX_RETRIES + 1):
        if attempt:
            time.sleep(min(MAX_BACKOFF_S, 2 ** (attempt - 1)))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers, method="POST"),
                                        timeout=TIMEOUT_S) as r:
                return True, f"HTTP {r.status}"
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}"
            if e.code < 500:
                return False, err                    # 형식 오류 등: 다시 보내도 같음
        except (urllib.error.URLError, OSError) as e:
            err = f"{type(e).__name__}"
    return False, f"{err} (재전송 {MAX_RETRIES}회 후 실패)"


def deliver(msgs, url=None, token=None):
    """주소가 있으면 순서대로 POST, 실패는 failed.jsonl. 주소가 없으면 outbox.jsonl 에 쌓는다"""
    url = URL if url is None else url
    if not url:
        OUTBOX.parent.mkdir(parents=True, exist_ok=True)
        with open(OUTBOX, "a", encoding="utf-8") as f:
            for m in msgs:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        return {"queued": len(msgs), "sent": 0, "failed": 0}
    sent = failed = 0
    for m in msgs:
        ok, why = post(m, url, token)
        if ok:
            sent += 1
        else:
            failed += 1
            FAILED.parent.mkdir(parents=True, exist_ok=True)
            with open(FAILED, "a", encoding="utf-8") as f:
                f.write(json.dumps({"error": why, "message": m}, ensure_ascii=False) + "\n")
    return {"queued": 0, "sent": sent, "failed": failed}


def results_to_messages(csv_path, fake_start=None, gap_s=40):
    """결과 CSV → impact_at 순서의 B2_RESULT 목록. impact_at·impact_event_id 가 없으면 fake_start 부터 gap_s 간격으로 임시 생성"""
    df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
    for c in ("impact_at", "impact_event_id"):
        df[c] = df[c].astype(object) if c in df else pd.Series([np.nan] * len(df), index=df.index, dtype=object)
    miss = df.impact_at.isna() | df.impact_event_id.isna()
    if miss.any():
        if not fake_start:
            raise SystemExit("impact_at/impact_event_id 가 없는 행이 있음: --fake-start 로 임시 시각을 주세요 (시연용)")
        base = pd.Timestamp(fake_start)
        order = df[miss].sort_values(["dataset", "window_start_us", "experiment_id"]).index
        for i, idx in enumerate(order):
            df.loc[idx, "impact_at"] = iso_utc(base + pd.Timedelta(seconds=gap_s * i))
            df.loc[idx, "impact_event_id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{df.loc[idx, 'experiment_id']}|{df.loc[idx, 'window_start_us']}"))
    df = df.sort_values("impact_at")
    msgs = []
    for _, r in df.iterrows():
        judged = iso_utc(pd.Timestamp(r.impact_at) + pd.Timedelta(seconds=32))    # 시연: 자유 진동 30초 + 처리 2초 가정
        msgs.append(b2_result(r, judged_at=judged if miss.any() else None))
    return msgs


def _self_test():
    """로컬 가짜 AI② 서버: impact_event_id 중복이면 200, 새것이면 201, 처음 1번은 503 (재전송 확인), 형식 오류 422"""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    seen, calls = set(), {"n": 0, "auth": set()}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            calls["n"] += 1
            calls["auth"].add(self.headers.get("Authorization", ""))
            m = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if calls["n"] == 1:
                code = 503
            elif m.get("message_type") not in ("B2_RESULT", "AI1_STATUS"):
                code = 422
            elif m["message_type"] == "B2_RESULT" and m["impact_event_id"] in seen:
                code = 200
            else:
                code = 201
                if m["message_type"] == "B2_RESULT":
                    seen.add(m["impact_event_id"])
            self.send_response(code)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/api/v1/ai1/b2-messages"
    demo = ROOT / "results" / "hw" / "b2_demo" / "ai1_results.csv"
    msgs = results_to_messages(demo, fake_start="2026-12-10T05:00:00Z")
    assert len(msgs) == 120 and len({m["impact_event_id"] for m in msgs}) == 120
    assert all(msgs[i]["impact_at"] <= msgs[i + 1]["impact_at"] for i in range(len(msgs) - 1)), "impact_at 순서"
    assert all(m["demo"] for m in msgs) and all(len(m["impact_at"]) == 24 and m["impact_at"].endswith("Z") for m in msgs)
    r1 = deliver(msgs[:5], url, "test-token")                 # 첫 요청 503 → 재전송 후 성공
    r2 = deliver(msgs[:2], url, "test-token")                 # 같은 impact_event_id 다시 → 200 (성공으로 셈)
    r3 = deliver([{"message_type": "WRONG"}], url, "test-token")   # 형식 오류 → 422, 재전송 안 함
    st = ai1_status("BOX", "OK", "demo", last=msgs[-1], status_at="2026-12-10T06:00:00.000Z", bridge_id="BRIDGE_DEV")
    assert st["bridge_id"] == "BRIDGE_DEV"
    r4 = deliver([st], url, "test-token")
    srv.shutdown()
    print("결과:", r1, r2, r3, r4, "| 서버 요청 수", calls["n"], "| 인증", calls["auth"])
    print("B2_RESULT 예:", json.dumps(msgs[0], ensure_ascii=False)[:400])
    print("AI1_STATUS 예:", json.dumps(st, ensure_ascii=False))
    assert r1 == {"queued": 0, "sent": 5, "failed": 0} and r2["sent"] == 2 and r3["failed"] == 1 and r4["sent"] == 1
    assert calls["auth"] == {"Bearer test-token"}
    print("전송기 점검 통과")


if __name__ == "__main__":
    a = sys.argv
    if "--test" in a:
        if FAILED.exists():
            FAILED.unlink()
        _self_test()
        if FAILED.exists():
            FAILED.unlink()                                      # 점검에서 일부러 만든 실패 기록은 지운다
    elif "--from-csv" in a:
        fake = a[a.index("--fake-start") + 1] if "--fake-start" in a else None
        print(deliver(results_to_messages(a[a.index("--from-csv") + 1], fake)), "→", URL or OUTBOX)
    elif "--status" in a:
        bridge = a[a.index("--bridge") + 1]
        state = a[a.index("--state") + 1] if "--state" in a else "OK"
        bid = a[a.index("--bridge-id") + 1] if "--bridge-id" in a else ""
        n = int(a[a.index("--count") + 1]) if "--count" in a else 6
        for k in range(n):
            print(deliver([ai1_status(bridge, state, bridge_id=bid)]))
            if k + 1 < n:
                time.sleep(10)
    elif "--flush" in a:
        if not URL:
            raise SystemExit("AI2_B2_URL 이 비어 있음")
        msgs = [json.loads(l) for l in open(OUTBOX, encoding="utf-8")] if OUTBOX.exists() else []
        r = deliver(msgs)
        print(r)
        if r["failed"] == 0 and OUTBOX.exists():
            OUTBOX.unlink()
    else:
        print(__doc__)
