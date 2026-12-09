"""
AI① 수신 서버: HW(Pi4) → AI① 충격 파일 자동 업로드 (#27 AI① 답변 7555501347 "운영 중 자동 전달")

  POST /api/v1/b2/impacts   multipart/form-data
       meta     : JSON (manifest 한 행과 같은 필드: impact_event_id, impact_at, bridge, bridge_id, damage_level, pretest, …)
       waveform : CSV 파일 (relative_time_s, S1_x, S1_y, S1_z [, S2_x, S2_y, S2_z])
       헤더 Authorization: Bearer <AI1_INGEST_TOKEN>
  응답  201 새로 받음 {"status":"received","impact_event_id":…}
        200 이미 받은 impact_event_id (다시 판정하지 않음) {"status":"duplicate",…}
        401 토큰 없음·불일치 / 422 형식 오류 {"detail":[…]} / 503 잠시 처리 불가 (HW 재전송)
  GET  /api/health         → 200 {"status":"ok"}

받은 충격은 data/hw_inbox/<impact_event_id>/ 에 manifest.csv + waveform.csv 로 저장한다 (임시 폴더에 쓰고 이름을 바꿔
실행기가 반쯤 쓴 파일을 읽지 않게). 판정·AI② 전송은 실행기(ai1_b2_live.py)가 그 폴더를 감시해 한다.
설정: .env.ai1 의 AI1_INGEST_TOKEN, AI1_INGEST_PORT(기본 8010). run_ai1.cmd 가 실행기와 함께 켠다.
"""
import io
import json
import os
import re
import shutil
import threading
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

import ai1_b2_messages  # noqa: F401  (.env.ai1 읽기)
from config import ROOT

INBOX = ROOT / "data" / "hw_inbox"
REQUIRED_META = ("impact_event_id", "impact_at", "bridge", "bridge_id", "damage_level", "pretest")
ISO_MS_Z = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
MAX_BYTES = 30 * 1024 * 1024


def parse_multipart(ctype, body):
    msg = BytesParser(policy=email_policy).parsebytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
    parts = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name:
            parts[name] = part.get_payload(decode=True) or b""
    return parts


def validate(meta, wave_bytes):
    """반환: (문제 목록, 파형 DataFrame)"""
    errs = [{"field": k, "msg": "필수"} for k in REQUIRED_META if str(meta.get(k, "")).strip() in ("", "None", "nan")]
    if meta.get("impact_at") and not ISO_MS_Z.match(str(meta["impact_at"])):
        errs.append({"field": "impact_at", "msg": "ISO 8601 UTC 밀리초 'YYYY-MM-DDTHH:MM:SS.sssZ'"})
    if str(meta.get("bridge", "")).upper() not in ("BOX", "TRUSS"):
        errs.append({"field": "bridge", "msg": "BOX 또는 TRUSS"})
    if str(meta.get("accel_unit", "g")).lower() not in ("g", "m/s2", "m/s^2"):
        errs.append({"field": "accel_unit", "msg": "g 또는 m/s2"})
    df = None
    try:
        df = pd.read_csv(io.BytesIO(wave_bytes))
        for c in ("relative_time_s", "S1_z"):
            if c not in df:
                errs.append({"field": "waveform", "msg": f"열 {c} 없음"})
        if "relative_time_s" in df and len(df) > 1:
            t = df["relative_time_s"]
            if t.min() > -0.1 or t.max() < 1.0:
                errs.append({"field": "waveform", "msg": f"relative_time_s 범위 {t.min():.3f}–{t.max():.3f} (−0.5 ~ +30초 필요)"})
        if len(df) < 100:
            errs.append({"field": "waveform", "msg": f"샘플 {len(df)}개 (너무 적음)"})
    except Exception as e:  # noqa: BLE001
        errs.append({"field": "waveform", "msg": f"CSV 읽기 실패: {type(e).__name__}"})
    return errs, df


def already_received(ev):
    if (INBOX / ev).exists():
        return True
    state = ROOT / "results" / "hw" / "b2_messages" / "processed.json"
    return state.exists() and ev in set(json.loads(state.read_text(encoding="utf-8")))


def save(meta, wave_bytes):
    ev = str(meta["impact_event_id"])
    tmp = INBOX / f".tmp_{ev}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    (tmp / "waveform.csv").write_bytes(wave_bytes)
    row = {**meta, "file": "waveform.csv"}
    pd.DataFrame([row]).to_csv(tmp / "manifest.csv", index=False, encoding="utf-8")
    tmp.rename(INBOX / ev)                                   # 한 번에 나타나게


class Handler(BaseHTTPRequestHandler):
    token = ""
    log = print

    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") == "/api/health":
            return self.reply(200, {"status": "ok"})
        if self.path.rstrip("/") == "/api/v1/live/status":
            if not self.token or self.headers.get("Authorization", "") != f"Bearer {self.token}":
                return self.reply(401, {"detail": "토큰 없음 또는 불일치"})
            import ai1_shock
            return self.reply(200, ai1_shock.status())
        self.reply(404, {"detail": "not found"})

    def do_POST(self):
        path = self.path.rstrip("/")
        if path not in ("/api/v1/b2/impacts", "/api/v1/live/summary"):
            return self.reply(404, {"detail": "not found"})
        if not self.token or self.headers.get("Authorization", "") != f"Bearer {self.token}":
            return self.reply(401, {"detail": "토큰 없음 또는 불일치"})
        if path == "/api/v1/live/summary":
            return self.live_summary()
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BYTES:
                return self.reply(422, {"detail": [{"field": "body", "msg": f"크기 {n} 바이트"}]})
            parts = parse_multipart(self.headers.get("Content-Type", ""), self.rfile.read(n))
            if "meta" not in parts or "waveform" not in parts:
                return self.reply(422, {"detail": [{"field": "multipart", "msg": "meta(JSON)와 waveform(CSV)이 필요"}]})
            meta = json.loads(parts["meta"].decode("utf-8"))
            errs, _ = validate(meta, parts["waveform"])
            if errs:
                Handler.log(f"[수신] 422 {meta.get('impact_event_id', '')} {errs}")
                return self.reply(422, {"detail": errs})
            ev = str(meta["impact_event_id"])
            if already_received(ev):
                Handler.log(f"[수신] 200 중복 {ev}")
                return self.reply(200, {"status": "duplicate", "impact_event_id": ev})
            save(meta, parts["waveform"])
            Handler.log(f"[수신] 201 {ev} impact_at={meta['impact_at']} {meta['bridge']}/{meta['bridge_id']}")
            return self.reply(201, {"status": "received", "impact_event_id": ev})
        except json.JSONDecodeError:
            return self.reply(422, {"detail": [{"field": "meta", "msg": "JSON 아님"}]})
        except Exception as e:  # noqa: BLE001
            Handler.log(f"[수신] 503 {type(e).__name__}: {e}")
            return self.reply(503, {"detail": "잠시 처리할 수 없음, 다시 보내 주세요"})

    def live_summary(self):
        """1초 요약값 (JSON 객체 또는 배열) → 충격 감지 (ai1_shock)"""
        import ai1_shock
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > 1024 * 1024:
                return self.reply(422, {"detail": [{"field": "body", "msg": f"크기 {n} 바이트"}]})
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            recs = body if isinstance(body, list) else [body]
            errs = [dict(e, index=i) for i, r in enumerate(recs) for e in ai1_shock.validate(r if isinstance(r, dict) else {})]
            if errs:
                Handler.log(f"[1초값] 422 {errs[:3]}")
                return self.reply(422, {"detail": errs})
            res = [ai1_shock.judge(r, Handler.log) for r in recs]
            return self.reply(201, {"status": "received", "count": len(res), "results": res})
        except json.JSONDecodeError:
            return self.reply(422, {"detail": [{"field": "body", "msg": "JSON 아님"}]})
        except Exception as e:  # noqa: BLE001
            Handler.log(f"[1초값] 503 {type(e).__name__}: {e}")
            return self.reply(503, {"detail": "잠시 처리할 수 없음, 다시 보내 주세요"})


def start(port=None, token=None, log=print):
    """백그라운드 스레드로 서버 시작. 반환: 서버 (shutdown() 으로 끔)"""
    Handler.token = token if token is not None else os.environ.get("AI1_INGEST_TOKEN", "")
    Handler.log = log
    port = int(port if port is not None else os.environ.get("AI1_INGEST_PORT", "8010"))
    INBOX.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _self_test():
    import tempfile
    import urllib.error
    import urllib.request
    import uuid
    global INBOX
    INBOX = Path(tempfile.mkdtemp()) / "hw_inbox"
    srv = start(port=0, token="test-ingest", log=lambda *a: None)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    ex = ROOT / "docs" / "hw_format_v2" / "example_S1"
    man = pd.read_csv(ex / "manifest.csv").iloc[0].to_dict()
    meta = {k: (None if pd.isna(v) else v) for k, v in man.items() if k != "file"}
    meta.update({"bridge": "TRUSS", "bridge_id": "BRIDGE_DEV"})
    wave = (ex / man["file"]).read_bytes()

    def post(meta_obj, token="test-ingest", wave_bytes=wave):
        b = uuid.uuid4().hex
        body = (f"--{b}\r\nContent-Disposition: form-data; name=\"meta\"\r\nContent-Type: application/json\r\n\r\n"
                + json.dumps(meta_obj) + f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"waveform\"; filename=\"w.csv\"\r\n"
                "Content-Type: text/csv\r\n\r\n").encode() + wave_bytes + f"\r\n--{b}--\r\n".encode()
        req = urllib.request.Request(base + "/api/v1/b2/impacts", data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={b}", "Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    r1 = post(meta)
    r2 = post(meta)
    r3 = post(meta, token="wrong")
    r4 = post({**meta, "impact_event_id": "x2", "impact_at": "2026-12-15 05:12:30"})
    r5 = post({**meta, "impact_event_id": "x3"}, wave_bytes=b"a,b\n1,2\n")
    with urllib.request.urlopen(base + "/api/health") as r:
        h = r.status
    srv.shutdown()
    print("201:", r1, "\n200:", r2, "\n401:", r3, "\n422(시각):", r4, "\n422(파형):", r5[0], r5[1]["detail"][:2], "\nhealth:", h)
    assert r1[0] == 201 and r2[0] == 200 and r3[0] == 401 and r4[0] == 422 and r5[0] == 422 and h == 200
    saved = INBOX / meta["impact_event_id"]
    assert (saved / "manifest.csv").exists() and (saved / "waveform.csv").exists()
    import ai1_b2_live as L
    msgs, ids = L.process_folder(saved, set())
    assert len(msgs) == 1 and msgs[0]["bridge"] == "TRUSS" and msgs[0]["bridge_id"] == "BRIDGE_DEV" and abs(msgs[0]["ind_f1_hz"] - 30) < 0.1
    print("저장 폴더 → 실행기 B2_RESULT:", msgs[0]["impact_event_id"], msgs[0]["impact_at"], round(msgs[0]["ind_f1_hz"], 2), msgs[0]["hold_code"])
    print("수신 서버 점검 통과")


if __name__ == "__main__":
    import sys
    if "--test" in sys.argv:
        _self_test()
