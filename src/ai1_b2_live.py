"""
AI① 실시간 실행기 (B2 HW 연동, #27 AI② 공지 7556465513 "오늘 실측 연동")

켜 두면:
  1) 10초마다 교량별 AI1_STATUS 를 AI② 로 보낸다
  2) 감시 폴더에 HW 충격 파일(manifest.csv + 파형 CSV, 형식 v2)이 들어오면 충격마다 바로 분석해 B2_RESULT 를 보낸다

정상 기준(B2 설정 고정 + 정상 기준 2일)이 아직 없으므로, 지금은 모든 충격을 **판정 보류**로 보낸다
(hold_code INSUFFICIENT_DAYS, score_ratio null, ai1_state BASELINE_COLLECTING). 이때도 f1·자유 진동 길이는 계산해
ind_* 로 함께 보낸다 (연동 확인, 사전 계측 확인용). 포화·결측·재타격도 hold_code 에 더한다.

가장 간단한 실행: 프로젝트 폴더에서  .\run_ai1.cmd   (설정은 .env.ai1: AI2_B2_URL, AI2_B2_TOKEN, AI1_BRIDGES)

실행 (PowerShell, 프로젝트 폴더):
  $env:AI2_B2_URL = "<AI② 수신 주소>"; $env:AI2_B2_TOKEN = "<토큰>"
  .\\IOTISO\\Scripts\\python.exe src\\ai1_b2_live.py --watch data\\hw_inbox --bridge BOX:BRIDGE_DEV
    --bridge 는 여러 번 가능 (BOX:<bridge_id> TRUSS:<bridge_id>). --once 면 폴더를 한 번만 처리하고 끝
    --resend 면 이미 보낸 충격도 다시 보낸다 (중복 확인 테스트용, 같은 impact_event_id)
  주소가 비어 있으면 보내지 않고 results/hw/b2_messages/outbox.jsonl 에 쌓는다
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal

import ai1_console as C
import ai1_hw_b2 as B2
from ai1_b2_messages import URL, ai1_status, b2_result, deliver
from config import ROOT

STATE = ROOT / "results" / "hw" / "b2_messages" / "processed.json"
STATUS_EVERY_S, SCAN_EVERY_S = 10, 2
F1_GUESS_HZ = 20.0                      # 기준 미확정일 때 자유 진동 시작 위치 계산용 (2주기 = 0.1초)
F1_SEARCH_HZ = (3.0, 0.45)              # 기준 미확정일 때 f1 탐색: 3Hz ~ 0.45 × 샘플링


def analyze_unfixed(rec, j, seg_info):
    """기준이 없을 때: 가장 큰 봉우리를 f1 후보로, 자유 진동 유효 길이, 포화·결측 확인"""
    p, s0, s1, retap = seg_info
    x, fs = rec["x"], rec["fs"]
    seg = x[s0:s1]
    codes, reasons = ["INSUFFICIENT_DAYS"], ["정상 기준 미확정 (사전 계측·기준 수집 중)"]
    f1 = ratio = decay = np.nan
    if len(seg) > int(fs):
        nps = min(len(seg), int(2 ** np.ceil(np.log2(2 * fs))))
        f, P = signal.welch(signal.detrend(np.nan_to_num(seg), axis=0), fs, nperseg=nps, nfft=nps * 8, axis=0)
        lo, hi = F1_SEARCH_HZ[0], F1_SEARCH_HZ[1] * fs
        f1, ratio, _ = B2.peak_in(f, P.sum(1), lo, hi)
        pre = x[max(0, p - int(0.5 * fs)): max(1, p - int(0.15 * fs)), 0]     # 충격 시작(봉우리 0.1초 앞까지)이 섞이지 않게
        noise = np.nanstd(pre) if len(pre) > 10 else np.nanstd(seg[:, 0]) * 0.01
        env = np.abs(signal.hilbert(signal.detrend(np.nan_to_num(seg[:, 0]))))
        above = np.flatnonzero(signal.medfilt(env, 2 * int(0.02 * fs) + 1) > 3 * noise)
        decay = above[-1] / fs if len(above) else 0.0
    if retap:
        codes.append("RETAP"); reasons.append("자유 진동 구간 안에 다음 충격")
    if np.isnan(seg).mean() > B2.CFG["hold_max_nan"]:
        codes.append("MISSING"); reasons.append("결측")
    rng_g = rec.get("accel_range_g")
    if rng_g not in (None, "") and not (isinstance(rng_g, float) and np.isnan(rng_g)):
        if np.nanmax(np.abs(x[p:s1])) >= 0.98 * float(rng_g) * 9.80665:
            codes.append("SATURATION"); reasons.append("센서 포화")
    return {"f1": f1, "ratio1": ratio, "decay_s": decay, "hold_code": ";".join(codes), "hold_reason": "; ".join(reasons)}


def process_folder(folder, done, resend=False):
    """폴더 하나의 충격을 분석해 B2_RESULT 목록으로"""
    recs = B2.load_folder(folder)
    msgs, ids = [], []
    for rec in recs:
        ev0 = str(rec.get("impact_event_id", ""))
        for j, seg_info in enumerate(B2.segments(rec, F1_GUESS_HZ)):
            ev = ev0 if j == 0 else f"{ev0}-{j}"
            if not ev0 or (ev in done and not resend):
                continue
            a = analyze_unfixed(rec, j, seg_info)
            row = {"dataset": "hw_" + str(rec["bridge"]).lower(), "impact_event_id": ev, "impact_at": rec["impact_at"],
                   "bridge_id": rec.get("bridge_id", ""), "ai1_model": "B2_HW_FREEDECAY_FREQ",
                   "ai1_model_version": "pretest" if int(rec.get("pretest", 0) or 0) else B2.CFG["version"],
                   "ai1_baseline_id": "", "anomaly_score": np.nan, "ai1_threshold": np.nan, "score_ratio": np.nan,
                   "ai1_anomaly": None, "hold": "True", "hold_code": a["hold_code"], "hold_reason": a["hold_reason"],
                   "ind_f1_hz": a["f1"], "ind_f2_hz": np.nan, "ind_d_f1_pct": np.nan, "ind_d_f2_pct": np.nan,
                   "ind_decay_s": a["decay_s"], "ind_peak_ratio1": a["ratio1"],
                   "ai1_validation": "사전 계측" if int(rec.get("pretest", 0) or 0) else "HW 판정"}
            msgs.append(b2_result(row))
            ids.append(ev)
    return msgs, ids


def main(argv):
    import threading

    import ai1_shock

    watch = Path(argv[argv.index("--watch") + 1]) if "--watch" in argv else ROOT / "data" / "hw_inbox"
    bridges = {}
    for i, a in enumerate(argv):
        if a == "--bridge":
            b, _, bid = argv[i + 1].partition(":")
            bridges[b.upper()] = bid
    if not bridges:                                      # 없으면 .env.ai1 의 AI1_BRIDGES (예: TRUSS:BRIDGE_DEV)
        for item in os.environ.get("AI1_BRIDGES", "").split(","):
            if item.strip():
                b, _, bid = item.strip().partition(":")
                bridges[b.upper()] = bid
    if not bridges:
        raise SystemExit("--bridge TRUSS:<bridge_id> 를 주거나 .env.ai1 에 AI1_BRIDGES 를 적어 주세요")
    once, resend = "--once" in argv, "--resend" in argv
    watch.mkdir(parents=True, exist_ok=True)
    done = set(json.loads(STATE.read_text(encoding="utf-8"))) if STATE.exists() else set()
    last = {b: {} for b in bridges}
    C.say(f"AI① 실행기 시작 | 교량 {bridges} | 전송 {'→ ' + URL if URL else '주소 없음 → outbox 파일'}")
    C.say(f"충격 결과 AI② 전송 {'켜짐' if os.environ.get('AI1_SHOCK_SEND') == '1' else '꺼짐 (.env.ai1 AI1_SHOCK_SEND=1 이면 켜짐)'} | 끄기 Ctrl+C")
    srv, tunnel = start_ingest(once, watch)
    stop_shock_sender = threading.Event()
    if srv:
        threading.Thread(
            target=ai1_shock.run_sender,
            args=(stop_shock_sender, C.say),
            daemon=True,
        ).start()
        threading.Thread(target=C.run, args=(stop_shock_sender, list(bridges.values())), daemon=True).start()
    next_status = 0.0
    try:
        _loop(watch, bridges, done, last, once, resend, next_status)
    except KeyboardInterrupt:
        C.say("실행기 종료")
    finally:
        stop_shock_sender.set()
        if srv:
            srv.shutdown()
            ai1_shock.flush(C.say, now=float("inf"))          # 진행 중이던 충격도 기록 (다음에 켤 때 전송)
        if tunnel:
            tunnel.terminate()


def start_ingest(once, watch):
    """.env.ai1 에 AI1_INGEST_TOKEN 이 있으면 HW 수신 서버를 켜고, AI1_NGROK_DOMAIN 이 있으면 ngrok 외부 주소도 연다"""
    if once or not os.environ.get("AI1_INGEST_TOKEN"):
        return None, None
    import shutil
    import subprocess

    import ai1_ingest
    port = int(os.environ.get("AI1_INGEST_PORT", "8010"))
    ai1_ingest.INBOX = Path(watch)                         # 받은 충격을 실행기 감시 폴더에 저장
    srv = ai1_ingest.start(port=port, log=C.say)
    C.say(f"HW 수신 서버 켜짐 | http://<이 PC>:{port}/api/v1/b2/impacts")
    domain = os.environ.get("AI1_NGROK_DOMAIN", "").strip()
    tunnel = None
    if domain:
        exe = os.environ.get("AI1_NGROK_EXE", "").strip() or shutil.which("ngrok")     # PATH 에 없으면 .env.ai1 의 AI1_NGROK_EXE
        if not exe:
            C.say("ngrok 을 찾을 수 없음: 설치 후 다시 실행 (수신 서버는 이 PC 안에서만 열림)")
        else:
            tunnel = subprocess.Popen([exe, "http", f"--url={domain}", str(port), "--log=stdout", "--log-level=warn"],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            C.say(f"ngrok 외부 주소 | https://{domain}")
    return srv, tunnel


def _loop(watch, bridges, done, last, once, resend, next_status):
    while True:
        for man in sorted(watch.rglob("manifest.csv")):
            if any(part.startswith(".tmp_") for part in man.parts):     # 수신 서버가 쓰는 중인 폴더
                continue
            try:
                msgs, ids = process_folder(man.parent, done, resend)
            except SystemExit as e:
                C.say(f"{man.parent.name}: 읽기 실패 - {e}")
                continue
            if not msgs:
                continue
            r = deliver(msgs)
            for m in msgs:
                last.setdefault(m["bridge"], {}).update({"impact_event_id": m["impact_event_id"], "impact_at": m["impact_at"],
                                                        "bridge_id": m["bridge_id"]})
                verdict = f"판정 보류 ({m['hold_code']})" if m["hold"] else ("이상" if m["ai1_anomaly"] else "정상")
                C.info["b2"] += 1
                C.say(f"[B2] {verdict} | {m['bridge']} 충격 {m['impact_at']} | f1 {m['ind_f1_hz'] and round(m['ind_f1_hz'], 2)}Hz "
                      f"자유 진동 {m['ind_decay_s'] and round(m['ind_decay_s'], 1)}초 | {m['impact_event_id']}")
            C.say(f"[B2] AI② 전송 {'실패' if r['failed'] else '완료' if r['sent'] else '대기 (주소 없음)'} {r}")
            if r["failed"] == 0:
                done.update(ids)
                STATE.parent.mkdir(parents=True, exist_ok=True)
                STATE.write_text(json.dumps(sorted(done)), encoding="utf-8")
        resend = False                                   # --resend 는 처음 한 번만
        if time.time() >= next_status:
            for b, bid in bridges.items():
                st = ai1_status(b, "BASELINE_COLLECTING", B2.CFG["version"], last=last.get(b), bridge_id=bid)
                r = deliver([st])
                if URL:
                    C.ai2_result(r["failed"] == 0)
            next_status = time.time() + STATUS_EVERY_S
        import ai1_shock
        ai1_shock.flush(C.say)     # 끝난 충격 이벤트 기록
        if once:
            break
        time.sleep(SCAN_EVERY_S)


if __name__ == "__main__":
    if "--test" in sys.argv:
        import shutil
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        shutil.copytree(ROOT / "docs" / "hw_format_v2" / "example_S1", tmp / "inbox" / "ex1")
        msgs, ids = process_folder(tmp / "inbox" / "ex1", set())
        for m in msgs:
            print(json.dumps(m, ensure_ascii=False))
        assert len(msgs) == 2 and all(m["hold"] and m["hold_code"] == "INSUFFICIENT_DAYS" and m["score_ratio"] is None for m in msgs)
        assert all(abs(m["ind_f1_hz"] - 30.0) < 0.1 and m["ind_decay_s"] > 20 for m in msgs), "f1·자유 진동"
        assert msgs[0]["impact_at"] == "2026-12-15T05:12:30.123Z" and msgs[0]["bridge_id"] == "BRIDGE_DEV"
        assert process_folder(tmp / "inbox" / "ex1", set(ids))[0] == [], "이미 보낸 충격은 다시 보내지 않음"
        print("실행기 점검 통과")
        sys.exit()
    main(sys.argv)
