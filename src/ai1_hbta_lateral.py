"""
A3 HBTA 1차 횡 모드 고유진동수 감시 (docs/AI1_HBTA_LATERAL_SETUP.md) — 개발 시험

실행: python src/ai1_hbta_lateral.py         → results/public/hbta_lateral/{summary.csv, by_record.csv, setup.json}
      python src/ai1_hbta_lateral.py --test  → 합성 데이터 점검만
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import roc_auc_score

from ai1_hbta_freq import NFFT, NPS, START_S, name, peak_in
from config import ORIGINAL_DIR, ROOT

FS = 100
CONFIGS = ["P1_SM_Y", "P2_SM_Y"]
STATES = [f"DS{k}" for k in range(1, 9)]
REF_BAND, SEARCH_PCT, THRESHOLD_PCT = (2.5, 3.7), 8.0, 1.0
MIN_LEN_S, EDGE_PCT, MIN_PEAK_RATIO, MAX_NAN = 300.0, 0.5, 3.0, 0.01
SETS = {"S2": [("AG03", "y"), ("AG05", "y")],
        "SAG": [(f"AG{i:02d}", "y") for i in range(1, 19) if i != 9]}
OUT = ROOT / "results" / "public" / "hbta_lateral"


def spectrum(sigs):
    """채널 합 스펙트럼과 보류 정보 (길이, 결측)"""
    P, nan_frac, n = 0, 0.0, min(len(x) for x in sigs)
    for x in sigs:
        x = np.asarray(x, float)
        nan_frac = max(nan_frac, float(np.isnan(x).mean()))
        x = np.nan_to_num(x - np.nanmean(x))
        fr, p = signal.welch(signal.detrend(x), FS, nperseg=NPS, nfft=NFFT)
        P = P + p / p.max()
    return fr, P, n / FS, nan_frac


def measure(fr, P, lo, hi):
    f = peak_in(fr, P, lo, hi)
    m = (fr >= lo) & (fr <= hi)
    ratio = float(P[m].max() / np.median(P[m]))
    edge = min(f - lo, hi - f) / f * 100 < EDGE_PCT
    return f, ratio, edge


def evaluate(load):
    rows = []
    for sname, chans in SETS.items():
        for cfg in CONFIGS:
            fr, P, _, _ = spectrum(load(name(cfg, "UDS", "01"), chans))
            f_ref = peak_in(fr, P, *REF_BAND)
            lo, hi = f_ref * (1 - SEARCH_PCT / 100), f_ref * (1 + SEARCH_PCT / 100)
            for st, rep, rl in [("UDS", "01", "train"), ("UDS", "02", "test_normal")] + [(s, "01", "damage") for s in STATES]:
                fr, P, length_s, nan_frac = spectrum(load(name(cfg, st, rep), chans))
                f, ratio, edge = measure(fr, P, lo, hi)
                reasons = [r for r, bad in [(f"측정 길이 {length_s:.0f}초 < {MIN_LEN_S:.0f}초", length_s < MIN_LEN_S),
                                            ("봉우리가 탐색 대역 끝", edge),
                                            (f"봉우리 약함 ({ratio:.1f} < {MIN_PEAK_RATIO})", ratio < MIN_PEAK_RATIO),
                                            (f"채널 결측 {nan_frac:.1%}", nan_frac > MAX_NAN)] if bad]
                score = abs(f / f_ref - 1) * 100
                rows.append({"sensors": sname, "config": cfg, "state": st, "role": rl, "record": name(cfg, st, rep),
                             "f_ref": f_ref, "f": f, "d_pct": 100 * (f / f_ref - 1), "score_pct": score,
                             "peak_ratio": ratio, "length_s": length_s, "hold": bool(reasons),
                             "hold_reason": "; ".join(reasons), "anomaly": (score > THRESHOLD_PCT) and not reasons})
    R = pd.DataFrame(rows)
    summ = []
    for sname, g in R.groupby("sensors", sort=False):
        v = g[~g.hold]
        nor, dm = v[v.role == "test_normal"], v[v.role == "damage"]
        y = np.r_[np.zeros(len(nor)), np.ones(len(dm))]
        rate = lambda s: float(dm[dm.state.isin(s)].anomaly.mean()) if dm.state.isin(s).any() else np.nan
        summ.append({"sensors": sname, "threshold_pct": THRESHOLD_PCT, "n_hold": int(g.hold.sum()),
                     "n_test_normal": len(nor), "false_alarm": float(nor.anomaly.mean()) if len(nor) else np.nan,
                     "n_damage": len(dm), "detect_all": float(dm.anomaly.mean()),
                     "detect_DS1_4": rate(STATES[:4]), "detect_DS5_7": rate(STATES[4:7]), "detect_DS8": rate(["DS8"]),
                     "auc": roc_auc_score(y, np.r_[nor.score_pct, dm.score_pct]) if len(nor) and len(dm) else np.nan,
                     "max_normal_score": float(nor.score_pct.max()) if len(nor) else np.nan})
    return pd.DataFrame(summ), R


def synthetic_loader():
    """횡 모드 3.1Hz + 7.2Hz. UDS_02 +0.2%, DS5–7 −4.5%, DS1–4·DS8 변화 없음. DS8 P2는 길이 200초 (보류 확인용)"""
    rng = np.random.default_rng(13)

    def load(rec, chans):
        st = rec.split("_")[2]
        n = int((200 if (st == "DS8" and "_P2_" in rec) else 600) * FS)
        s = 0.955 if st in ("DS5", "DS6", "DS7") else (1.002 if rec.endswith("02") else 1.0)
        out = []
        for _ in chans:
            x = 0.05 * rng.normal(size=n)
            for j, f0 in enumerate((3.1, 7.2)):
                b, a = signal.iirpeak(f0 * (s if j == 0 else 1.0), 40, fs=FS)
                x += (1.0 - 0.4 * j) * signal.lfilter(b, a, rng.normal(size=n))
            out.append(x)
        return out
    return load


if __name__ == "__main__":
    if "--test" in sys.argv:
        s, r = evaluate(synthetic_loader())
        print(s.round(3).to_string())
        print(r[r.hold][["sensors", "record", "hold_reason"]].to_string())
        assert (s.false_alarm == 0).all() and (s.detect_DS5_7 == 1).all() and (s.detect_DS1_4 == 0).all()
        assert set(r[r.hold].state) == {"DS8"}, "보류 규칙 점검 실패"
        print("합성 데이터 점검 통과")
        sys.exit()
    if (OUT / "summary.csv").exists():
        raise SystemExit("결과가 이미 있음: 설정을 바꿔 다시 돌리지 않는다")
    import h5py
    with h5py.File(ORIGINAL_DIR / "hbta" / "data_100Hz.h5", "r") as f:
        s0 = int(START_S * FS)
        s, r = evaluate(lambda rec, chans: [f[rec]["acceleration"][c][a][s0:] for c, a in chans])
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    r.to_csv(OUT / "by_record.csv", index=False, encoding="utf-8-sig")
    (OUT / "setup.json").write_text(json.dumps({
        "configs": CONFIGS, "ref_band_hz": REF_BAND, "search_pct": SEARCH_PCT, "threshold_pct": THRESHOLD_PCT,
        "hold": {"min_len_s": MIN_LEN_S, "edge_pct": EDGE_PCT, "min_peak_ratio": MIN_PEAK_RATIO, "max_nan": MAX_NAN},
        "sets": {k: [f"{c}_{a}" for c, a in v] for k, v in SETS.items()}, "start_s": START_S, "nperseg": NPS, "nfft": NFFT,
        "note": "개발 시험 (A2 결과를 본 뒤 정함)"}, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(s.round(3).to_string())
    print(r[r.sensors == "S2"][["config", "state", "role", "f", "d_pct", "score_pct", "peak_ratio", "hold", "anomaly"]].round(3).to_string())
