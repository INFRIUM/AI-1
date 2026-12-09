"""
B2 HW 적용: 충격 후 자유 진동 고유진동수 감시 (docs/AI1_HW_B2_SETUP.md)

HW 축소 교량(BOX·TRUSS 600mm, S1 = 150mm L/4, S2 = 300mm L/2, T1 온도)의 충격 시험 데이터로
B2 이상탐지를 하고 AI② 공통 형식으로 낸다. 방법은 공개 데이터 B2와 같고, 분석 구간·대역·기준·임계값만
HW 사전 정상 충격 데이터로 다시 정한다 (적용 방식 ② 기준 보정).

실행:
  python src/ai1_hw_b2.py --test                 → 합성 데이터 점검만
  python src/ai1_hw_b2.py --demo                 → 합성 시연 결과를 results/hw/b2_demo/ 에 저장 (검증 아님)
  python src/ai1_hw_b2.py --pretest <폴더>        → 사전 정상 충격 데이터 분석, 설정값 제안 (판정 안 함)
  python src/ai1_hw_b2.py --run <폴더>            → 본 측정 1회 판정 → results/hw/b2/ (설정 고정 뒤에만)

입력 폴더: manifest.csv + 측정 파일(CSV). manifest 열:
  file, bridge(BOX/TRUSS), date(YYYY-MM-DD), damage_level(정상 0, 클수록 큰 손상), reassembled(0/1),
  temperature_c, impact_times_s(선택, ';'로 구분, 파일 시작 기준 초), pretest(0/1)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from config import ROOT

# ============================================================ 설정 (사전 데이터를 받은 뒤 채우고 고정)
CFG = {
    "fixed": False,                 # 사전 데이터로 값을 채운 뒤 True 로 바꿔 커밋 → 그 뒤에만 --run 가능
    "version": "1.0",
    # 파일 형식 (HW 데이터 형식에 맞춤)
    "time_col": "t_s",              # 시간 열 (초). 없으면 fs 로 만든다
    "time_unit_s": 1.0,             # 시간 열 단위 → 초 (µs 면 1e-6)
    "axis": "z",                    # 수직축 (설치 방향 확인 후)
    "cols": {"S1": "S1_{a}", "S2": "S2_{a}"},
    "fs_hz": None,                  # 실제 샘플링 주파수 (None 이면 시간 열에서 계산)
    # 고유진동수 (교량별, 사전 데이터에서)
    "f1_hz": {"BOX": None, "TRUSS": None},
    "f2_ratio": {"BOX": None, "TRUSS": None},     # f2/f1. None 이면 f2 를 쓰지 않는다
    "f1_band": (0.8, 1.2),          # × f1 (B2 공개 데이터와 같음)
    "f2_band_pct": 15.0,            # f2 탐색: f2_ratio × f1 의 ±15%
    # 충격·자유 진동
    "impact_k": 8.0,                # 충격 감지: |가속도 합| 이 (충격 전 잡음 MAD × k) 초과
    "impact_gap_s": 2.0,            # 충격 사이 최소 간격
    "impact_rise": 3.0,             # 충격 봉우리 > 바로 앞 0.5초 최대 × 3 (울림 봉우리 제외)
    "decay_start_cycles": 2.0,      # 충격 봉우리 뒤 f1 몇 주기 후부터 (직접 충격 응답 제외)
    "decay_max_s": 30.0,            # 자유 진동 최대 길이
    "nperseg_cycles": 20.0,         # Welch 한 조각 = f1 몇 주기 (2의 거듭제곱으로 올림)
    "nfft_factor": 8,
    # 기준·임계값
    "baseline_days": 2,             # 교량별 정상 날짜 처음 2일 = 기준
    "threshold_min_pct": 1.0,       # 임계값 T = max(1%, 기준 2일 사이 차이 × 2)
    "threshold_day_factor": 2.0,
    # 판정 보류 규칙 (실행 전 고정)
    "hold_min_cycles": 30.0,        # 자유 진동 길이 < f1 30주기
    "hold_edge_pct": 0.5,           # 봉우리가 탐색 대역 끝 0.5% 이내
    "hold_min_peak_ratio": 3.0,     # 대역 최대 ÷ 중앙값 < 3
    "hold_max_nan": 0.01,           # 결측 > 1%
    "hold_saturation_ms2": None,    # 센서 포화 값 (m/s²). 설정 범위 확인 후
    "hold_retap": True,             # 자유 진동 구간 안에 다음 충격이 있으면 보류
}
SENSORS = ("S1", "S2")
HOLD_CODES = {  # hold_code → 뜻 (플랫폼 표시용 고정 목록, #27)
    "SHORT_DECAY": "자유 진동이 f1 30주기보다 짧음",
    "RETAP": "자유 진동 구간 안에 다음 충격",
    "BAND_EDGE": "봉우리가 탐색 대역 끝",
    "WEAK_PEAK": "봉우리 약함 (대역 최대 ÷ 중앙값 < 3)",
    "MISSING": "구간 결측 1% 초과",
    "SATURATION": "센서 포화",
    "INSUFFICIENT_DAYS": "정상 날짜 3일 미만 (기준 2일 + 시험 1일)",
}
OUT = ROOT / "results" / "hw" / "b2"


# ============================================================ 읽기
def load_folder(folder):
    folder = Path(folder)
    man = pd.read_csv(folder / "manifest.csv")
    need = {"file", "bridge", "date", "damage_level"}
    miss = need - set(man.columns)
    if miss:
        raise SystemExit(f"manifest.csv 열 없음: {sorted(miss)}")
    for c, v in (("reassembled", 0), ("temperature_c", np.nan), ("impact_times_s", ""), ("pretest", 0),
                 ("accel_unit", "m/s2"), ("fs_hz", np.nan)):
        if c not in man:
            man[c] = v
    recs = []
    for _, m in man.iterrows():
        d = pd.read_csv(folder / m.file)
        x = np.stack([d[CFG["cols"][s].format(a=CFG["axis"])].to_numpy(float) for s in SENSORS], axis=1)
        unit = str(m.accel_unit).strip().lower()
        if unit == "g":
            x = x * 9.80665                                  # g → m/s² (포화 기준 hold_saturation_ms2 와 단위를 맞춤)
        elif unit not in ("m/s2", "m/s^2", "nan"):
            raise SystemExit(f"{m.file}: accel_unit '{m.accel_unit}' (m/s2 또는 g)")
        fs_man = float(m.fs_hz) if pd.notna(m.fs_hz) else None
        if CFG["time_col"] in d:
            t = d[CFG["time_col"]].to_numpy(float) * CFG["time_unit_s"]
            fs = CFG["fs_hz"] or 1 / np.median(np.diff(t))     # 실제 샘플링은 시간 열에서 (manifest fs_hz 는 설정값, 보고만)
        else:
            fs = CFG["fs_hz"] or fs_man
            if fs is None:
                raise SystemExit(f"{m.file}: 시간 열도 fs_hz 도 없음")
        imp = [float(v) for v in str(m.impact_times_s).split(";") if v.strip() not in ("", "nan")]
        recs.append({**m.to_dict(), "x": x, "fs": float(fs), "impacts_given": imp})
    return recs


# ============================================================ 충격·자유 진동
def detect_impacts(x, fs):
    """|S1|+|S2| 가 잡음 문턱을 처음 넘는 시점(시작)마다, 그 뒤 0.1초 최대가 시작 전 0.5초 최대의 impact_rise 배를 넘으면 충격.
    반환: 충격 봉우리 위치 (울림 봉우리·같은 충격의 뒤 봉우리 제외)"""
    s = np.abs(signal.detrend(np.nan_to_num(x), axis=0)).sum(1)
    base = s[: max(int(0.5 * fs), 10)]
    noise = np.median(np.abs(base - np.median(base))) * 1.4826 + 1e-12
    above = s > np.median(base) + CFG["impact_k"] * noise
    starts = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    keep, last = [], -10 ** 9
    for i in starts:
        if i - last < CFG["impact_gap_s"] * fs:
            continue
        win = s[i: i + int(0.1 * fs)]
        pre = s[max(0, i - int(0.5 * fs)): i]
        if len(pre) == 0 or win.max() > CFG["impact_rise"] * pre.max():
            keep.append(i + int(np.argmax(win)))
            last = i
    return np.array(keep, int)


def segments(rec, f1):
    """충격마다 자유 진동 구간 (시작, 끝, 다음 충격이 구간 안에 있는지)"""
    x, fs = rec["x"], rec["fs"]
    pk = (np.round(np.array(rec["impacts_given"]) * fs).astype(int) if rec["impacts_given"]
          else detect_impacts(x, fs))
    out = []
    for i, p in enumerate(pk):
        s0 = p + int(round(CFG["decay_start_cycles"] / f1 * fs))
        s1 = min(len(x), s0 + int(CFG["decay_max_s"] * fs))
        nxt = pk[i + 1] if i + 1 < len(pk) else len(x)
        retap = nxt < s1
        out.append((int(p), s0, min(s1, int(nxt)), retap))
    return out


def peak_in(f, p, lo, hi):
    m = (f >= lo) & (f <= hi)
    fm, pm = f[m], p[m]
    i = int(np.argmax(pm))
    fp = fm[i]
    if 0 < i < len(fm) - 1:
        a, b, c = np.log(pm[i - 1:i + 2] + 1e-30)
        fp = fm[i] + 0.5 * (a - c) / (a - 2 * b + c) * (fm[1] - fm[0])
    return float(fp), float(pm.max() / (np.median(pm) + 1e-30)), min(fp - lo, hi - fp) / fp * 100 < CFG["hold_edge_pct"]


def features(seg, fs, f1_ref, f2_ratio):
    nps = int(2 ** np.ceil(np.log2(CFG["nperseg_cycles"] / f1_ref * fs)))
    nps = min(nps, len(seg))
    f, P = signal.welch(signal.detrend(np.nan_to_num(seg), axis=0), fs, nperseg=nps,
                        nfft=nps * CFG["nfft_factor"], axis=0)
    lo, hi = CFG["f1_band"][0] * f1_ref, CFG["f1_band"][1] * f1_ref
    f1, r1, e1 = peak_in(f, P.sum(1), lo, hi)
    out = {"f1": f1, "ratio1": r1, "edge1": e1, "f2": np.nan, "ratio2": np.nan, "edge2": False}
    if f2_ratio:
        c, w = f2_ratio * f1_ref, CFG["f2_band_pct"] / 100
        out["f2"], out["ratio2"], out["edge2"] = peak_in(f, P[:, 0], c * (1 - w), c * (1 + w))   # f2 는 S1 (L/2 는 2차 마디)
    return out


def impacts_table(recs):
    rows = []
    for k, rec in enumerate(recs):
        f1_ref, f2r = CFG["f1_hz"][rec["bridge"]], CFG["f2_ratio"][rec["bridge"]]
        for j, (p, s0, s1, retap) in enumerate(segments(rec, f1_ref)):
            seg = rec["x"][s0:s1]
            length_s = len(seg) / rec["fs"]
            ft = features(seg, rec["fs"], f1_ref, f2r) if len(seg) > 16 else {"f1": np.nan, "ratio1": 0, "edge1": True,
                                                                               "f2": np.nan, "ratio2": np.nan, "edge2": False}
            reasons, codes = [], []
            if length_s * f1_ref < CFG["hold_min_cycles"]:
                reasons.append(f"자유 진동 {length_s:.2f}초 < f1 {CFG['hold_min_cycles']:.0f}주기")
                codes.append("SHORT_DECAY")
            if CFG["hold_retap"] and retap:
                reasons.append("자유 진동 구간 안에 다음 충격")
                codes.append("RETAP")
            if ft["edge1"] or ft["edge2"]:
                reasons.append("봉우리가 탐색 대역 끝")
                codes.append("BAND_EDGE")
            if ft["ratio1"] < CFG["hold_min_peak_ratio"] or (f2r and ft["ratio2"] < CFG["hold_min_peak_ratio"]):
                reasons.append("봉우리 약함")
                codes.append("WEAK_PEAK")
            if np.isnan(rec["x"][s0:s1]).mean() > CFG["hold_max_nan"]:
                reasons.append("결측")
                codes.append("MISSING")
            if CFG["hold_saturation_ms2"] and np.nanmax(np.abs(rec["x"][p:s1])) >= CFG["hold_saturation_ms2"]:
                reasons.append("센서 포화")
                codes.append("SATURATION")
            rows.append({"rec": k, "file": rec["file"], "bridge": rec["bridge"], "date": str(rec["date"]),
                         "damage_level": int(rec["damage_level"]), "reassembled": int(rec["reassembled"]),
                         "temperature_c": rec["temperature_c"], "pretest": int(rec["pretest"]), "impact": j,
                         "impact_s": p / rec["fs"], "decay_s": length_s, **ft,
                         "hold": bool(reasons), "hold_reason": "; ".join(reasons), "hold_code": ";".join(codes)})
    return pd.DataFrame(rows)


# ============================================================ 기준·판정
def judge(T):
    T = T[T.pretest == 0].copy()
    T["role"], T["score_pct"], T["threshold_pct"] = "", np.nan, np.nan
    bases = []
    for b, g in T.groupby("bridge"):
        days = sorted(g[g.damage_level == 0].date.unique())
        if len(days) < CFG["baseline_days"] + 1:
            T.loc[g.index, "hold"] = True
            T.loc[g.index, "hold_reason"] = f"정상 날짜 {len(days)}일 < {CFG['baseline_days'] + 1}일 (기준 + 시험)"
            T.loc[g.index, "hold_code"] = "INSUFFICIENT_DAYS"
            continue
        bdays = days[:CFG["baseline_days"]]
        base = g[g.date.isin(bdays) & (g.damage_level == 0) & ~g.hold]
        mu1, mu2 = base.f1.mean(), base.f2.mean()
        day_mean = base.groupby("date")[["f1", "f2"]].mean()
        spread = np.nanmax([(day_mean.f1.max() - day_mean.f1.min()) / mu1 * 100,
                            (day_mean.f2.max() - day_mean.f2.min()) / mu2 * 100 if not np.isnan(mu2) else np.nan])
        thr = max(CFG["threshold_min_pct"], CFG["threshold_day_factor"] * spread)
        role = np.where(g.date.isin(bdays) & (g.damage_level == 0), "train",
                        np.where(g.damage_level == 0, "test_normal", "damage"))
        T.loc[g.index, "role"] = role
        d1 = (g.f1 / mu1 - 1) * 100
        d2 = (g.f2 / mu2 - 1) * 100 if not np.isnan(mu2) else d1 * 0
        T.loc[g.index, "d_f1_pct"], T.loc[g.index, "d_f2_pct"] = d1, d2
        T.loc[g.index, "score_pct"] = np.maximum(d1.abs(), d2.abs())
        T.loc[g.index, "threshold_pct"] = thr
        bases.append({"ai1_baseline_id": f"B2HW_{b}_{bdays[0]}_{bdays[-1]}", "ai1_model": "B2_HW_FREEDECAY_FREQ",
                      "dataset": f"hw_{b.lower()}", "records": f"정상 충격 {len(base)}회", "period": f"{bdays[0]} – {bdays[-1]}",
                      "values": f"f1 = {mu1:.3f}Hz, f2 = {mu2:.3f}Hz, 날짜 간 차이 {spread:.3f}%, 임계값 {thr:.3f}%",
                      "bridge": b})
    return T, bases


def to_common(T, bases):
    bid = {b["bridge"]: b["ai1_baseline_id"] for b in bases}
    out = pd.DataFrame({
        "dataset": "hw_" + T.bridge.str.lower(), "experiment_id": T.file.str.replace(r"\.csv$", "", regex=True),
        "window_start_us": (T.impact_s * 1e6).round().astype("int64"), "ai1_model": "B2_HW_FREEDECAY_FREQ",
        "ai1_model_version": CFG["version"], "ai1_apply_mode": "②기준보정", "ai1_baseline_id": T.bridge.map(bid).fillna(""),
        "anomaly_score": T.score_pct, "ai1_threshold": T.threshold_pct, "hold": T.hold, "hold_reason": T.hold_reason, "hold_code": T.hold_code,
        "top_sensor": np.where(T.d_f1_pct.abs() >= T.d_f2_pct.abs(), "f1 (S1+S2)", "f2 (S1)"), "ai1_role": T.role,
        "ai1_validation": "HW 판정", "ind_f1_hz": T.f1, "ind_f2_hz": T.f2, "ind_d_f1_pct": T.d_f1_pct,
        "ind_d_f2_pct": T.d_f2_pct, "ind_decay_s": T.decay_s, "ind_peak_ratio1": T.ratio1})
    out["score_ratio"] = out.anomaly_score / out.ai1_threshold
    out["ai1_status"] = np.where(out.hold, "판정 보류", "판정 유효")
    out["ai1_anomaly"] = np.where(out.hold, None, out.score_ratio > 1)
    labels = T[["bridge", "date", "damage_level", "reassembled", "temperature_c"]].assign(
        dataset="hw_" + T.bridge.str.lower(), experiment_id=out.experiment_id,
        window_start_us=out.window_start_us, source_record=T.file,
        damage_state=np.where(T.damage_level == 0, "normal", "damage")).drop_duplicates()
    return out, labels


# ============================================================ 사전 데이터 분석 (설정값 제안, 판정 안 함)
def pretest_report(recs):
    rows = []
    for rec in recs:
        x, fs = rec["x"], rec["fs"]
        pk = detect_impacts(x, fs)
        for j, p in enumerate(pk):
            seg = x[p + int(0.02 * fs): p + int(min(CFG["decay_max_s"], (pk[j + 1] - p) / fs if j + 1 < len(pk) else 1e9) * fs)]
            env = np.abs(signal.hilbert(signal.detrend(np.nan_to_num(seg[:, 1]))))
            noise = np.median(np.abs(x[: max(int(0.5 * fs), 10), 1] - np.median(x[: max(int(0.5 * fs), 10), 1]))) * 1.4826
            above = np.flatnonzero(signal.medfilt(env, 2 * int(0.05 * fs) + 1) > 3 * noise)
            eff = (above[-1] / fs) if len(above) else 0.0
            f, P = signal.welch(signal.detrend(np.nan_to_num(seg), axis=0), fs, nperseg=min(len(seg), int(2 ** np.floor(np.log2(len(seg))))), axis=0)
            Ps = P.sum(1)
            m = f > 1.0
            cand, _ = signal.find_peaks(np.log10(Ps[m] / Ps[m].max() + 1e-12), prominence=1.0)   # 10배 이상 솟은 봉우리
            top = sorted(cand, key=lambda i: -Ps[m][i])[:6]
            rows.append({"file": rec["file"], "bridge": rec["bridge"], "fs": fs, "impact_s": p / fs,
                         "effective_decay_s": eff, "peaks_hz": ";".join(f"{f[m][i]:.2f}" for i in sorted(top))})
    R = pd.DataFrame(rows)
    return R


# ============================================================ 합성 점검
def synthetic(folder, rng):
    """BOX f1 35Hz·f2 140Hz, TRUSS f1 48Hz·f2 120Hz, fs 400Hz. 날짜별 ±0.2%, 손상 1단계 −1.5%, 2단계 −4%"""
    folder.mkdir(parents=True, exist_ok=True)
    fs, rows = 400.0, []
    spec = {"BOX": (35.0, 4.0), "TRUSS": (48.0, 2.5)}
    plan = [("2026-12-04", 0, 10), ("2026-12-05", 0, 10), ("2026-12-06", 0, 20), ("2026-12-07", 1, 10), ("2026-12-07", 2, 10)]
    for b, (f1, ratio) in spec.items():
        for di, (day, lvl, n) in enumerate(plan):
            shift = {0: 1 + 0.002 * (di - 1), 1: 0.985, 2: 0.96}[lvl]
            t = np.arange(int((n * 8 + 2) * fs)) / fs
            x = 0.002 * rng.normal(size=(len(t), 2))
            imp = []
            for k in range(n):
                t0 = 1.0 + 8.0 * k
                imp.append(t0)
                tt = np.clip(t - t0, 0, None) * (t >= t0)
                for fm, amp, shape in ((f1 * shift, 1.0, (0.7, 1.0)), (f1 * ratio * shift, 0.5, (1.0, 0.05))):
                    resp = amp * np.exp(-2 * np.pi * fm * 0.003 * tt) * np.sin(2 * np.pi * fm * tt) * (t >= t0)
                    x += np.outer(resp, shape)
            name = f"{b}_{day}_L{lvl}.csv"
            pd.DataFrame({"t_s": t, "S1_z": x[:, 0], "S2_z": x[:, 1]}).to_csv(folder / name, index=False)
            rows.append({"file": name, "bridge": b, "date": day, "damage_level": lvl, "reassembled": 0,
                         "temperature_c": 20.0, "impact_times_s": "", "pretest": 0})
    pd.DataFrame(rows).to_csv(folder / "manifest.csv", index=False)
    return spec


if __name__ == "__main__":
    if "--test" in sys.argv:
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        spec = synthetic(tmp, np.random.default_rng(1))
        CFG.update({"f1_hz": {b: v[0] for b, v in spec.items()}, "f2_ratio": {b: v[1] for b, v in spec.items()},
                    "decay_max_s": 6.0, "fs_hz": None})
        recs = load_folder(tmp)
        rep = pretest_report(recs[:1])
        print("사전 분석 예 (BOX 첫 파일):", rep[["effective_decay_s", "peaks_hz"]].head(2).to_dict("records"))
        T, bases = judge(impacts_table(recs))
        out, labels = to_common(T, bases)
        s = out.assign(level=T.damage_level.values).groupby(["dataset", "ai1_role", "level"]).agg(
            n=("hold", "size"), hold=("hold", "sum"), anomaly=("ai1_anomaly", lambda v: v.dropna().astype(bool).mean()))
        print(s.round(3).to_string())
        print(pd.DataFrame(bases)[["ai1_baseline_id", "values"]].to_string())
        n_exp = {("hw_box", 0): 40, ("hw_box", 1): 10, ("hw_box", 2): 10, ("hw_truss", 0): 40, ("hw_truss", 1): 10, ("hw_truss", 2): 10}
        got = out.assign(level=T.damage_level.values).groupby(["dataset", "level"]).size().to_dict()
        assert got == n_exp, f"충격 수가 다름: {got}"
        assert out.hold.sum() == 0, out[out.hold].hold_reason.unique()
        assert (s.xs("test_normal", level=1).anomaly <= 0.05).all(), "합성 정상 오경보"
        assert (s.xs(2, level=2).anomaly == 1).all() and (s.xs(1, level=2).anomaly >= 0.8).all(), "합성 손상 놓침"
        print("합성 데이터 점검 통과")
        sys.exit()
    if "--demo" in sys.argv:
        # 합성 데이터 시연 결과를 공통 형식 파일로 남긴다 (검증 아님). AI② 등급 시연용 (#25, 2026-12-03 요청)
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        spec = synthetic(tmp, np.random.default_rng(1))
        CFG.update({"f1_hz": {b: v[0] for b, v in spec.items()}, "f2_ratio": {b: v[1] for b, v in spec.items()},
                    "decay_max_s": 6.0, "version": "demo"})
        T, bases = judge(impacts_table(load_folder(tmp)))
        out, labels = to_common(T, bases)
        out["ai1_validation"] = "합성 시연 (검증 아님)"
        out["dataset"] = "demo_" + out["dataset"]
        labels["dataset"] = "demo_" + labels["dataset"]
        D = ROOT / "results" / "hw" / "b2_demo"
        D.mkdir(parents=True, exist_ok=True)
        out.to_csv(D / "ai1_results.csv", index=False, encoding="utf-8-sig")
        labels.to_csv(D / "experiment_labels.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(bases).to_csv(D / "baselines.csv", index=False, encoding="utf-8-sig")
        (D / "README.md").write_text("\n".join([
            "# B2 HW 적용 합성 시연 (검증 아님)", "",
            "`python src/ai1_hw_b2.py --demo` 로 만든 합성 데이터 결과. 실제 HW 계측이 아니다.", "",
            "- 합성 조건: BOX f1 35Hz·f2/f1 4.0, TRUSS f1 48Hz·f2/f1 2.5, fs 400Hz, 날짜 간 ±0.2%, 손상 1단계 −1.5%, 2단계 −4%",
            "- 날짜: 기준 2026-12-04·05 (각 10회), 다른 날 정상 12-06 (20회), 손상 12-07 (단계별 10회). 교량마다 충격 60회 판정",
            "- `dataset` = demo_hw_box / demo_hw_truss, `ai1_validation` = 합성 시연 (검증 아님)",
            "- 정답 표 `experiment_labels.csv`: bridge, date, damage_level, damage_state(normal/damage), reassembled, temperature_c", ""]),
            encoding="utf-8")
        print(out.groupby(["dataset", "ai1_role", "ai1_status"]).size().to_string())
        sys.exit()
    if "--pretest" in sys.argv:
        folder = sys.argv[sys.argv.index("--pretest") + 1]
        rep = pretest_report(load_folder(folder))
        pd.set_option("display.width", 250)
        print(rep.to_string())
        print(rep.groupby("bridge")[["fs", "effective_decay_s"]].describe().round(3).to_string())
        sys.exit()
    if "--run" in sys.argv:
        if not CFG["fixed"]:
            raise SystemExit("설정이 고정되지 않았음: 사전 데이터로 값을 채우고 fixed=True 로 커밋한 뒤 실행")
        if (OUT / "ai1_results.csv").exists():
            raise SystemExit("결과가 이미 있음: 설정을 바꿔 다시 돌리지 않는다")
        recs = load_folder(sys.argv[sys.argv.index("--run") + 1])
        T, bases = judge(impacts_table(recs))
        out, labels = to_common(T, bases)
        OUT.mkdir(parents=True, exist_ok=True)
        out.to_csv(OUT / "ai1_results.csv", index=False, encoding="utf-8-sig")
        labels.to_csv(OUT / "experiment_labels.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(bases).to_csv(OUT / "baselines.csv", index=False, encoding="utf-8-sig")
        T.to_csv(OUT / "by_impact.csv", index=False, encoding="utf-8-sig")
        (OUT / "setup.json").write_text(json.dumps(CFG, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(out.groupby(["dataset", "ai1_role", "ai1_status"]).size().to_string())
