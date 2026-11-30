"""
AI① 공통 출력 형식과 판정 보류 (docs/AI1_COMMON_OUTPUT.md)

모델마다 다른 결과 파일을 AI②가 받는 하나의 형식으로 바꾼다. 모델 결과 자체(점수·임계값)는 바꾸지 않는다.
판정 보류는 모델별 규칙으로 정하고, 보류된 행은 ai1_anomaly 를 비운다.

실행: python src/ai1_common_output.py         → results/public/for_AI2_common/{ai1_results.csv, baselines.csv, column_guide.csv}
      python src/ai1_common_output.py --test  → 형식 점검만
"""
import sys

import numpy as np
import pandas as pd

from config import ROOT

PUB = ROOT / "results" / "public"
OUT = PUB / "for_AI2_common"

COLUMNS = [  # (이름, 설명, 단위)
    ("dataset", "데이터셋", ""),
    ("experiment_id", "실험 ID (기존 AI② 전달 파일과 같은 중립 ID). 키 = experiment_id + window_start_us", ""),
    ("window_start_us", "판정 단위 시작 시각. 측정 하나를 한 번 판정하는 모델은 측정 시작 시각", "µs"),
    ("ai1_model", "전문 모델 ID (예: B2_OLDADA_FREEDECAY_FREQ)", ""),
    ("ai1_model_version", "모델 설정 버전. 점수 체계가 바뀌면 바뀜", ""),
    ("ai1_apply_mode", "적용 방식: origin = 원 교량 개발 시험 / ①직접 / ②기준보정 / ③재학습 / ④판정보류", ""),
    ("ai1_baseline_id", "정상 기준 ID. baselines.csv 에서 기준 측정·기간 확인", ""),
    ("anomaly_score", "모델 원 점수 (모델마다 의미 다름, column_guide 참고)", "모델별"),
    ("ai1_threshold", "그 모델의 임계값", "모델별"),
    ("score_ratio", "anomaly_score ÷ ai1_threshold. 1 초과 = 이상. 모델이 다르면 같은 값이 같은 위험을 뜻하지 않음", ""),
    ("ai1_anomaly", "이상 판정 (True/False). 판정 보류면 비움", ""),
    ("ai1_status", "판정 유효 / 판정 보류", ""),
    ("hold", "판정 보류 여부", ""),
    ("hold_reason", "보류 이유 (보류 아니면 비움)", ""),
    ("top_sensor", "점수를 정한 지표·센서", ""),
    ("ai1_role", "AI① 역할: train(기준) / calib / test_normal / damage / report. 정답이 아니라 AI① 평가 역할", ""),
    ("ind_*", "모델이 쓴 지표값 (모델마다 다름, column_guide 참고)", "모델별"),
]


def finish(df):
    """공통 열 계산과 순서"""
    df["score_ratio"] = df["anomaly_score"] / df["ai1_threshold"]
    df["ai1_status"] = np.where(df["hold"], "판정 보류", "판정 유효")
    df["ai1_anomaly"] = np.where(df["hold"], None, df["score_ratio"] > 1)
    df["hold_reason"] = df["hold_reason"].where(df["hold"], "")
    base = [c for c, _, _ in COLUMNS if c != "ind_*"]
    ind = sorted(c for c in df if c.startswith("ind_"))
    return df[base + ind]


# ---------------------------------------------------------------- B2 Old ADA 자유 감쇠 고유진동수
def b2_oldada():
    r = pd.read_csv(PUB / "oldada_freedecay_model" / "by_run.csv")
    r = r[r.sensors == "S2"].copy()                         # HW와 같은 배치 (A1 L/4, A3 L/2)
    lab = pd.read_csv(PUB / "for_AI2" / "experiment_labels.csv")
    lab = lab[lab.dataset == "old_ada"]
    key = lambda st, no: f"VBA {'INT' if st.startswith('INT') else st} {st[3:] + 'km' if st.startswith('INT') else '40km'} #{no}"
    ids = dict(zip(lab.source_record, zip(lab.experiment_id, lab.start_us)))
    rows = []
    for _, x in r.iterrows():
        eid, t0 = ids[key(x.state, x.run)]
        top = "f1 (A1+A3)" if abs(x.d_f1_pct) >= abs(x.d_f2_pct) else "f2 (A1)"
        rows.append({"dataset": "old_ada", "experiment_id": eid, "window_start_us": int(t0),
                     "ai1_model": "B2_OLDADA_FREEDECAY_FREQ", "ai1_model_version": "1.0", "ai1_apply_mode": "origin",
                     "ai1_baseline_id": "B2_OLDADA_INT40_1-4", "anomaly_score": x.score_pct, "ai1_threshold": 1.0,
                     "hold": False, "hold_reason": "", "top_sensor": top,
                     "ai1_role": {"train": "train", "ai2_calib": "calib", "test": "test_normal"}.get(
                         x.role, "damage" if x.state.startswith("DMG") else "report"),
                     "ind_f1_hz": x.f1, "ind_f2_hz": x.f2, "ind_d_f1_pct": x.d_f1_pct, "ind_d_f2_pct": x.d_f2_pct})
    base = {"ai1_baseline_id": "B2_OLDADA_INT40_1-4", "ai1_model": "B2_OLDADA_FREEDECAY_FREQ", "dataset": "old_ada",
            "records": "INT 40km 주행 1–4회 (자유 감쇠 1–31초)", "period": "측정 날짜 정보 없음 (주행 순서 1–4)",
            "values": f"f1 = {r[r.role == 'train'].f1.mean():.4f}Hz, f2 = {r[r.role == 'train'].f2.mean():.4f}Hz (S2)"}
    return pd.DataFrame(rows), base


# ---------------------------------------------------------------- C1 Vänersborg 개폐 재하 변형률
C1_MIN_SAMPLES = 2000          # 10초 (200Hz). 완전 열림·닫힘 구간이 이보다 짧으면 판정 보류 (v1.1 규칙)


def c1_vanersborg():
    d = pd.read_csv(PUB / "vanersborg_strain" / "by_file.csv")
    lab = pd.read_csv(PUB / "for_AI2_1.4" / "experiment_labels.csv")
    lab = lab[lab.dataset == "vanersborg"].set_index("source_record")
    rows = []
    for _, x in d.iterrows():
        short = []
        if x.n_open < C1_MIN_SAMPLES:
            short.append(f"완전 열림 구간 {x.n_open / 200:.2f}초 < 10초")
        if x.n_closed < C1_MIN_SAMPLES:
            short.append(f"닫힘 구간 {x.n_closed / 200:.2f}초 < 10초")
        top = "SG9" if abs(x.z_C1_SG9) >= abs(x.z_C1_SG10) else "SG10"
        rows.append({"dataset": "vanersborg", "experiment_id": lab.loc[x.file, "experiment_id"],
                     "window_start_us": int(lab.loc[x.file, "start_us"]),
                     "ai1_model": "C1_VAN_OPENING_STRAIN", "ai1_model_version": "1.1", "ai1_apply_mode": "origin",
                     "ai1_baseline_id": "C1_VAN_F00-19", "anomaly_score": x.score_C1, "ai1_threshold": 3.0,
                     "hold": bool(short), "hold_reason": "; ".join(short), "top_sensor": top, "ai1_role": x.role,
                     "ind_open_sg9_um": x.open_SG9, "ind_open_sg10_um": x.open_SG10, "ind_z_sg9": x.z_C1_SG9,
                     "ind_z_sg10": x.z_C1_SG10, "ind_temp_c": x.temp})
    tr = d[d.role == "train"]
    base = {"ai1_baseline_id": "C1_VAN_F00-19", "ai1_model": "C1_VAN_OPENING_STRAIN", "dataset": "vanersborg",
            "records": "개폐 파일 0–19 (VAN_0001–VAN_0020)",
            "period": f"{tr.file.iloc[0][:10].replace('_', '-')} – {tr.file.iloc[-1][:10].replace('_', '-')}",
            "values": f"기온 {tr.temp.min():.1f}–{tr.temp.max():.1f}°C, 재하 응답 SG9 {tr.open_SG9.median():.1f}, SG10 {tr.open_SG10.median():.1f}µm/m (중앙값)"}
    return pd.DataFrame(rows), base


MODEL_GUIDE = [  # (모델, 열, 설명, 단위)
    ("B2_OLDADA_FREEDECAY_FREQ", "anomaly_score", "max(|Δf1|, |Δf2|), 정상 기준 대비 고유진동수 변화율", "%"),
    ("B2_OLDADA_FREEDECAY_FREQ", "ind_f1_hz / ind_f2_hz", "자유 감쇠 1·2차 고유진동수 (f1: A1+A3, f2: A1)", "Hz"),
    ("B2_OLDADA_FREEDECAY_FREQ", "ind_d_f1_pct / ind_d_f2_pct", "기준 대비 변화율 (부호 있음, 음수 = 낮아짐)", "%"),
    ("C1_VAN_OPENING_STRAIN", "anomaly_score", "max(|Z_SG9|, |Z_SG10|), 기온 보정 재하 응답의 표준화 잔차", "σ"),
    ("C1_VAN_OPENING_STRAIN", "ind_open_sg9_um / ind_open_sg10_um", "완전 열림 − 닫힘 변형률 (같은 자중 재하 응답)", "µm/m"),
    ("C1_VAN_OPENING_STRAIN", "ind_z_sg9 / ind_z_sg10", "기온 보정 뒤 Z (부호 있음)", "σ"),
    ("C1_VAN_OPENING_STRAIN", "ind_temp_c", "닫힘 구간 기온", "°C"),
]


def check(df):
    """AI② 전달 전 형식 점검"""
    need = [c for c, _, _ in COLUMNS if c != "ind_*"]
    miss = [c for c in need if c not in df]
    assert not miss, f"열 없음: {miss}"
    assert not df.duplicated(["experiment_id", "window_start_us"]).any(), "키 중복"
    assert df.loc[df.hold, "ai1_anomaly"].isna().all(), "보류 행에 판정이 있음"
    assert (df.loc[df.hold, "hold_reason"] != "").all(), "보류 이유 없음"
    assert df.loc[~df.hold, "ai1_anomaly"].notna().all()
    assert np.allclose(df.score_ratio, df.anomaly_score / df.ai1_threshold)


if __name__ == "__main__":
    if "--test" in sys.argv:
        t = pd.DataFrame([{"dataset": "x", "experiment_id": f"X_{i}", "window_start_us": i, "ai1_model": "M", "ai1_model_version": "1",
                           "ai1_apply_mode": "origin", "ai1_baseline_id": "B", "anomaly_score": s, "ai1_threshold": 2.0,
                           "hold": h, "hold_reason": "짧음" if h else "", "top_sensor": "", "ai1_role": "test_normal"}
                          for i, (s, h) in enumerate([(1.0, False), (3.0, False), (5.0, True)])])
        t = finish(t)
        check(t)
        assert list(t.ai1_anomaly) == [False, True, None] and list(t.ai1_status) == ["판정 유효", "판정 유효", "판정 보류"]
        print(t.to_string())
        print("형식 점검 통과")
        sys.exit()
    parts, bases = zip(b2_oldada(), c1_vanersborg())
    df = finish(pd.concat(parts, ignore_index=True))
    check(df)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "ai1_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(bases).to_csv(OUT / "baselines.csv", index=False, encoding="utf-8-sig")
    guide = [{"열 이름": c, "설명": d, "단위": u, "모델": "공통"} for c, d, u in COLUMNS]
    guide += [{"열 이름": c, "설명": d, "단위": u, "모델": m} for m, c, d, u in MODEL_GUIDE]
    pd.DataFrame(guide).to_csv(OUT / "column_guide.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    s = df.groupby(["ai1_model", "ai1_role", "ai1_status"]).agg(n=("experiment_id", "size"),
                                                                   anomaly=("ai1_anomaly", lambda v: v.dropna().astype(bool).mean()))
    print(s.round(3).to_string())
