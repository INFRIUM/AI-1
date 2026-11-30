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
    ("ai1_role", "AI① 평가 역할: train(기준) / calib / test_normal / damage / report. 정답은 experiment_labels.csv", ""),
    ("ai1_validation", "모델 검증 상태 (조건표): 개발 시험 / 참고용 / 통과 못 함", ""),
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
                     "hold": False, "hold_reason": "", "top_sensor": top, "ai1_validation": "개발 시험",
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
                     "ai1_validation": "개발 시험",
                     "ind_open_sg9_um": x.open_SG9, "ind_open_sg10_um": x.open_SG10, "ind_z_sg9": x.z_C1_SG9,
                     "ind_z_sg10": x.z_C1_SG10, "ind_temp_c": x.temp})
    tr = d[d.role == "train"]
    base = {"ai1_baseline_id": "C1_VAN_F00-19", "ai1_model": "C1_VAN_OPENING_STRAIN", "dataset": "vanersborg",
            "records": "개폐 파일 0–19 (VAN_0001–VAN_0020)",
            "period": f"{tr.file.iloc[0][:10].replace('_', '-')} – {tr.file.iloc[-1][:10].replace('_', '-')}",
            "values": f"기온 {tr.temp.min():.1f}–{tr.temp.max():.1f}°C, 재하 응답 SG9 {tr.open_SG9.median():.1f}, SG10 {tr.open_SG10.median():.1f}µm/m (중앙값)"}
    return pd.DataFrame(rows), base


# ---------------------------------------------------------------- HBTA 공통: 측정 중립 ID
def hbta_ids():
    meta = pd.read_csv(PUB / "hbta_record_list.csv")
    return {r: f"HBTA_R{i + 1:02d}" for i, r in enumerate(meta["측정 이름"])}, meta


# ---------------------------------------------------------------- A HBTA AR(5) + MSD (같은 설정·시드로 다시 계산)
def a_hbta():
    import h5py

    import ai1_hbta_ar_msd as A
    from config import ORIGINAL_DIR

    ids, meta = hbta_ids()
    rng = np.random.default_rng(A.SEED)
    cache, rows, check_rows = {}, [], []
    with h5py.File(ORIGINAL_DIR / "hbta" / "data_100Hz.h5", "r") as f:
        for g, ch in A.GROUPS.items():
            feat = A.features(f, ch)
            for run in ("R1", "R3") if g != "two_sensors" else ("R2", "R3"):
                # A.evaluate 와 같은 순서로 난수를 써야 같은 결과가 나온다
                if run == "R3":
                    base, normal = feat["UDS1"][:A.N_TRAIN], {"UDS2": (feat["UDS2"], 0)}
                else:
                    base = np.concatenate([feat["UDS1"][:A.N_TRAIN], feat["UDS2"][:A.N_TRAIN]])
                    normal = {"UDS1": (feat["UDS1"][A.N_TRAIN:], A.N_TRAIN), "UDS2": (feat["UDS2"][A.N_TRAIN:], A.N_TRAIN)}
                train = A.augment(base, rng)
                if train.shape not in cache:
                    cache[train.shape] = A.mc_threshold(*train.shape, rng)
                thr = cache[train.shape]
                sets = {**normal, **{s: (feat[s], 0) for s in A.STATES[2:]}}
                score = {s: A.msd(train, x) for s, (x, _) in sets.items()}
                nor = np.concatenate([score[s] for s in normal])
                dam = np.concatenate([score[s] for s in A.STATES[2:]])
                check_rows.append({"run": run, "group": g, "false_alarm": (nor > thr).mean(), "missed": (dam <= thr).mean()})
                if (g, run) not in (("two_sensors", "R2"), ("two_sensors", "R3"), ("group1", "R1"), ("group1", "R3")):
                    continue
                ver = {"group1": "1.0-40ch", "two_sensors": "1.0-2sensor"}[g] + f"-{run}"
                for s, v in score.items():
                    off = sets[s][1]
                    for w, sc in enumerate(v):
                        rows.append({"dataset": "hbta", "experiment_id": ids[A.RECORD[s]],
                                     "window_start_us": int(round((A.START_S + (off + w) * A.WIN / A.FS) * 1e6)),
                                     "ai1_model": "A1_HBTA_ARMSD", "ai1_model_version": ver, "ai1_apply_mode": "origin",
                                     "ai1_baseline_id": f"A1_HBTA_{g}_{run}", "anomaly_score": sc, "ai1_threshold": thr,
                                     "hold": False, "hold_reason": "", "top_sensor": "",
                                     "ai1_role": "test_normal" if s.startswith("UDS") else "damage",
                                     "ai1_validation": "참고용"})
    saved = pd.read_csv(PUB / "hbta_ar_msd" / "summary.csv")
    chk = pd.DataFrame(check_rows).merge(saved, on=["run", "group"], suffixes=("", "_saved"))
    assert np.allclose(chk.false_alarm, chk.false_alarm_saved) and np.allclose(chk.missed, chk.missed_saved), "A 재계산이 저장 결과와 다름"
    bases = [{"ai1_baseline_id": f"A1_HBTA_{g}_{r}", "ai1_model": "A1_HBTA_ARMSD", "dataset": "hbta",
              "records": ("UDS1(MVS_P2_UDS_NM_Z_01) 앞 40 Window" if r == "R3" else "UDS1·UDS2 앞 40 Window씩") + " + 잡음 증강 20배",
              "period": "2020-09-27" if r == "R3" else "2020-09-22, 2020-09-27",
              "values": "AR(5) 계수 평균·공분산 (채널 " + ("40개 바닥 아래 z" if g == "group1" else "AG03·AG05 y·z") + ")"}
             for g, r in (("group1", "R1"), ("group1", "R3"), ("two_sensors", "R2"), ("two_sensors", "R3"))]
    return pd.DataFrame(rows), bases


# ---------------------------------------------------------------- A2 HBTA 고유진동수
def a2_hbta():
    ids, _ = hbta_ids()
    r = pd.read_csv(PUB / "hbta_freq" / "by_record.csv")
    r = r[r.sensors == "S2"]
    rows = [{"dataset": "hbta", "experiment_id": ids[x.record], "window_start_us": 90_000_000,
             "ai1_model": "A2_HBTA_FREQ", "ai1_model_version": "1.0", "ai1_apply_mode": "origin",
             "ai1_baseline_id": f"A2_HBTA_{x.config}", "anomaly_score": x.score_pct, "ai1_threshold": 1.0,
             "hold": False, "hold_reason": "", "top_sensor": "f_a" if abs(x.d_a_pct) >= abs(x.d_b_pct) else "f_b",
             "ai1_role": x.role, "ai1_validation": "통과 못 함",
             "ind_fa_hz": x.f_a, "ind_fb_hz": x.f_b, "ind_d_fa_pct": x.d_a_pct, "ind_d_fb_pct": x.d_b_pct,
             "ind_excitation": x.config} for _, x in r.iterrows()]
    m = pd.read_csv(PUB / "hbta_freq" / "modes.csv")
    bases = [{"ai1_baseline_id": f"A2_HBTA_{x.config}", "ai1_model": "A2_HBTA_FREQ", "dataset": "hbta",
              "records": f"MVS_{x.config.split('_')[0]}_UDS_{x.config.split('_')[1]}_{x.config.split('_')[2]}_01",
              "period": "2020-09-23 (P1) / 2020-09-27 (P2)", "values": f"f_a = {x.f_a:.3f}Hz, f_b = {x.f_b:.3f}Hz"}
             for _, x in m[m.sensors == "S2"].iterrows()]
    return pd.DataFrame(rows), bases


# ---------------------------------------------------------------- A3 HBTA 1차 횡 모드 고유진동수
def a3_hbta():
    ids, _ = hbta_ids()
    r = pd.read_csv(PUB / "hbta_lateral" / "by_record.csv", keep_default_na=False)
    r = r[r.sensors == "S2"]
    rows = [{"dataset": "hbta", "experiment_id": ids[x.record], "window_start_us": 90_000_000,
             "ai1_model": "A3_HBTA_LATERAL_FREQ", "ai1_model_version": "1.0", "ai1_apply_mode": "origin",
             "ai1_baseline_id": f"A3_HBTA_{x.config}", "anomaly_score": float(x.score_pct), "ai1_threshold": 1.0,
             "hold": str(x.hold) == "True", "hold_reason": x.hold_reason, "top_sensor": "f_L1 (AG03+AG05 y)",
             "ai1_role": x.role, "ai1_validation": "통과 못 함",
             "ind_f_hz": float(x.f), "ind_d_f_pct": float(x.d_pct), "ind_peak_ratio": float(x.peak_ratio),
             "ind_excitation": x.config} for _, x in r.iterrows()]
    bases = [{"ai1_baseline_id": f"A3_HBTA_{c}", "ai1_model": "A3_HBTA_LATERAL_FREQ", "dataset": "hbta",
              "records": f"MVS_{c.split('_')[0]}_UDS_SM_Y_01", "period": "2020-09-23 (P1) / 2020-09-27 (P2)",
              "values": f"f_ref = {g.f_ref.iloc[0]:.3f}Hz (1차 횡 모드)"}
             for c, g in r.groupby("config")]
    return pd.DataFrame(rows), bases


# ---------------------------------------------------------------- E1 v2 Ponte Moesa 10분 1-TAC
def e1_moesa():
    import io
    import zipfile

    from config import ORIGINAL_DIR
    from convert_public import moesa_time_us

    with zipfile.ZipFile(ORIGINAL_DIR / "moesa" / "Acceleration_Data.zip") as z:
        amb = pd.read_csv(io.BytesIO(z.read("Ambient.txt")), sep="\t")
    amb.columns = [c.strip() for c in amb.columns]
    t0 = {r.ID: moesa_time_us(f"{int(r.DAY[:2])} {r['Time Start']}") for _, r in amb.iterrows()}
    b = pd.read_csv(PUB / "moesa_tac_v2" / "by_block.csv")
    s = pd.read_csv(PUB / "moesa_tac_v2" / "summary.csv").set_index("model")
    thr = s.loc["E1v2", "threshold"]
    rows = [{"dataset": "ponte_moesa", "experiment_id": f"MOESA_{x.amb}", "window_start_us": int(t0[x.amb] + x.j * 600e6),
             "ai1_model": "E1_MOESA_TAC", "ai1_model_version": "2.0", "ai1_apply_mode": "origin",
             "ai1_baseline_id": "E1_MOESA_AMB10", "anomaly_score": x.score_E1v2, "ai1_threshold": thr,
             "hold": False, "hold_reason": "", "top_sensor": max(("P12", "P23", "P13"), key=lambda p: x[f"score_{p}"]),
             "ai1_role": {"ref": "train", "thr": "calib"}.get(x.role, x.role), "ai1_validation": "통과 못 함",
             "ind_tac_p12": x.score_P12, "ind_tac_p23": x.score_P23, "ind_tac_p13": x.score_P13} for _, x in b.iterrows()]
    bases = [{"ai1_baseline_id": "E1_MOESA_AMB10", "ai1_model": "E1_MOESA_TAC", "dataset": "ponte_moesa",
              "records": "AMB_10 (DS2) 10분 묶음, 고정 센서 1·2·3번 Z", "period": "2019-11-26 19:00 – 24:00",
              "values": "쌍별 평균 전달률 |T| 3–12Hz"}]
    return pd.DataFrame(rows), bases


# ---------------------------------------------------------------- D1 LUMO 조건부 PCA + MEWMA
def d1_lumo():
    h = pd.read_csv(PUB / "lumo_cpca" / "by_hour.csv", parse_dates=["t"])
    thr = pd.read_csv(PUB / "lumo_cpca" / "summary.csv").set_index("method").loc["conditional", "h"]
    us = (h.t.astype("datetime64[us]").astype("int64")).to_numpy()
    rows = [{"dataset": "lumo", "experiment_id": f"LUMO_{x.t:%Y%m%d}", "window_start_us": int(u),
             "ai1_model": "D1_LUMO_CPCA_MEWMA", "ai1_model_version": "1.0", "ai1_apply_mode": "origin",
             "ai1_baseline_id": "D1_LUMO_N1", "anomaly_score": x.score_conditional, "ai1_threshold": thr,
             "hold": False, "hold_reason": "", "top_sensor": "",
             "ai1_role": {"phase1": "train", "normal": "test_normal", "big": "damage", "small": "report"}[x.role],
             "ai1_validation": "통과 못 함", "ind_strain01": x.s1, "ind_strain02": x.s2, "ind_strain03": x.s3,
             "ind_temp_c": x.temp, "ind_outside_phase1_temp": bool(x.outside_phase1_temp)}
            for (_, x), u in zip(h.iterrows(), us)]
    bases = [{"ai1_baseline_id": "D1_LUMO_N1", "ai1_model": "D1_LUMO_CPCA_MEWMA", "dataset": "lumo",
              "records": "정상 N1 1시간 평균 1,665시간", "period": "2020-08-01 – 2020-10-09",
              "values": f"온도 {h[h.role == 'phase1'].temp.min():.1f}–{h[h.role == 'phase1'].temp.max():.1f}°C, MEWMA κ=0.2, ARL0 720시간"}]
    return pd.DataFrame(rows), bases


MODEL_GUIDE = [  # (모델, 열, 설명, 단위)
    ("A1_HBTA_ARMSD", "anomaly_score", "AR(5) 계수의 마할라노비스 거리 제곱 (10.24초 Window)", ""),
    ("A1_HBTA_ARMSD", "ai1_model_version", "1.0-40ch / 1.0-2sensor + R1·R2(같은 날 정상) / R3(다른 날 정상, 기준은 UDS1만)", ""),
    ("A2_HBTA_FREQ", "anomaly_score", "max(|Δf_a|, |Δf_b|), 가진 조건별 기준 대비 고유진동수 변화율 (측정 1개 판정)", "%"),
    ("A2_HBTA_FREQ", "ind_excitation", "가진 조건 (위치_방식_방향). 같은 조건끼리만 비교", ""),
    ("A3_HBTA_LATERAL_FREQ", "anomaly_score", "|Δf|, 횡방향 가진 1차 횡 모드(약 3.1Hz) 변화율 (측정 1개 판정)", "%"),
    ("A3_HBTA_LATERAL_FREQ", "ind_peak_ratio", "탐색 대역 최대값 ÷ 중앙값 (3 미만이면 판정 보류)", ""),
    ("E1_MOESA_TAC", "anomaly_score", "1 − TAC, 세 센서 쌍 평균 (10분 묶음, 크기 |T|)", ""),
    ("E1_MOESA_TAC", "window_start_us", "측정 시작 + 묶음 순번 × 10분 (유효 구간 기준이라 근사)", "µs"),
    ("D1_LUMO_CPCA_MEWMA", "anomaly_score", "MEWMA T² (조건부 PCA 재구성 변형률, 1시간)", ""),
    ("D1_LUMO_CPCA_MEWMA", "ind_outside_phase1_temp", "학습 기간 온도 범위 밖 시간", ""),
    ("B2_OLDADA_FREEDECAY_FREQ", "anomaly_score", "max(|Δf1|, |Δf2|), 정상 기준 대비 고유진동수 변화율", "%"),
    ("B2_OLDADA_FREEDECAY_FREQ", "ind_f1_hz / ind_f2_hz", "자유 감쇠 1·2차 고유진동수 (f1: A1+A3, f2: A1)", "Hz"),
    ("B2_OLDADA_FREEDECAY_FREQ", "ind_d_f1_pct / ind_d_f2_pct", "기준 대비 변화율 (부호 있음, 음수 = 낮아짐)", "%"),
    ("C1_VAN_OPENING_STRAIN", "anomaly_score", "max(|Z_SG9|, |Z_SG10|), 기온 보정 재하 응답의 표준화 잔차", "σ"),
    ("C1_VAN_OPENING_STRAIN", "ind_open_sg9_um / ind_open_sg10_um", "완전 열림 − 닫힘 변형률 (같은 자중 재하 응답)", "µm/m"),
    ("C1_VAN_OPENING_STRAIN", "ind_z_sg9 / ind_z_sg10", "기온 보정 뒤 Z (부호 있음)", "σ"),
    ("C1_VAN_OPENING_STRAIN", "ind_temp_c", "닫힘 구간 기온", "°C"),
]


def labels():
    """정답 표 (experiment_id → 원 측정·손상 상태). AI① 결과 파일과 따로 둔다"""
    out = []
    ids, meta = hbta_ids()
    for _, m in meta.iterrows():
        out.append({"dataset": "hbta", "experiment_id": ids[m["측정 이름"]], "source_record": m["측정 이름"],
                    "damage_state": m.damage_state, "date": m.date, "temperature_c": m.temperature, "note": ""})
    lab = pd.read_csv(PUB / "for_AI2" / "experiment_labels.csv")
    for _, m in lab[lab.dataset == "old_ada"].iterrows():
        out.append({"dataset": "old_ada", "experiment_id": m.experiment_id, "source_record": m.source_record,
                    "damage_state": m.damage_stage, "date": "", "temperature_c": "", "note": m.stage_description})
    lab = pd.read_csv(PUB / "for_AI2_1.4" / "experiment_labels.csv")
    for _, m in lab[lab.dataset == "vanersborg"].iterrows():
        out.append({"dataset": "vanersborg", "experiment_id": m.experiment_id, "source_record": m.source_record,
                    "damage_state": m.damage_stage, "date": m.date, "temperature_c": "", "note": m.stage_description})
    import io
    import zipfile
    from config import ORIGINAL_DIR
    with zipfile.ZipFile(ORIGINAL_DIR / "moesa" / "Acceleration_Data.zip") as z:
        amb = pd.read_csv(io.BytesIO(z.read("Ambient.txt")), sep="	")
    amb.columns = [c.strip() for c in amb.columns]
    for _, r in amb.iterrows():
        out.append({"dataset": "ponte_moesa", "experiment_id": f"MOESA_{r.ID}", "source_record": r.ID,
                    "damage_state": f"DS{int(r['DAMAGE STATE'])}", "date": r.DAY, "temperature_c": "",
                    "note": f"Setup {int(r.SETUP)} (DS2 = 기준 상태, 실제 무손상 아님)"})
    h = pd.read_csv(PUB / "lumo_cpca" / "by_hour.csv", parse_dates=["t"])
    for day, g in h.groupby(h.t.dt.strftime("%Y%m%d")):
        out.append({"dataset": "lumo", "experiment_id": f"LUMO_{day}", "source_record": f"SHMTS_{day} 1시간 평균",
                    "damage_state": "/".join(sorted(g.name.unique())), "date": f"{day[:4]}-{day[4:6]}-{day[6:]}",
                    "temperature_c": "", "note": "N = 정상 구간, DAMx_111 큰 손상, DAMx_010 작은 손상"})
    return pd.DataFrame(out)


def check(df):
    """AI② 전달 전 형식 점검"""
    need = [c for c, _, _ in COLUMNS if c != "ind_*"]
    miss = [c for c in need if c not in df]
    assert not miss, f"열 없음: {miss}"
    assert not df.duplicated(["ai1_model", "ai1_model_version", "experiment_id", "window_start_us"]).any(), "키 중복"
    assert df.loc[df.hold, "ai1_anomaly"].isna().all(), "보류 행에 판정이 있음"
    assert (df.loc[df.hold, "hold_reason"] != "").all(), "보류 이유 없음"
    assert df.loc[~df.hold, "ai1_anomaly"].notna().all()
    assert np.allclose(df.score_ratio, df.anomaly_score / df.ai1_threshold)


if __name__ == "__main__":
    if "--test" in sys.argv:
        t = pd.DataFrame([{"dataset": "x", "experiment_id": f"X_{i}", "window_start_us": i, "ai1_model": "M", "ai1_model_version": "1",
                           "ai1_apply_mode": "origin", "ai1_baseline_id": "B", "anomaly_score": s, "ai1_threshold": 2.0,
                           "hold": h, "hold_reason": "짧음" if h else "", "top_sensor": "", "ai1_role": "test_normal", "ai1_validation": "개발 시험"}
                          for i, (s, h) in enumerate([(1.0, False), (3.0, False), (5.0, True)])])
        t = finish(t)
        check(t)
        assert list(t.ai1_anomaly) == [False, True, None] and list(t.ai1_status) == ["판정 유효", "판정 유효", "판정 보류"]
        print(t.to_string())
        print("형식 점검 통과")
        sys.exit()
    parts, bases = [], []
    for fn in (a_hbta, a2_hbta, a3_hbta, b2_oldada, c1_vanersborg, d1_lumo, e1_moesa):
        d, b = fn()
        parts.append(d)
        bases += b if isinstance(b, list) else [b]
        print(f"  {fn.__name__}: {len(d)}행", flush=True)
    df = finish(pd.concat(parts, ignore_index=True))
    check(df)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "ai1_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(bases).to_csv(OUT / "baselines.csv", index=False, encoding="utf-8-sig")
    labels().to_csv(OUT / "experiment_labels.csv", index=False, encoding="utf-8-sig")
    guide = [{"열 이름": c, "설명": d, "단위": u, "모델": "공통"} for c, d, u in COLUMNS]
    guide += [{"열 이름": c, "설명": d, "단위": u, "모델": m} for m, c, d, u in MODEL_GUIDE]
    pd.DataFrame(guide).to_csv(OUT / "column_guide.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    s = df.groupby(["ai1_model", "ai1_role", "ai1_status"]).agg(n=("experiment_id", "size"),
                                                                   anomaly=("ai1_anomaly", lambda v: v.dropna().astype(bool).mean()))
    print(s.round(3).to_string())
