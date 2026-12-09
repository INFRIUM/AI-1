# B2 HW 적용: 충격 후 자유 진동 고유진동수 감시 — 실행 설정 (초안, 사전 데이터 뒤 고정)

작성일: 2026-12-03 · 작성: AI① · 코드: `src/ai1_hw_b2.py` · 근거: B2 공개 데이터 설정 `docs/AI1_OLDADA_FREEDECAY_SETUP.md`, 조건표 7–8절 · 관련: #25 (7314562631), HW 회신 (2026-12-01·03), AI② HW 등급 설계 v3

**상태: 초안.** HW 실제 계측으로 B2 적합성을 확인한다 (2026-12-03 결정, 교수님 피드백 취지). 이번 학기(15주차) 안에 사전 데이터로 설정 고정 → 기간 안에서 본 측정·판정. 방학 중 작업은 없고, 기간 안에 못 하면 그 상태로 보고한다. HW 사전 정상 충격 데이터를 받은 뒤 2절의 빈 값을 채우고 `CFG["fixed"] = True`로 커밋해 고정한다. 고정 전에는 코드가 본 측정(`--run`)을 거부한다. 고정 뒤에는 결과를 보고 설정을 바꿔 다시 돌리지 않는다. 사전 데이터는 설정 확정에만 쓰고 최종 평가에서 뺀다.

## 1. HW와 데이터
| 항목 | 내용 |
|---|---|
| 교량 | BOX, TRUSS (각 600mm). 교량마다 따로 기준·판정 |
| 센서 | S1 = 150mm (L/4), S2 = 300mm (L/2), **MPU-6050** 3축 가속도 (자이로 포함, B2는 가속도만 사용. 2026-12-09 HW 확인, 이전 LIS2DW12에서 변경). T1 = DS18B20 온도 |
| 가진 | 225mm (3L/8) 같은 위치·같은 세기 충격, 충격 후 30초 이상 기록 |
| 판정 단위 | 충격 1회 |
| 입력 | 폴더 = `manifest.csv` + 측정 CSV. manifest 열: `file, bridge, date, damage_level, reassembled, temperature_c, impact_times_s(선택), pretest` |
| 측정 수 (HW 계획) | 정상 기준 2일 × 10회 이상, 다른 날 독립 정상 20회 이상, 손상 단계별 10회 이상 (교량마다) |

## 2. 사전 데이터로 채울 값 (`CFG`)
| 값 | 정하는 방법 | 채운 값 |
|---|---|---|
| 파일 열 이름·시간 단위·수직축 | HW 파일 형식과 설치 방향 | (대기) |
| 샘플링 `fs_hz` | 시간 열에서 계산한 실제 값 확인 | (대기) |
| `f1_hz` (BOX, TRUSS) | `--pretest`의 봉우리 후보 중 S1·S2 모두에 있고 충격마다 같은 가장 낮은 수직 모드 | (대기) |
| `f2_ratio` | 두 번째 수직 모드 ÷ f1. S1(L/4)에 크고 S2(L/2)에 작아야 함 (2차 모드 마디). 없으면 f2 쓰지 않음 | (대기) |
| `decay_max_s` | 유효 자유 진동 길이 (`--pretest`의 `effective_decay_s`, 잡음 3배 이상인 길이)의 사전 측정 최솟값 이하로 | (대기) |
| `hold_saturation_ms2` | 센서 측정 범위(FS) 설정값 | (대기) |
| 충격 감지 `impact_k`, `impact_rise` | 사전 측정에서 모든 충격을 빠짐없이·중복 없이 잡는지 확인 | 기본 8, 3 |

## 3. 미리 정한 규칙 (사전 데이터와 관계없이 고정)
| 항목 | 규칙 | 근거 |
|---|---|---|
| 자유 진동 시작 | 충격 봉우리 뒤 f1 2주기 | 직접 충격 응답 제외 |
| 스펙트럼 | 채널마다 추세 제거, Welch 한 조각 = f1 20주기(2의 거듭제곱 올림), nfft 8배, 포물선 보간 | B2와 같음 (Old ADA: 10.24초 ≈ f1 30주기) |
| f1 | S1+S2 합, 0.8–1.2 × f1 | B2와 같음 |
| f2 | **S1만** (L/2는 2차 모드 마디), f2_ratio × f1 의 ±15% | B2 (Old ADA f2는 L/4 쪽 센서) |
| 기준 | 교량별 정상 날짜 처음 2일의 보류 아닌 충격 f1·f2 평균 | AI② v3 |
| 시험 정상 | 기준에 쓰지 않은 날의 정상 (`test_normal`) | AI② v3 |
| 점수 | max(|Δf1|, |Δf2|) [%] | B2와 같음 |
| 임계값 T | max(1%, 기준 2일 사이 날짜 평균 차이 × 2) | B2 공개 데이터 1% + HW 날짜 변동 |
| 기준이 없으면 | 정상 날짜가 3일(기준 2 + 시험 1) 미만인 교량은 전부 판정 보류 | AI② v3 |

## 4. 판정 보류 규칙 (실행 전 고정)
| 규칙 | 기준 |
|---|---|
| 자유 진동 짧음 | 자유 진동 길이 < f1 30주기 (Old ADA 30초 대신 주기 수로. HW 질문 반영) |
| 다시 타격 | 자유 진동 구간 안에 다음 충격이 있음 |
| 대역 끝 | f1 또는 f2 봉우리가 탐색 대역 끝 0.5% 이내 |
| 봉우리 약함 | 탐색 대역 최대 ÷ 중앙값 < 3 |
| 결측 | 구간 결측 > 1% |
| 포화 | 구간 최대 ≥ 센서 포화 값 (2절에서 채움) |

## 5. 출력 (AI② 공통 형식)
- 버전 `ai1_model_version`: 설정을 고정하는 커밋에서 `1.0`. 사전 데이터로 설정을 다시 고정하면 `1.1`, `1.2`… 합성 시연은 `demo`.
- 판정 보류 코드 `hold_code` (플랫폼 표시용 고정 목록, 코드 `HOLD_CODES`): `SHORT_DECAY` 자유 진동이 f1 30주기보다 짧음 / `RETAP` 자유 진동 구간 안에 다음 충격 / `BAND_EDGE` 봉우리가 탐색 대역 끝 / `WEAK_PEAK` 봉우리 약함 / `MISSING` 결측 1% 초과 / `SATURATION` 센서 포화 / `INSUFFICIENT_DAYS` 정상 날짜 3일 미만.
- `results/hw/b2/ai1_results.csv`: `dataset` = `hw_box`/`hw_truss`, `experiment_id` = 측정 파일 이름, `window_start_us` = 충격 시각, `ai1_model` = `B2_HW_FREEDECAY_FREQ`, `ai1_apply_mode` = ②기준보정, `ai1_role` = train / test_normal / damage, `hold`, `hold_reason`(설명 문장), `hold_code`(고정 코드, `;`로 이음), `ind_f1_hz`, `ind_f2_hz`, `ind_d_f1_pct`, `ind_d_f2_pct`, `ind_decay_s`, `ind_peak_ratio1`.
- `experiment_labels.csv`: `bridge`, `date`, `damage_level`, `damage_state`(normal/damage), `reassembled`, `temperature_c` (AI② v3 요청).
- manifest `accel_unit`이 g이면 m/s²로 바꾼다. 실제 샘플링은 시간 열에서 계산하고, manifest `fs_hz`(설정값)는 시간 열이 없을 때만 쓴다.
- 합성 시연: `--demo` → `results/hw/b2_demo/` (검증 아님, AI② 등급 시연용).
- `baselines.csv`, `by_impact.csv`, `setup.json`.

## 6. 판단 기준 (AI②와 같음)
- 교량별: 다른 날 정상 오경보 ≤ 5% 그리고 큰 손상(가장 큰 단계) 탐지 ≥ 80%. 손상 단계별 탐지율, 날짜별 오경보, 재조립 직후 오경보를 함께 보고한다.
- 공개 데이터 B2에서 반 절단처럼 강성 변화가 작은 손상은 잡지 못했다. 작은 손상 단계는 못 잡을 수 있다고 미리 적는다.

## 7. 합성 점검 (`--test`, 2026-12-03 통과)
- BOX f1 35Hz·f2/f1 4.0, TRUSS f1 48Hz·f2/f1 2.5, fs 400Hz, 날짜 간 ±0.2%, 손상 1단계 −1.5%, 2단계 −4%. 교량마다 충격 60회 (기준 2일 × 10, 다른 날 정상 20, 손상 1·2단계 각 10).
- 결과: 충격 60회 모두 감지, 판정 보류 0, 시험 정상 오경보 0%, 손상 1·2단계 탐지 100%.
- 코드 점검 중 고친 점: 처음 충격 감지가 봉우리 기준이라 두 모드가 겹친 충격의 뒤 봉우리를 울림으로 잘못 버렸다 (손상 2단계 충격 일부 누락). 문턱을 처음 넘는 시점을 기준으로 바꾸고, 점검에 충격 수 확인을 넣었다.

## 8. 순서
1. (지금) 이 초안과 코드 커밋.
2. HW 사전 데이터 → `python src/ai1_hw_b2.py --pretest <폴더>` → 2절 값 채움 → `fixed = True` 커밋 → HW에 "설정 고정, 본 측정 시작" 알림.
3. 본 측정 → `--run` 1회 → `results/hw/b2/` → AI②에 전달.

## 9. 입력 형식 v2와 AI② 실시간 전송 (2026-12-10, #27 합의 반영)
- **입력 v2** (`HW_데이터형식_안내` v2): 충격 1회 = 파형 CSV 1개(`relative_time_s`, `S1_x…S2_z`, 단위 g) + manifest 1행(`impact_event_id`, `impact_at` UTC ms, `bridge`, `fs_hz`, `accel_unit`, `accel_range_g`, `dlpf_cfg`, `damage_level`, `reassembled`, `temperature_c`, `pretest` 등).
  - 시각이 고르지 않으면 실제 샘플링(시간 간격 중앙값)으로 격자를 다시 맞춘다. 연속 누락 3샘플 이하는 선형 보간, 더 길면 NaN → `MISSING` 보류.
  - 충격 위치는 `relative_time_s = 0` 근처(−0.05 ~ +0.1초) 최대값으로 맞춰 자유 진동 구간을 잡는다. **출력 `impact_at`은 HW 값을 그대로 쓴다.**
  - 출력과 정답 표에 `impact_event_id`, `impact_at` 열을 넣는다.
  - 점검: `python src/ai1_hw_b2.py --test-v2` (약 195Hz ± 흔들림, 1% 단일 누락, 긴 누락 1건, 단위 g) — 2026-12-10 통과: 정상 0/20, 손상 9/9, 긴 누락 1건 `MISSING`.
- **AI② 실시간 전송** (`src/ai1_b2_messages.py`): `B2_RESULT`(판정 직후, 정상·이상·보류 모두), `AI1_STATUS`(10초, `ai1_state` = OK / BASELINE_COLLECTING / ERROR). JSON HTTP POST, 주소·토큰은 환경변수 `AI2_B2_URL`, `AI2_B2_TOKEN`. 주소가 없으면 `results/hw/b2_messages/outbox.jsonl`에 쌓는다. 재전송 1·2·4…초(최대 60초), 4xx는 재전송 안 함.
  - 점검: `python src/ai1_b2_messages.py --test` (로컬 가짜 서버: 503 재전송, 중복 200, 422, 인증 헤더, 합성 120건 시간순) — 통과.
- 남은 일: 운영용 파일 수신 주소(`POST /api/v1/b2/impacts`), 사전 데이터로 설정 고정.
- **센서 1개 허용 (2026-12-10, #27 7555892179):** 파형 CSV에 S1 열만 있으면 S1만으로 f1·f2를 구한다(`top_sensor` = `f1 (S1)`). HW 코드가 현재 MPU-6050 1개 기준이라 첫 시험은 S1(150mm)만일 수 있다. 센서 구성이 바뀌면 같은 기준을 쓰지 않는다.
- **`bridge_id` 통과:** manifest의 BE 교량 ID를 결과 파일·정답 표·`B2_RESULT`에 그대로 넣는다(BE 요청 7555775253).
- 점검: `--test-v2`에 센서 1개 + `bridge_id` 경우 추가 — 통과.
