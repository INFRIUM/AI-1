# AI① 공통 출력 형식과 판정 보류 (AI② 전달용)

작성일: 2026-11-30 · 작성: AI① · 코드: `src/ai1_common_output.py` · 출력: `results/public/for_AI2_common/` · 관련: #25 AI② 회신(2026-11-26, 2절 추가 열 요청), AI② `docs/AI2_RISK_METHOD_DRAFT.md` 8절

모델마다 다른 결과 파일을 AI②가 받는 하나의 형식으로 바꾼다. 모델의 점수·임계값은 바꾸지 않는다. AI② 전문 모델 세트(AI① 이상탐지 + AI② 위험도)의 AI① 입력이다.

## 1. 파일
| 파일 | 내용 |
|---|---|
| `ai1_results.csv` | 판정 단위마다 한 행. 공통 열 + 모델별 지표값(`ind_*`) |
| `baselines.csv` | 정상 기준 ID별 기준 측정·기간·기준값 |
| `column_guide.csv` | 열 설명 (공통 + 모델별) |
| `experiment_labels.csv` | 정답 표: `experiment_id` → 원 측정 이름, 손상 상태, 날짜. 결과 파일과 따로 둔다 |

## 2. 공통 열
| 열 | 내용 |
|---|---|
| `dataset`, `experiment_id`, `window_start_us` | 연결 키. 기존 AI② 전달 파일(`for_AI2`, `for_AI2_1.4`)의 중립 ID를 그대로 쓴다 (Old ADA `OLDADA_0001–0068`, Vänersborg `VAN_0001–0064`) |
| `ai1_model`, `ai1_model_version` | 전문 모델 ID와 설정 버전 |
| `ai1_apply_mode` | `origin` = 원 교량 개발 시험. HW에서는 ①직접 / ②기준보정 / ③재학습 / ④판정보류 |
| `ai1_baseline_id` | 정상 기준 ID → `baselines.csv` |
| `anomaly_score`, `ai1_threshold`, `score_ratio` | 원 점수, 임계값, 점수 ÷ 임계값 |
| `ai1_anomaly` | 이상 판정. **판정 보류면 비움** |
| `ai1_status`, `hold`, `hold_reason` | 판정 유효 / 판정 보류와 그 이유 |
| `top_sensor` | 점수를 정한 지표·센서 |
| `ai1_role` | AI① 평가 역할 (train / calib / test_normal / damage / report). 정답은 `experiment_labels.csv` |
| `ai1_validation` | 조건표의 검증 상태: 개발 시험 / 참고용 / 통과 못 함 |
| `ind_*` | 모델이 쓴 지표값 (AI②가 정상 대비 변화량을 직접 계산할 때 사용) |

- `score_ratio`가 같아도 모델이 다르면 위험 정도가 같다는 뜻이 아니다. 위험도 기준은 AI②가 모델별로 정한다 (#25 합의).

## 3. 포함 모델 (2026-11-30, 7개)
| 모델 | 데이터 | 판정 단위 | 행 | 검증 상태 | 판정 보류 규칙 |
|---|---|---|---|---|---|
| `A1_HBTA_ARMSD` | HBTA | 10.24초 Window | 2,880 | 참고용 | 없음 |
| `A2_HBTA_FREQ` | HBTA | 측정 1개 | 45 | 통과 못 함 | 없음 |
| `A3_HBTA_LATERAL_FREQ` | HBTA (횡방향 가진만) | 측정 1개 | 20 | 통과 못 함 (개발 시험) | 길이 300초 미만, 대역 끝, 약한 봉우리, 결측 (**실행 전 고정**) |
| `B2_OLDADA_FREEDECAY_FREQ` | Old ADA | 주행 1개 (자유 감쇠 30초) | 68 | 개발 시험 | 자유 감쇠 30초 미만 (해당 없음) |
| `C1_VAN_OPENING_STRAIN` | Vänersborg | 개폐 기록 1개 | 64 | 개발 시험 | 완전 열림·닫힘 구간 10초 미만 (1.1, 사후 추가) |
| `D1_LUMO_CPCA_MEWMA` | LUMO | 1시간 | 8,322 | 통과 못 함 | 없음 |
| `E1_MOESA_TAC` | Ponte Moesa | 10분 묶음 | 276 | 통과 못 함 | 없음 |

- A는 Window별 점수를 저장하지 않아 **같은 설정·시드로 다시 계산**했고, 오경보·놓침이 저장된 `hbta_ar_msd/summary.csv`와 같은지 코드에서 확인한다. 버전으로 시험을 구분한다: `1.0-40ch-R1`(같은 날 정상), `1.0-40ch-R3`(다른 날 정상), `1.0-2sensor-R2`, `1.0-2sensor-R3`. 같은 Window가 버전마다 한 번씩 나오므로 키는 `ai1_model + ai1_model_version + experiment_id + window_start_us`.
- B1(TCN-GAT)은 Window별 점수를 저장하지 않았고 다시 계산하려면 학습이 몇 시간 걸려 넣지 않았다 (통과 못 함).
- B2는 HW와 같은 배치인 S2 결과만 넣었다. **S2 결과는 센서 2개로 계산이 되는지 확인한 것이고, HW 성능 근거로 쓰지 않는다** (AI② 확인 요청).
- **C1 1.1의 판정 보류 규칙은 v1 결과를 본 뒤 추가했다.** v1 오경보 1건(VAN_0048, 완전 열림 0.01초)을 보고 정한 규칙이다. 점수·임계값은 같고 그 1건만 보류로 표시된다. 보류를 적용한 성능(시험 정상 오경보 0/16, 손상 7/7)은 사후 규칙이라 검증 결과로 쓰지 않는다.
- D1은 조건부 방법(논문)만 넣었다. E1은 v2(10분 묶음)만 넣었다. E1의 `window_start_us`는 측정 시작 + 묶음 순번 × 10분이라 근사다.
- 통과 못 함·참고용 모델도 넣었다. AI②가 위험도 설계에 쓸지는 `ai1_validation`을 보고 정한다.

## 4. 원본 데이터
- 원본 측정 파일(수 GB–수백 GB)은 이 폴더에 넣지 않는다. 모델이 판정에 쓴 값은 `ind_*` 열에 있고, 원본 출처는 교량 데이터셋 정리 자료(각 README의 DOI)에 있다.
