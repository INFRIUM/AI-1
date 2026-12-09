# B2 HW 적용 합성 시연 (검증 아님)

`python src/ai1_hw_b2.py --demo` 로 만든 합성 데이터 결과. 실제 HW 계측이 아니다.

- 합성 조건: BOX f1 35Hz·f2/f1 4.0, TRUSS f1 48Hz·f2/f1 2.5, fs 400Hz, 날짜 간 ±0.2%, 손상 1단계 −1.5%, 2단계 −4%
- 날짜: 기준 2026-12-04·05 (각 10회), 다른 날 정상 12-06 (20회), 손상 12-07 (단계별 10회). 교량마다 충격 60회 판정
- `dataset` = demo_hw_box / demo_hw_truss, `ai1_validation` = 합성 시연 (검증 아님)
- 정답 표 `experiment_labels.csv`: bridge, date, damage_level, damage_state(normal/damage), reassembled, temperature_c
