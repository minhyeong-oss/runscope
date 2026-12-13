# Vimeo01 실제사용 품질 게이트와 robust_v2

어두운 체육관에서 촬영된 25 fps 측면 트레드밀 영상을 실제 사용자 입력처럼 처리한 사례다. 배경 인물과 트레드밀 프레임이 주자의 다리를 가린다.

## 처리 순서

1. 원본 전체 화면으로 MediaPipe 품질을 확인했다.
2. 고정 주자 ROI와 CLAHE 밝기 보정을 적용했다.
3. 고정된 Boundary/TCN/Hybrid v1을 재학습 없이 적용했다.
4. 품질 게이트 실패 후, 이 영상을 학습에 넣지 않고 힘판 정답 개발 데이터에 랜드마크 손상 증강을 적용해 `temporal_tcn_robust_v2`를 별도로 학습했다.
5. robust_v2를 동일 영상에 적용하되, 정답이 없으므로 F1이 아닌 경계 안정성과 품질만 비교했다.

## 판정

- ROI 포즈 검출률: 0.992
- 유효 보폭: 26
- 평균 발 가시성: 0.703 — 실패
- v1 세 모델 일치도: 0.639 — 실패
- Boundary–TCN 평균 경계 차이: v1 116.7 ms → robust_v2 83.5 ms
- 최종 사용자 출력: `Unknown`

robust_v2는 합성 손상 LOSO Macro-F1을 0.435에서 0.696으로 개선하면서 깨끗한 조건 F1 약 0.700을 유지했다. 그러나 트레드밀에 실제 발이 가려진 영상은 모델 학습만으로 복원할 수 없다.

## 핵심 파일

- `reports/quality_gate_report.json`: v1 품질 게이트
- `reports_robust_v2/robust_v2_external_report.json`: robust_v2 비교
- `reports_robust_v2/three_model_four_stage_comparison.jpg`: 잘못된 관절선을 숨긴 `Unknown` 거부 화면
- `preprocess_runner_roi.py`: ROI·밝기 전처리
- `run_shadow_inference.py`: v1 실제사용 품질 게이트
- `evaluate_robust_v2.py`: 새 모델 비교

이 영상은 정답 라벨이 없으므로 모델 학습 데이터나 F1 계산에 사용하지 않았다.
품질 게이트가 실패하면 단계별 색 관절선과 Good/Bad를 사용자에게 표시하지 않는다.
