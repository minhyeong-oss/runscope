# Quintic 300 fps 공개 영상 shadow test

공식 Quintic Sample Videos 페이지의 `Treadmill Running (SV) @ 300fps` 측면 영상을 대상으로, 고정된 RunScope 세 모델을 **재학습 없이** 적용한 외부 영상 추론 사례다.

## 원칙

- Subj04·Subj11 테스트 피험자는 접근하지 않는다.
- 공개 영상에는 힘판/전문가 4단계 정답이 없으므로 F1을 계산하지 않는다.
- 모델 간 일치도는 정확도가 아니며, 일반화 가능성을 확인하는 shadow-test 지표로만 사용한다.
- Boundary/Hybrid 모델 입력 속도는 훈련 중간 속도인 2.25 m/s로 가정한다.
- 속도 미상 영향을 보기 위해 1.75·2.25·2.75 m/s 민감도도 별도로 계산한다.

## 재현

원본 영상은 저장소에 포함하지 않는다. `source_manifest.json`의 공식 주소에서 받은 뒤 다음을 실행한다.

```bash
python case_studies/quintic_300fps_shadow_test/run_shadow_inference.py
```

입력 포즈 CSV는 60 fps 분석본에서 MediaPipe Pose로 추출한다. 출력은 `reports/`에 생성된다.

## 결과 해석

- `three_model_four_stage_comparison.jpg`: 동일한 대표 보폭에 대한 세 모델 × 네 단계 장면
- `predicted_stage_boundaries.csv`: 26개 보폭 전체의 모델별 단계 시작 시점
- `initial_contact_candidates_300fps.csv`: 300 fps 원본에서 사람이 검수할 착지 후보
- `shadow_inference_report.json`: 포즈 검출률, 모델 일치도, 속도 민감도

진짜 외부 F1을 얻으려면 착지(Initial Contact), 제동→추진 전환, Toe-off, 다음 착지를 독립적으로 라벨링해야 한다.
