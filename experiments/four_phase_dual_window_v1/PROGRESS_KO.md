# 4단계 분석 진행 기록



[5개 baseline과 제안 모델의 단계별 F1 표](BASELINES.md)

## 표 확인과 재계산

저장소 루트에서 아래 명령을 실행하면 저장된 표가 출력된다. Python 표준 라이브러리만 사용한다.

```sh
python3 experiments/four_phase_dual_window_v1/compare_baselines.py
```

기존 RunScope 학습 환경 및 로컬 개발 산출물이 있는 환경에서는 다음 명령으로 재계산한다.

```sh
.venv_yolo/bin/python experiments/four_phase_dual_window_v1/compare_baselines.py --recompute
```

재계산에는 temporal_tcn_v1의 development_sequences_64.npz, hybrid_v1의 development_oof_component_probabilities.npz, boundary_regression_v1의 development_matched_strides.csv와 boundary_regression_v1.joblib, 이 폴더의 fusion_development_oof.npz가 필요하다. Ridge와 TCN은 참가자 제외 예측을 재사용하고 두 트리 모델은 회차마다 학습한다. 제안 모델은 contact_fusion.py에서 생성한 참가자 제외 예측을 사용한다.

## 개발 결과

- 기준 Hybrid의 Macro F1은 0.7254였다. 착지 보완 모델은 0.7336을 기록해 현재 모델로 유지했다. 네 단계 경계를 관절 궤적으로 다시 학습한 모델은 0.6804였다.
- 새 촬영은 3명, 원본 12개에서 나온 91클립이다. 동일인이 겹치지 않게 학습 26개, 검증 33개, 테스트 32개로 나눴다. 학습자의 26개 클립에서 움직임 특징을 학습한 모델은 Twente 개발군에서 0.7066, 같은 구조를 Twente만으로 학습한 대조군은 0.7177이었다.
- 학습자 한 명의 원본 3개에서 각 10초를 판독했다. 최종 착지 82건, 이지 81건을 얻었다. 모델 후보를 보며 교정한 라벨이다. 원본 하나씩 제외해 같은 발의 이벤트를 원본 ±1프레임으로 비교했다. 착지 F1은 기존 0.8293, 시점 보정 후 0.6220이었다. 이지 F1은 각각 0.8221, 0.7853이었다.
- 유지한 모델로 3,597프레임의 좌우 단계를 추정하고 구간 안에 완전히 포함된 보폭 76개를 4컷으로 출력했다. 벨트 속도는 미확인으로 학습 중앙값 8.1 km/h를 입력했다. 개인 영상에서 제동·추진의 독립 정답은 확보되지 않아 이 자료의 4단계 Macro F1은 미측정이다.
- 목표는 4단계 Macro F1 0.85 초과다. 다음 비교는 같은 개발 예측에서 착지, 제동→추진, 이지 경계를 각각 정답으로 바꿨을 때의 개선 가능 폭을 구하는 것이다.
