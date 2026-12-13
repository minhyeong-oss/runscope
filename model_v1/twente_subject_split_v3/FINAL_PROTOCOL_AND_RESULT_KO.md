# RunScope Twente 피험자 분리 v3 최종 결과

## 고정 분할

- 분할 단위: 피험자
- 개발군 7명: Subj05, Subj06, Subj07, Subj08, Subj09, Subj10, Subj12
- 최종 test 2명: Subj04, Subj11
- 실현 비율: 7:2명(77.8%:22.2%)
- Subj05는 사전 파일럿에서 이미 확인했기 때문에 개발군에만 포함했다.
- test 피험자는 모델 학습, 후보 선택, 임계값 결정, 특징 선택 및 조기 종료에 사용하지 않았다.

## 개발군 학습

- 힘판 기반 개발 보폭: 3,383개
- 선택 방식: 개발군 내부 leave-one-subject-out 교차검증
- 비교 후보: 속도별 중앙값, 2차 Ridge, HistGradientBoosting, Random Forest
- 선택 모델: 속도별 중앙값
- 개발군 LOSO Macro F1 평균: 0.9391
- 개발군 LOSO 피험자별 최저 Macro F1: 0.8980

## 모델 동결

- 아티팩트: `runscope_twente_v3_frozen.joblib`
- SHA-256: `47199540038179fd60d0976415ea17af779c02d0af83adfc60053132f2685ec2`
- 이 해시는 test 실행 전후 동일했다.
- test 결과를 확인한 뒤 재학습, 재보정, 모델 재선택을 수행하지 않았다.

## 최종 잠금 test

- test 피험자: Subj04, Subj11
- trial: Subj04 run_81·run_99, Subj11 run_63·run_81·run_99
- 영상 보폭: 149개
- 평가 시점: 11,111개
- Accuracy: 0.8706
- Weighted F1: 0.8712
- Macro F1: 0.7603
- 목표 Macro F1 ≥ 0.85: 미달

| 단계 | F1 |
|---|---:|
| Landing | 0.4637 |
| Braking | 0.8254 |
| Propulsion | 0.8201 |
| Recovery | 0.9321 |

| test 구간 | Macro F1 |
|---|---:|
| Subj04 전체 | 0.7772 |
| Subj11 전체 | 0.7489 |
| Subj04 run_81 | 0.7725 |
| Subj04 run_99 | 0.7818 |
| Subj11 run_63 | 0.7797 |
| Subj11 run_81 | 0.7604 |
| Subj11 run_99 | 0.7092 |

## 해석

- Accuracy와 Weighted F1은 0.87이지만, 네 단계를 같은 비중으로 보는 Macro F1은 0.760이다.
- 가장 큰 약점은 33fps 영상에서 약 30ms인 Landing 구간을 안정적으로 맞추지 못한 것이다.
- 개발군 교차검증 0.939와 잠금 test 0.760의 차이는 새로운 피험자 영상에서의 보폭 검출·동기화·개인차를 개발군 힘판 기반 평가가 충분히 반영하지 못했음을 보여준다.
- 이 test 결과는 v3의 최종 결과다. Subj04와 Subj11을 이용한 추가 학습이나 임계값 변경은 금지한다.
- 다음 모델을 개발하려면 Subj04·Subj11이 아닌 새로운 개발 데이터만 사용하고, 최종 검증에는 새로운 미사용 피험자 집단이 필요하다.

## 평가 오류 기록

최초 test 실행에서 Subj04 run_99의 마커 결측값을 보간하지 않아 동기화 상관이 NaN이 되는 평가 코드 오류가 발견됐다. 모델 아티팩트는 변경하지 않고 동기화 코드의 결측 보간만 수정했다. 잘못된 최초 결과는 `LOCKED_TEST_REPORT_INVALID_SYNC_NAN.json`으로 보존했으며, 본 문서에는 수정된 유효 평가 결과만 기록했다.
