# TCN 독립 실험 결과

## 결론

460개 개발 시퀀스를 사용한 subject-disjoint LOSO 결과는 다음과 같다.

| 지표 | TCN v1 | 경계 회귀 v1 |
|---|---:|---:|
| 4단계 Macro F1 | 0.700 | 0.706 |
| Landing F1 | 0.383 | 0.373 |
| Braking F1 | 0.747 | 0.764 |
| Propulsion F1 | 0.744 | 0.760 |
| Recovery F1 | 0.924 | 0.925 |

TCN은 전체 평균에서는 경계 회귀보다 0.006 낮지만 Landing은 0.010 높다.
따라서 경계 회귀를 대체하지 않고 서로 다른 오류를 보완할 하이브리드 후보로
독립 보존한다. 목표 Macro F1 0.85에는 아직 도달하지 못했다.

## 모델

- 입력: 64시점 × 26개 정규화 관절 특징
- 구조: 48채널 잔차 TCN 4블록, dilation 1/2/4/8
- 출력: 시점별 Landing/Braking/Propulsion/Recovery
- 후처리: 단계 순서를 `Recovery → Landing → Braking → Propulsion → Recovery`로 제한하는 단조 Viterbi
- 학습: 45 epoch 고정, 검증 대상자 기반 조기종료 없음

## 대상자별 Macro F1

| 제외 대상자 | F1 |
|---|---:|
| Subj05 | 0.645 |
| Subj06 | 0.754 |
| Subj07 | 0.819 |
| Subj08 | 0.834 |
| Subj09 | 0.638 |
| Subj10 | 0.523 |
| Subj12 | 0.683 |

Subj09·10의 낮은 발 궤적/동기 품질이 이번 모델에도 그대로 영향을 줬다.

## 검증 경계

- 개발: Subj05, 06, 07, 08, 09, 10, 12
- 금지: Subj04, Subj11은 학습·선택·이번 평가에서 접근하지 않음
- 이 결과는 개발 LOSO이며 새 untouched test 점수가 아님
