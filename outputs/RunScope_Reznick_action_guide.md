# RunScope 5번 데이터 행동강령 — Reznick continuous locomotion

## 이번 가공 결과

- 참가자: 10명
- Normalized 달리기 stride 인벤토리: 4,208건
- Streaming 4단계 사건: 2,741건
- 자동 경계 추출 통과: 2,318건
- 수동 검토 필요: 423건

## 이 순서대로 하세요

1. `RunScope_Reznick_subject_manifest.csv`의 `fixed_split`을 그대로 쓰거나 `outer_lopo_fold`로 10-fold leave-one-participant-out를 하세요. stride 행을 무작위로 섞지 마세요.
2. 기본 학습은 `RunScope_Reznick_phase_events.csv`에서 `extraction_quality=good_extraction_case`만 선택하세요.
3. 4단계는 ① source initial contact, ② braking, ③ propulsion, ④ aerial recovery입니다. 2→3은 AP force가 +에서 −로 바뀌는 지점, 3→4는 수직력 20 N toe-off입니다.
4. `review_required`는 달리기 자세가 나쁘다는 뜻이 아닙니다. 자동 경계 추출이나 신호 정렬을 다시 봐야 한다는 뜻입니다.
5. `strict_good_10ms`와 `good_20ms`는 source heel-strike와 20 N force 접촉의 정렬 오차 등급일 뿐 자세 등급이 아닙니다.
6. 같은 `condition_code` 안에서 비교하세요. 속도가 다른 행을 한 기준 범위로 합치지 마세요.
7. 기준 범위가 필요하면 `RunScope_Reznick_reference_metrics.csv`의 participant-median q10–q90을 탐색용으로만 쓰세요. s2x2처럼 `n_subjects`가 작으면 기준으로 쓰지 마세요.
8. force plate는 논문 Table 2/3에 따라 N 단위로 처리했고 BW는 `N/(kg×9.81)`로 계산했습니다.
9. 원 저자가 제거한 이상 stride와 이번 `review_required`를 사람의 bad form 라벨로 바꾸지 마세요.

## good/review 규칙

- good: force 접촉 발견, 같은 발 다음 HS 존재, toe-off가 다음 HS보다 앞, AP 부호 일관성 ≥0.65, source HS와 20 N IC 차이 ≤40 ms
- review: 위 조건 중 하나라도 실패. `extraction_qc_reason`을 확인해 수동 검토 또는 제외

## 권장 고정 분리

- train: AB01, AB02, AB03, AB05, AB06, AB09
- validation: AB07, AB08
- test: AB04, AB10
- 참가자 누수를 막고, 조건 누락이 있는 AB08/AB10을 held-out에 포함해 일반화 실패를 확인합니다.

## 출처

- Dataset: https://doi.org/10.6084/m9.figshare.c.5175254.v1
- Paper: https://doi.org/10.1038/s41597-021-01057-9
- License: CC0
