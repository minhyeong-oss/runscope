# RunScope용 Fukuchi 데이터 행동강령

## 결론

이 데이터는 영상 데이터가 아니다. 따라서 RunScope의 카메라 모델을 직접 학습하는 용도가 아니라 다음 세 가지에 사용한다.

1. 4단계 이벤트 정의와 시간 순서를 검증한다.
2. 속도별 cadence·접촉시간·무릎·발목·발-골반 거리의 탐색적 기준 분포를 만든다.
3. RunScope 결과가 물리적으로 말이 되는지 단위 테스트한다.

`Injury`, 착지 유형, 경기 수준을 good/bad 정답으로 사용하지 않는다.

## 1. 참가자와 파일을 먼저 고정한다

1. `subject_manifest.csv`에서 `analysis_eligible=true`인 101개 기본 조건만 사용한다.
2. 006·007의 T30은 C3D만 있으므로 기본 분석에서 제외한다.
3. 분할은 반드시 참가자 단위로 한다. 같은 참가자의 속도와 좌우 발을 서로 다른 split에 넣지 않는다.
4. 빠른 실험은 `split` 열의 train 27명, validation 6명, test 6명을 사용한다.
5. 최종 평가는 `fold_5` 열로 참가자 그룹 5-fold 교차검증을 우선한다.
6. 논문과 같은 코호트를 재현하려면 `acquisition_batch=original_001_028`만 사용한다. 현재 아카이브 전체 분석은 39명을 사용한다.

## 2. 4단계를 이렇게 자른다

`gait_events.csv`의 한 행은 한 번의 발 접촉이다.

1. 착지: `ic_time_s` 또는 `ic_force_frame`
2. 버티기: `ic_time_s`부터 `propulsion_start_time_s` 직전까지
3. 밀어내기: `propulsion_start_time_s`부터 `to_time_s`까지
4. 회수: `to_time_s`부터 `next_same_foot_ic_time_s` 직전까지

이벤트 기준은 다음과 같다.

- 수직 힘 `Fy`를 Visual3D와 동등한 10 Hz bidirectional Butterworth 방식으로 필터링한다.
- `Fy`가 20 N을 위로 통과하면 IC, 아래로 통과하면 TO다.
- 버티기와 밀어내기 경계는 stance 20–80% 구간의 전후방 힘 `Fx` 음수→양수 교차다.
- 좌우 발은 COP와 heel/MT marker의 수평 거리를 결합해 결정한다.
- 파일 시작·끝에 걸린 불완전 접촉은 저장하지 않는다.

영상 프레임으로 옮길 때는 `round(time_s × 영상 FPS)`를 사용한다. 단, 이 데이터에는 동기화된 영상이 없으므로 실제 영상의 시작 시각 보정은 별도로 해야 한다.

## 3. 이벤트 품질 good/review를 이렇게 사용한다

`qc_label=good_extraction_case`는 이벤트 추출 품질이 좋다는 뜻이다. 달리기 자세가 좋다는 뜻이 아니다.

- 학습·기준선 계산: `qc_label=good_extraction_case`와 `eligible_for_reference=true`만 사용한다.
- 디버깅 세트: `qc_label=review_required`를 별도 보관한다.
- `qc_reasons`가 비어 있으면 이벤트 QC를 통과한 사례다.
- `next_same_foot_ic_unavailable`은 파일 끝부분 때문에 회수 종료점이 없는 사례다.
- `cross_speed_duplicate_force_and_marker_txt`는 원본 파일 중복 문제다.

## 4. 속도별 기준선을 이렇게 적용한다

`reference_metrics.csv`에서 현재 달리기 속도와 같은 `speed_code`의 행을 선택한다.

- `q10_typical_low` 이상 `q90_typical_high` 이하: `typical_candidate`
- q05–q10 또는 q90–q95: `borderline`
- `q05_deviation_low` 미만 또는 `q95_deviation_high` 초과: `deviation_review`
- `reference_status=insufficient`: 자동 판정하지 않는다.

이 분류는 통계적 검토 우선순위다. good/bad 자세나 부상 진단으로 표시하지 않는다. 사용자 화면에는 “일반 범위 후보”, “경계”, “추가 확인 필요”처럼 표현한다.

속도가 정확히 2.5, 3.5, 4.5 m/s가 아니면 다음 순서로 처리한다.

1. 초기 프로토타입은 가장 가까운 속도의 기준을 사용하고 사용한 기준 속도를 표시한다.
2. 제품화 단계에서는 속도를 연속 변수로 둔 회귀 기준선을 만든다.
3. 서로 다른 속도의 수치를 한 분포로 합치지 않는다.

## 5. 반드시 제외하거나 표시할 원본 문제

1. RBDS029, RBDS030, RBDS032의 T25/T35/T45 force·marker TXT는 속도 간 byte-identical이다. `cross_speed_duplicate_txt=true`인 9개 조건은 속도별 raw 기준선에서 제외한다. 필요하면 서로 다른 C3D를 다시 처리한다.
2. RBDS037 T35는 약 13.33초로 짧다. 개별 이벤트는 사용할 수 있지만 event count를 30초 기록과 직접 비교하지 않는다.
3. RBDS036–039의 왼쪽 processed GRF·moment·power는 손상되어 있다. 왼쪽 각도는 사용할 수 있지만 왼쪽 kinetic 기준은 C3D 재처리 전까지 제외한다.
4. 003–009의 C3D 실제 파일명은 메타데이터의 3자리 표기와 다르다. 참가자 번호를 정수로 정규화해 매칭한다.
5. 현재 코호트는 남성 38명, 여성 1명이다. 성별 일반화 성능을 주장하지 않는다.

## 6. RunScope에서 바로 쓰는 권장 순서

1. `gait_events.csv`로 IC→버티기→밀어내기→TO→회수 순서 검증 코드를 만든다.
2. 자신의 측면 영상에서 수동으로 IC, 추진 시작, TO, 동일 발 다음 IC를 50–100 stride 라벨링한다.
3. Fukuchi 이벤트에서 얻은 cadence·stance time 범위로 영상 라벨의 이상치를 찾는다.
4. `subject_metrics.csv`와 `reference_metrics.csv`로 속도별 단위 테스트를 만든다.
5. 카메라 기반 무릎 각도와 foot–pelvis 값은 자신의 영상 검증 세트에서 별도로 보정한다.
6. 트렁크 기울기는 이 데이터에 상체 marker가 없으므로 다른 공개데이터나 자체 라벨을 사용한다.
7. UI에서는 통계적 deviation과 데이터 품질 오류를 서로 다른 메시지로 표시한다.

## 7. 최소 합격 기준

- 같은 참가자가 여러 split에 나타나지 않는다.
- 단계 시간은 항상 `IC < propulsion start < TO < same-foot next IC` 순서다.
- cadence는 steps/min으로 표시한다. strides/min과 혼동하지 않는다.
- 속도별 기준선 계산에서 참가자 한 명을 한 표본으로 사용한다. 좌우 발이나 수백 개 event를 독립 참가자처럼 세지 않는다.
- `Injury`를 목표 라벨로 사용하지 않는다.
- `typical/deviation`을 임상적 good/bad로 번역하지 않는다.
