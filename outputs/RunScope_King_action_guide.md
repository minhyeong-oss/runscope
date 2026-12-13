# RunScope 4번째 데이터 행동강령

대상 데이터: **King treadmill running IC/TO event timing dataset**  
공식 데이터: [Mendeley Data](https://data.mendeley.com/datasets/pxy6j5hyjz/1)  
논문: [PubMed](https://pubmed.ncbi.nlm.nih.gov/31076169/)  
라이선스: CC BY 4.0

## 결론부터

이 데이터는 원시 힘·관절·마커 파형이 아니라 **IC(착지)와 TO(이륙)의 시각표**입니다. 따라서 IC와 TO는 force plate 정답으로 검증할 수 있지만, 제동에서 추진으로 바뀌는 순간은 원본에 없습니다.

가공본에서는 다음처럼 처리했습니다.

1. 착지: `ICFP` — 원본 force-plate 정답
2. 버티기: `ICFP`부터 외부 추정 경계까지
3. 밀어내기: 외부 추정 경계부터 `TOFP`까지
4. 회수: `TOFP`부터 같은 발의 다음 `ICFP`까지

2→3 경계는 앞서 처리한 Fukuchi 데이터의 속도별 `propulsion_start_pct_stance` 중앙값을 선형 보간한 **외부 추정치**입니다. `phase23_boundary_ground_truth_available=False`인 행을 실제 정답으로 부르지 마세요.

## 1. 파일은 이렇게 선택하세요

- 공식 이벤트 값은 원본 통합문서의 `All data` 시트만 사용하세요.
- `FFS`와 `RFS` 시트의 시간·오차 계산열은 공식 분석값에 합치지 마세요.
- 다만 `All data`에 없는 좌우 발은 `FFS/RFS`의 `Foot` 열만 고유 키로 연결했습니다.
- 가공본의 `foot_match_method`가 `strict_gt_key`이면 엄격 키로 연결된 행이고, `unique_subject_speed_icfp_fallback`이면 고유한 subject+speed+ICFP로 연결한 행입니다.
- 원본 파일은 수정하지 말고, 제공된 CSV/XLSX만 학습용으로 사용하세요.

## 2. 데이터는 사람 단위로 분리하세요

- `subject_manifest.csv`의 `split`을 그대로 사용하세요.
- train 10명, validation 2명, test 2명입니다.
- 같은 참가자의 6개 속도와 모든 접촉은 반드시 같은 split에 두세요.
- 행 단위 무작위 분리는 금지합니다. 같은 사람의 접촉이 train과 test에 섞이면 누수가 생깁니다.
- 교차검증이 필요하면 `fold_5`를 사용하세요.

## 3. 검출 good/review는 이렇게 정의하세요

good/bad는 러닝 자세의 좋고 나쁨이 아니라 **이벤트 검출 정확도**만 뜻합니다.

- `strict_good_10ms`: `|ICMilner−ICFP| ≤ 10 ms`이면서 `|TOFellin−TOFP| ≤ 10 ms`
- `good_20ms`: 두 오차가 모두 20 ms 이내이지만 적어도 하나가 10 ms 초과
- `review_over_20ms`: 두 오차 중 하나라도 20 ms 초과

전체 4,491건 중 strict good은 1,860건, 20 ms 기준 good 합계는 3,854건, review는 637건입니다.

`RFS/nRFS`, 자기보고 `RFS/FFS`, 나이, 성별, 달리기 속도는 good/bad 라벨이 아닙니다. 건강·부상·올바른 자세를 예측하는 목표값으로 바꾸지 마세요.

## 4. 4단계 학습에는 이렇게 사용하세요

### IC/TO 검출 모델

- 입력 파형이 별도로 있는 경우에만 이 표의 `ICFP`, `TOFP`를 정답 시각으로 연결하세요.
- 권장 기본 학습 행은 `good_detection_20ms=True`입니다.
- 오류 분석에는 `review_over_20ms` 사례를 따로 사용하세요.

### 4단계 구간 모델

- `stage1_landing_event_s`와 `stage3_propulsion_end_s`는 원본 force plate 사건입니다.
- `stage2_support_end_estimated_s`와 `stage3_propulsion_start_estimated_s`는 같은 외부 추정 경계입니다.
- `stage4_recovery_end_s`는 보조 시트에서 복원한 같은 발의 다음 IC입니다.
- `high_confidence_four_stage_cycle=True`인 4,322건을 우선 사용하세요.
- `cycle_qc_label=incomplete_boundary`인 168건은 다음 같은 발 IC가 없으므로 4단계 전체 학습에서 제외하세요.
- `cycle_qc_label=review_contact_gap`인 1건은 반대발 접촉 1건이 관측 순서에서 빠진 것으로 보이므로 검토용으로 남기세요.

중요: 이 데이터로 얻은 4단계는 **부분 실측 + 부분 추정**입니다. 성능 보고 시 “4단계 ground truth”라고 쓰지 말고 “IC/TO ground truth with externally inferred support–propulsion boundary”라고 쓰세요.

## 5. 속도 기준은 이렇게 비교하세요

- 반드시 같은 `speed_code`끼리 비교하세요.
- `speed_reference.csv`의 q10–q90은 14명에서 계산한 탐색 범위입니다.
- q10–q90 안이면 `typical candidate`, 밖이면 `review candidate` 정도로만 표현하세요.
- 정상/비정상, 부상 위험, 자세 좋음/나쁨으로 표시하지 마세요.

## 6. 모델 평가 순서

1. `split=train`으로 학습합니다.
2. `split=validation`으로 임계값과 모델을 선택합니다.
3. 선택이 끝난 뒤 `split=test`를 한 번만 평가합니다.
4. IC는 MAE와 ±10/±20 ms 성공률을 보고합니다.
5. TO도 동일하게 보고합니다.
6. 4단계 구간 결과에는 phase 2→3 경계가 추정치임을 함께 보고합니다.
7. 속도별, 자기보고 착지유형별, 측정 착지유형별 오류를 별도로 확인합니다.

## 7. 제공 파일 사용 순서

1. `RunScope_King_subject_manifest.csv` — 참가자 split/fold 확인
2. `RunScope_King_condition_summary.csv` — 참가자×속도 QC 확인
3. `RunScope_King_four_stage_events.csv` — 이벤트·4단계 경계 학습
4. `RunScope_King_detection_accuracy.csv` — 알고리즘별 정확도 검토
5. `RunScope_King_speed_reference.csv` — 속도별 탐색 기준 확인
6. `RunScope_King_case_examples.csv` — good/review/경계 누락 사례 점검
7. `RunScope_King_event_timing_processed.xlsx` — 위 내용을 한 파일에서 검토

## 절대 하지 말 것

- `RFS`를 bad, `nRFS`를 good으로 바꾸지 마세요.
- 2→3 외부 추정 경계를 원본 force-plate 정답이라고 쓰지 마세요.
- 같은 참가자를 train과 test에 나누지 마세요.
- 조건 끝의 다음 IC 누락을 나쁜 달리기 사례라고 부르지 마세요.
- 14명의 q10–q90을 임상 정상범위로 일반화하지 마세요.
