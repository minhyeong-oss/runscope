# RunScope 7번째 데이터 행동강령

대상: **Kinematic and Kinetic Data of Treadmill, Overground and Outdoor Running v0.1**  
공식 기록: [Zenodo 16541185](https://zenodo.org/records/16541185)  
논문: [Baker et al., PLOS ONE 2025](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0330042)

## 결론

이 데이터는 15명의 러닝 데이터를 네 환경에서 제공합니다.

- `TM_FP`: 트레드밀 + 힘판, 8,214개 stride 파일
- `OG_FP`: 실내 지면 달리기 + 힘판, 1,176개 stride 파일
- `OG`: 실내 지면 달리기 IMU만, 607개 straightaway 파일
- `OUT`: 야외 달리기 IMU만, 50개 straightaway 파일

`TM_FP`와 `OG_FP`에서만 force-plate 기반 1~3단계를 만들 수 있습니다. 각 stride 파일은 TO 뒤 고정 길이 약 0.24초만 포함하므로 4단계 회수는 **부분 관측**입니다. 같은 발의 다음 IC까지 이어지는 완전 회수 정답은 없습니다.

## 1. 환경별 사용 규칙

### TM_FP

- IMU→AP-GRF 또는 1~3단계 모델 개발에 사용하세요.
- `eligible_for_primary_reference=True`를 기본 학습·기준선 후보로 사용하세요.
- 같은 참가자의 파일을 train과 test에 나누지 마세요.

### OG_FP

- 참가자 전체를 held-out으로 둔 overground 외부시험에 우선 사용하세요.
- 필요하면 held-out 참가자의 일부 OG_FP stride만 개인화 fine-tuning에 사용하고, 나머지를 test로 고정하세요.
- test 파일을 본 뒤 fine-tuning 파일 수나 임계값을 변경하지 마세요.

### OG와 OUT

- force 정답이 없는 환경 이동 평가용입니다.
- 모델 입력과 추론에는 사용할 수 있지만 IC·TO·제동·추진 ground truth로 사용하지 마세요.
- `OG/OUT`의 모델 예측을 정답처럼 합쳐 reference 범위를 만들지 마세요.

## 2. 4단계는 이렇게 사용하세요

1. 착지: force plate의 20 N 기준으로 원래 분할된 stance에서 `v_grf>0`이 시작되는 시점
2. 제동: IC부터 AP-GRF가 음수에서 비음수로 전환되는 경계까지
3. 추진: AP-GRF 전환 경계부터 TO까지
4. 회수: TO 뒤 파일 끝까지 관측된 고정 padding만 사용

AP-GRF에 짧은 충격성 부호 전환이 있거나 TO 근처에서 작은 재전환이 발생할 수 있습니다. 가공본은 후보 경계 중 `제동 구간의 양수`와 `추진 구간의 음수` 합이 가장 작은 경계를 선택했습니다. 이 규칙은 고정 %stance 경계를 강제로 넣지 않습니다.

반드시 다음 열을 보존하세요.

- `phase23_boundary_source`
- `phase23_boundary_ground_truth_available`
- `stage4_complete_recovery_available`
- `stage4_limitation`
- `qc_label`, `qc_reason`

완전한 4단계 cycle이 필요하면 다른 연속 데이터의 같은 발 다음 IC를 사용하거나 자체 연속 측정을 추가하세요. 이 데이터의 padding 끝을 다음 IC로 바꾸지 마세요.

## 3. good/review는 이렇게 나누세요

이 데이터의 good/review는 러닝 자세가 아니라 **파일·이벤트 추출 QC**입니다.

- `good_extraction_case`: 목표 stance가 단일 force contact block이고 IC·AP 전환·TO가 모두 유효
- `review_required`: pre-IC padding 안에 이전 contact가 겹쳐 있는 파일
- `domain_shift_no_force_ground_truth`: OG/OUT처럼 force 정답이 없는 파일

가공 결과:

- force ground-truth window: 9,390개
- good extraction: 9,353개
- review: 37개
- native AP braking→propulsion 경계: 9,390개
- 완전한 phase 4: 0개

속도, cadence, 환경, braking force, RFS 여부를 good/bad 자세 라벨로 바꾸지 마세요. 건강·부상·올바른 자세의 정답도 이 데이터에는 없습니다.

## 4. 참가자는 이렇게 분리하세요

권장 평가는 `outer_lopo_fold`를 사용한 **15-fold leave-one-participant-out**입니다.

각 outer fold에서 다음을 지키세요.

1. 해당 fold 참가자의 `TM_FP`, `OG_FP`, `OG`, `OUT`을 모두 outer test로 둡니다.
2. 나머지 참가자만 모델 개발에 사용합니다.
3. validation도 파일이 아니라 참가자 단위로 분리합니다.
4. 같은 참가자의 다른 환경을 train에 넣지 마세요.

간단한 고정 실험용으로 `split` 열도 제공합니다.

- train 11명
- validation 2명
- test 2명

`OUT`은 참가자 11~15에게만 있으므로 환경별 결과의 참가자 수를 항상 함께 보고하세요.

## 5. 속도별 기준은 이렇게 사용하세요

- `TM_FP`는 원래 nominal speed 조건별로 비교하세요.
- `OG_FP`는 관측 속도를 0.5 m/s 구간으로 묶은 `speed_group`을 사용하세요.
- event 수가 아니라 participant별 중앙값을 먼저 만든 뒤 q10·median·q90을 계산했습니다.
- q10~q90은 탐색 범위입니다. 정상/비정상 또는 good/bad 임계값이 아닙니다.

## 6. 라이선스와 무결성

- 공식 기록은 Open으로 표시되지만 License 항목이 비어 있습니다.
- 상용 이용·재배포는 저자 또는 Zenodo에 확인하기 전까지 `LICENSE_HOLD`로 두세요.
- 공식 ZIP의 MD5는 `d0ede3df73a04279e31e98a699bde86d`입니다.
- 현재 전달된 것은 압축 해제 폴더이고 ZIP 원본은 없어 MD5를 직접 재검증하지 못했습니다.
- 원본 CSV를 수정하거나 가공본으로 덮어쓰지 마세요.

## 7. 파일 사용 순서

1. `RunScope_Baker_subject_manifest.csv`: split과 LOPO fold 확인
2. `RunScope_Baker_environment_summary.csv`: 환경별 역할 확인
3. `RunScope_Baker_condition_summary.csv`: 참가자×환경×조건 확인
4. `RunScope_Baker_file_manifest.csv`: 10,047개 원본 파일의 경로와 QC 확인
5. `RunScope_Baker_phase_events.csv`: 9,390개 force window의 단계 경계 사용
6. `RunScope_Baker_reference_metrics.csv`: setting·speed별 participant-level 탐색 기준
7. `RunScope_Baker_case_examples.csv`: good/review/domain-shift 사례 확인
8. `RunScope_Baker_environment_processed.xlsx`: 전체 결과 검토

## 절대 하지 말 것

- OG/OUT에 force ground truth가 있다고 표시하지 마세요.
- TO 뒤 padding 끝을 같은 발 다음 IC로 취급하지 마세요.
- review 37개를 나쁜 러닝 자세라고 부르지 마세요.
- 같은 참가자의 다른 환경을 train과 test에 나누지 마세요.
- q10~q90을 임상 정상범위로 쓰지 마세요.
- License 확인 전 상용 재사용 또는 재배포하지 마세요.
