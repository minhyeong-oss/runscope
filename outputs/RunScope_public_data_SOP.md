# RunScope 공개데이터 수집·분리·라벨링 행동강령

이 문서는 RunScope의 고정 측면 러닝 영상 분석을 위해 공개데이터를 받는 순간부터 4단계 라벨, 참조범위, good/deviation 사례를 만드는 과정을 고정한다.

핵심 원칙은 다음 두 작업을 분리하는 것이다.

- **Phase detector:** 착지(IC), 버티기 대표 프레임, toe-off(TO), 다리 회수 대표 프레임을 찾는다.
- **Quality assessor:** 단계별 측정값이 조건별 참조범위와 전문가 판정에 얼마나 부합하는지 평가한다.

공개데이터의 건강 여부, 부상 여부, 러닝 수준 또는 착지 유형을 good/bad 정답으로 바꾸지 않는다.

---

## 0. 가장 먼저 할 일

### 0-1. 연구용과 상용을 구분한다

1. 현재 작업이 연구·수업용 프로토타입인지, 향후 상용 서비스 학습인지 문서에 적는다.
2. 데이터 라이선스와 접근 조건을 `dataset_registry.csv`에 기록한다.
3. 상용 이용이 불명확하면 모델 학습에 넣지 말고 `LICENSE_HOLD`로 둔다.
4. 특히 BML-MoVi는 비상업 연구 전용이므로 상용 가능성이 있으면 서면 허가 전까지 사용하지 않는다.
5. BioCV는 접근 승인과 인물 영상 이용조건을 따르고, 추출 영상·이미지를 재배포하지 않는다.

### 0-2. 폴더를 이렇게 만든다

```text
data/
  raw/                 # 내려받은 원본. 수정·덮어쓰기 금지
    biocv/
    fukuchi_rbds/
    king_events/
    reznick_locomotion/
    ric_1798/
    running_env/
    bml_movi/
  staging/             # 압축 해제, 형식 변환, QC 중간 결과
  processed/           # 통일된 event·metric·pose 결과
  manifests/           # 데이터 등록표, split, 제외 사유
  annotations/         # 전문가 원본 평가와 합의 라벨
  reports/             # QC, 분포, 성능 보고서
```

### 0-3. 원본 보호 규칙

1. `raw/`의 파일은 읽기 전용으로 취급한다.
2. DOI, 버전, 다운로드 날짜, 라이선스, 접근조건, 원본 파일명, MD5/SHA256을 기록한다.
3. 압축 해제·영상 변환·필터링 결과는 모두 `staging/` 또는 `processed/`에 저장한다.
4. 데이터셋마다 좌표계, 단위, sampling rate, event 정의를 `README_dataset.md`에 적는다.
5. 원본 참가자 ID를 임의로 바꾸지 않는다. 통합 ID는 `dataset_id:subject_id` 형식으로 별도 생성한다.

---

## 1. 공통 4단계 운영 정의

네 단계는 동일한 길이의 4개 구간이 아니라 한 gait cycle의 대표 이벤트·프레임이다.

| 단계 | RunScope 운영 정의 | 우선 정답 | 대체 정답 |
|---|---|---|---|
| 착지 | 수직 지면반력이 접촉 임계값을 처음 위로 통과 | force-plate IC | 검증된 kinematic event 또는 전문가 합의 |
| 버티기 | IC–TO 내부 최대 stance knee flexion | 3D joint centre | 검증된 2D pose 각도 |
| 밀어내기 | force contact가 끝나는 TO | force-plate TO | 검증된 kinematic event 또는 전문가 합의 |
| 다리 회수 | TO–다음 같은 발 IC 사이 최대 swing knee flexion | 3D joint centre | heel–hip 최소거리 또는 검증된 2D pose |

### 1-1. 반드시 지킬 규칙

1. `IC_i → TO_i → 같은 발의 IC_i+1`이 모두 있어야 완전한 cycle로 인정한다.
2. 버티기 대표 프레임은 `IC+10% stance`부터 `TO-10% stance` 사이에서 찾는다.
3. 화면에 보여줄 밀어내기 대표 프레임은 보통 `TO-1 frame`으로 하되, `toeoff_frame` 자체도 따로 보존한다.
4. TO–다음 IC가 잘리면 회수 프레임을 추정하지 말고 cycle을 제외한다.
5. 서로 다른 sampling rate는 프레임 비율이 아니라 timestamp로 맞춘다.
6. 200fps 정답을 30fps 영상으로 옮길 때는 다음처럼 계산한다.

```text
event_time = source_frame / source_fps
target_frame = round(event_time * target_fps)
```

7. 0-based와 1-based frame index 차이를 데이터셋별 첫 10 trial에서 눈으로 확인한다.
8. `phase_label`과 `quality_label`을 같은 열에 넣지 않는다.

---

## 2. BioCV: 영상 4단계 정답의 주력 데이터

출처: [공식 저장소](https://researchdata.bath.ac.uk/1258/), [데이터 논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC11604968/)

### 2-1. 다운로드

1. 공식 페이지의 `Request Access`를 누르거나 `research-data@bath.ac.uk`에 접근을 요청한다.
2. 사용 목적은 “측면 러닝 영상의 markerless pose 및 gait-event 검출 연구·검증”으로 명시한다.
3. 전체를 한 번에 받지 말고 참가자 3명 archive로 파이프라인을 먼저 검증한다.
4. 검증 후 15개 참가자 `.tar`, `calibrationUpdate.tar`, `markerNotes.tar`를 받는다.
5. 참가자 archive를 먼저 풀고 updated calibration을 적용한다.
6. 데이터는 참가자당 약 15GB 수준이므로 전체 저장공간을 먼저 확보한다.

### 2-2. 사용할 파일

```text
Pxx/
  calib_00/
  RUN_01/
    0.mp4 ... 8.mp4
    raw.c3d
    markers.c3d
    led.c3d
    markers.events.frames
    markers.events.time
```

- `markers.c3d`: 처리된 marker와 joint centre. 4단계 생성에 우선 사용한다.
- `markers.events.frames`: 프레임 기반 gait event.
- `markers.events.time`: 시간 기반 gait event.
- `raw.c3d`: 재처리가 필요할 때만 사용한다.
- `led.c3d`: 영상–mocap 정렬 신뢰도 확인에 사용한다.
- markerless trial: 영상만 있으므로 supervised phase 정답 생성에는 사용하지 않는다.

### 2-3. 측면 카메라를 고른다

1. 각 참가자의 `RUN_01` 9개 영상에서 중앙 프레임 contact sheet를 만든다.
2. 진행방향에 수직이고 머리부터 발까지 보이는 카메라를 고른다.
3. `subject_id,camera_id,view_direction,selection_reason`을 저장한다.
4. 같은 참가자 모든 trial에 같은 카메라를 우선 사용한다.
5. 카메라를 바꾸면 이유를 manifest에 남긴다.

### 2-4. 이벤트를 추출한다

1. force 기반 이벤트를 우선한다.

   - 오른발 IC: `RON`
   - 왼발 IC: `LON`
   - 오른발 TO: `ROFF`
   - 왼발 TO: `LOFF`

2. force 이벤트가 없는 주변 cycle에는 kinematic 이벤트를 사용할 수 있다.

   - `RHS/LHS`, `RTO/LTO`
   - 이 경우 `event_source=kinematic`으로 기록한다.

3. `markers.c3d`에서 hip–knee–ankle로 무릎 굴곡을 계산한다.
4. IC–TO 사이 최대 stance knee flexion을 `midstance_frame`으로 저장한다.
5. TO–다음 같은 발 IC 사이 최대 swing knee flexion을 `recovery_frame`으로 저장한다.
6. 이벤트와 영상 overlay를 최소 10 trial에서 직접 확인한다.

### 2-5. QC와 제외

- `P28_RUN_10`: 존재하지 않으므로 manifest에서 누락으로 기록한다.
- P08 일부 영상: frame-jump artifact를 검사하고 영향받은 camera/trial을 제외한다.
- `led.c3d`가 없으면 `event_confidence=low`로 표시하고 주 학습셋에서는 제외하는 것을 우선한다.
- `markerNotes`의 큰 marker gap이 단계 주변에 있으면 해당 cycle을 `HOLD`로 둔다.
- H.265/YUV444p 영상은 FFmpeg, VLC 또는 FFmpeg backend OpenCV로 읽는다.

### 2-6. 분리

- 권장 고정 split: **9명 train / 3명 validation / 3명 locked test**
- 또는 participant 기준 5-fold GroupKFold: 매 fold 12명 개발, 3명 hold-out
- 같은 참가자의 모든 trial·카메라·발은 반드시 같은 split에 둔다.
- 9개 카메라를 서로 다른 독립 참가자처럼 세지 않는다.

### 2-7. BioCV의 good/bad 사용법

**사용한다**

- phase detection 정답
- usable/unusable 영상 QC
- 전문가가 새로 평가한 단계별 특정 편차

**사용하지 않는다**

- 건강한 참가자이므로 전부 good
- 분포 평균에서 멀기 때문에 bad
- markerless trial을 force-ground-truth로 간주

---

## 3. Fukuchi RBDS: 속도별 phase·관절각 참조범위

출처: [Figshare DOI](https://doi.org/10.6084/m9.figshare.4543435), [데이터 논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC5426356/)

### 3-1. 다운로드

1. DOI에서 최신 공개 version을 확인한다.
2. `Download all`로 압축파일을 받는다.
3. 실제 사용 version과 다운로드 날짜를 기록한다.
4. 다음 파일이 있는지 검사한다.

```text
RBDSinfo.xlsx / RBDSinfo.txt
RBDSxxxstatic.c3d
RBDSxxxrunT25.c3d
RBDSxxxrunT35.c3d
RBDSxxxrunT45.c3d
RBDSxxxrunT25markers.txt / forces.txt
RBDSxxxrunT35markers.txt / forces.txt
RBDSxxxrunT45markers.txt / forces.txt
RBDSxxxprocessed.txt
RBDSmodelV3D.mdh
RBDSpipelineV3D.v3s
```

`T25/T35/T45`는 각각 2.5/3.5/4.5m/s이다. Marker는 150Hz, force는 300Hz이다.

### 3-2. phase를 만든다

1. raw C3D 또는 marker/force TXT를 사용한다. `processed.txt`는 개별 stride event 학습에 사용하지 않는다.
2. 논문과 동일하게 marker와 GRF에 4차 저역통과 Butterworth 10Hz를 적용한다.
3. 이 데이터 좌표계의 수직 GRF인 `Fy`를 사용한다.
4. `Fy`가 20N을 위로 통과하면 IC, 아래로 통과하면 TO로 정한다.
5. Force event time과 가장 가까운 marker timestamp를 선택한다.
6. BioCV와 동일한 규칙으로 midstance와 recovery를 파생한다.
7. Visual3D model/pipeline을 쓸 수 없으면 static calibration과 marker 정의로 joint centre를 재구성한다. 단순 cluster 중심을 관절중심으로 쓰지 않는다.

### 3-3. 참조범위를 만든다

1. 2.5, 3.5, 4.5m/s를 서로 섞지 않는다.
2. 참가자별·속도별 valid stride 중앙값을 먼저 구한다.
3. 공간거리는 신장 또는 다리길이로 정규화한다.
4. train 참가자만 이용해 median/MAD와 q05, q10, q90, q95를 저장한다.
5. `q10–q90`을 전형적 범위 후보, `<q05` 또는 `>q95`를 편차 검토 후보로 둔다.
6. 이 분위수는 임상 기준이 아니므로 전문가 승인 전에는 `good/bad`라고 부르지 않는다.
7. cadence가 strides/min인지 steps/min인지 반드시 확인한다.

### 3-4. 분리

- 권장: participant 기준 5-fold GroupKFold
- 고정 split이 필요하면 **17명 train / 5명 validation / 6명 test**
- 같은 참가자의 세 속도·양발·모든 stride를 같은 split에 둔다.
- 성별과 foot-strike 분포를 확인하되 희귀 범주 때문에 사람을 쪼개지 않는다.

### 3-5. good/bad 금지 규칙

- elite = good 금지
- recreational = bad 금지
- injury history = bad 금지
- rearfoot = bad 금지
- forefoot/midfoot = good 금지

이 데이터에서는 `reference_candidate`, `outlier_candidate`, foot-strike 비교군만 만들고, 최종 품질 라벨은 자체 영상의 전문가 판정으로 확정한다.

---

## 4. King IC/TO 데이터: event detector 외부검증

출처: [Mendeley Data v1](https://data.mendeley.com/datasets/pxy6j5hyjz/1)

### 4-1. 다운로드

1. 페이지에서 `Download All`을 선택한다.
2. DOI `10.17632/pxy6j5hyjz.1`, 버전 1, CC BY 4.0을 registry에 기록한다.
3. Tab-delimited raw file을 그대로 보존하고 CSV로 변환한 사본을 `staging/`에 만든다.

### 4-2. 사용할 열

- Subject ID
- running speed
- self-reported foot-strike pattern
- `ICFP`: force-plate IC 정답
- `TOFP`: force-plate TO 정답
- Milner/Alvim/modified Alvim/Fellin 알고리즘 시간
- observed foot-strike pattern

### 4-3. 사용법

1. 이 데이터는 14명, 6속도(2.24, 2.68, 3.13, 3.58, 4.02, 4.48m/s), 총 4,491 contact의 event timestamp 평가용이다.
2. `ICFP/TOFP`를 유일한 ground truth로 둔다.
3. 다음 오차를 contact별로 계산한다.

```text
ic_error_ms = 1000 * (IC_pred - ICFP)
to_error_ms = 1000 * (TO_pred - TOFP)
```

4. MAE와 signed bias를 보고하고, 초기 벤치마크로 `event_hit_10ms`, `event_hit_20ms`, `event_miss`를 함께 계산한다. 이 허용창은 제품 정확도 기준이 아니라 알고리즘 비교 기준이다.
5. TO가 IC보다 이르거나 필수값이 누락된 행은 `INVALID`로 보류한다.
6. Self-reported FSP보다 contact별 observed FSP를 subgroup 분석에 우선한다.
7. RGB·pose가 없으므로 phase 영상 모델 학습이나 ② 버티기·④ 회수 라벨 생성에는 넣지 않는다.
8. 전체 14명을 **외부 검증셋**으로 고정하고 training에 사용하지 않는다. 보정식을 꼭 학습해야 한다면 Subject ID 기준 LOSO 또는 GroupKFold를 사용한다.
9. foot-strike 유형은 subgroup 성능 보고에만 쓰고 good/bad로 바꾸지 않는다.

---

## 5. Reznick continuously varying locomotion: 속도 변화 강건성

출처: [공식 Figshare collection](https://springernature.figshare.com/collections/Lower-limb_Kinematics_and_Kinetics_During_Continuously_Varying_Human_Locomotion/5175254)

### 5-1. 다운로드

다음 네 항목을 각각 받는다.

1. `README`
2. `Normalized Dataset`의 `Normalized.mat` 약 1.43GB
3. `Example Script`
4. event timestamp와 전이 연속신호가 필요할 때 `Streaming Dataset`의 `Streaming.mat` 약 2.04GB

실험 소개 영상은 학습용 동기화 RGB가 아니므로 내려받아도 모델 학습에는 사용하지 않는다.

### 5-2. 사용법

1. level running 1.8/2.0/2.2/2.4m/s를 먼저 추출한다.
2. 그 다음 가속·감속과 walk–run transition을 robustness set으로 분리한다.
3. `events` 구조의 stride 시작 IC와 stance→swing 경계를 TO로 사용한다. 정확한 field명은 README와 Example Script를 그대로 따르고 추측해서 만들지 않는다.
4. IC–TO의 최대 sagittal knee flexion을 버티기, TO–다음 IC의 최대 knee flexion을 회수로 만든다.
5. Normalized 자료는 cycle당 150 point waveform·비율 비교, Streaming 자료는 원시 event time·ms 오차 검증에 사용한다.
6. 권장은 participant leave-one-out 10-fold다. 고정 split이 필요하면 6/2/2명을 여러 번 회전한다.
7. 먼저 steady-run으로 개발하고, 같은 held-out 참가자의 acceleration/deceleration/walk-to-run을 robustness test로 둔다.
8. 저자 QC에서 제거된 stride는 bad form이 아니라 data-quality reject다.
9. 속도·가속·전환 조건을 bad로 부르지 않는다.

---

## 6. Running Injury Clinic 1,798: 대규모 참조분포

출처: [Figshare+](https://plus.figshare.com/articles/dataset/Running_Injury_Clinic_Kinematic_Dataset/24255795), [공식 논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC11564798/)

### 6-1. 다운로드 순서

1. 먼저 `README.txt`, `run_data_meta.csv`, `supplementary_materials.zip`을 받는다.
2. 메타데이터와 공식 processing/tutorial을 확인한다.
3. 그 다음 약 22.75GB의 `ric_data.zip`을 받는다.
4. 현재 공식 파일의 MD5와 비교한다.

```text
run_data_meta.csv  63d779c59fa8133865f61f632c403c36
ric_data.zip       b90507353d81d57a2f21429874890bc1
```

5. `walk_data_meta.csv`와 walking trial은 RunScope 러닝 참조분포에서 제외한다.
6. 최신 version, 실제 file ID와 checksum은 다운로드 당일 다시 확인한다.

### 6-2. 엄격 참조군

1. `InjDefn=No Injury` 세션만 후보로 둔다.
2. running speed, 키, 필요한 marker가 존재해야 한다.
3. 심각한 event-detection 또는 stride-rejection 경고가 없어야 한다.
4. 가능하면 공개된 모든 세션이 No Injury인 참가자를 우선한다.
5. 참가자별·속도별 stride 중앙값 하나를 참조분포의 한 관측치로 사용한다.
6. 사람이 많은 stride를 제공했다는 이유로 더 큰 가중치를 주지 않는다.

### 6-3. 분리

- `sub_id` 기준 **70% train / 15% validation / 15% locked test**
- 같은 사람의 여러 날짜·세션·속도를 서로 다른 split에 넣지 않는다.
- 속도구간, 연령대, 성별이 크게 치우치지 않는지 확인한다.
- 참조범위는 train에서만 만들고 validation에서 기준을 고정한 뒤 test에서 변경하지 않는다.

### 6-4. 가능한 사용

- 속도 조건부 관절각·케이던스 참조분포
- 운동학적 plausibility 검사
- 자체 영상 측정값의 외부 비교

### 6-5. 금지

- No Injury = good 금지
- Injured = bad 금지
- 진단명을 자세 편차 이름으로 사용 금지
- injury status를 quality classifier target으로 사용 금지

RGB 영상과 force가 없으므로 영상 phase detector 학습이나 직접 good/bad 정답으로 쓰지 않는다.

---

## 7. Treadmill/Overground/Outdoor 데이터: 환경·overstride 보조검증

출처: [Zenodo 16541185](https://zenodo.org/records/16541185)

### 7-1. 다운로드

1. `running_treadmill_overground_outside.zip`을 받는다.
2. 공식 기록의 크기 약 312.1MB, MD5 `d0ede3df73a04279e31e98a699bde86d`를 확인한다.
3. Zenodo의 rights/license 필드가 비어 있으므로 상용·재배포는 저자 또는 저장소에 확인하기 전까지 `LICENSE_HOLD`로 둔다.

### 7-2. 구조

```text
TM_FP/Participant_#/Speed_#/Cadence_#/Stride_#
OG_FP/Participant_#/Session_#_Stride_#
OG/Participant_#/Session_#_Straightaway_#
OUT/Participant_#/Session_#_Straightaway_#
```

- 모든 setting: pelvis·thigh·shank·foot IMU, speed
- `TM_FP`, `OG_FP`: AP/ML/vertical GRF 추가

### 7-3. 사용법

1. `TM_FP`와 `OG_FP`에서 `v_grf>20N` 상승을 IC, 하강을 TO로 만든다.
2. Thigh–shank sagittal angle로 무릎각을 계산하되 부호는 대표 trace에서 먼저 검증한다.
3. IC–TO의 peak flexion을 버티기로 만든다.
4. 해당 stride 파일이 TO–다음 IC 전체를 포함할 때만 회수 프레임을 만든다. Post-stance 일부 구간만 있으면 회수 라벨을 생성하지 않는다.
5. `OG`, `OUT`은 force 정답 없는 domain-shift test로만 두고 ground truth 세트와 섞지 않는다.
6. 권장 평가는 outer leave-one-participant-out이다. 각 fold에서 14명의 `TM_FP`로 개발하고 남은 한 명의 `OG_FP`, `OG`, `OUT`을 환경 외부시험으로 둔다.
7. speed·cadence·setting을 condition 열에 보존한다.
8. overstride, cadence, 높은 braking force 또는 환경 조건을 bad로 바꾸지 않는다.
9. 이 데이터는 RGB가 없으므로 영상 quality classifier에는 넣지 않는다.

---

## 8. BML-MoVi: 선택적 포즈 사전학습

출처: [공식 데이터와 라이선스](https://www.biomotionlab.ca/movi/)

### 8-1. 사용 전 결정

- 비상업 연구·교육이면 사용 가능
- 상용 또는 향후 상용 모델이면 서면 허가 전까지 사용 금지
- 재배포 금지

### 8-2. 허가가 있을 때만 실행

1. Dataverse DOI `10.5683/SP2/JRHDRN`에서 전체 대신 `F` capture round를 우선 받는다.
2. 고정 Grasshopper 영상과 대응 mocap을 받는다.
3. handheld iPhone 영상은 frame-level mocap 정답에 사용하지 않는다.
4. `jogging`, `running in place` 동작만 추출한다.
5. **63명 train / 14명 validation / 13명 test**처럼 participant 단위로 분리한다.
6. pose 추적 강건성·2D/3D 각도 편향 확인에만 사용한다.
7. force plate와 전문가 품질 라벨이 없으므로 4단계 접촉 정답이나 good/bad로 사용하지 않는다.

---

## 9. 자체 측면 영상의 good/deviation 라벨 행동강령

### 9-1. 분석 단위

```text
participant × trial × foot × stride × phase × metric
```

사람 전체를 good runner 또는 bad runner로 라벨링하지 않는다.

### 9-2. 원자 라벨

각 metric은 다음 중 하나로 저장한다.

- `ACCEPTABLE`
- `DEVIATION_LOW`
- `DEVIATION_HIGH`
- `UNCERTAIN`
- `UNSCORABLE`

### 9-3. 단계별 필수 metric

| 단계 | 측면 영상에서 평가할 항목 |
|---|---|
| 착지 | 발–골반 전후거리/다리길이, 착지 무릎 굴곡, 정강이–수직선 각도 |
| 버티기 | 최대 stance knee flexion, 몸통 기울기, 골반 수직이동 |
| 밀어내기 | 골반 뒤 발목거리/다리길이, hip extension |
| 회수 | 최대 swing knee flexion, heel–hip 거리/다리길이 |
| 전체 | cadence, 좌우 접촉시간·각도 차이 |

정면 영상이 없으면 pelvic drop, knee valgus 등 frontal-plane 항목을 평가하지 않는다.

### 9-4. 후보 참조범위

1. Train 참조군에서 참가자별·속도별 valid stride 중앙값을 계산한다.
2. `metric ~ speed` 조건부 분위수 또는 충분한 표본의 속도 bin별 분위수를 계산한다.
3. 거리값은 다리길이 또는 키로 정규화한다.
4. 다음 후보 구간을 저장한다.

   - q10–q90: 전형적 범위 후보
   - q05–q10, q90–q95: 회색지대
   - q05 미만, q95 초과: 편차 검토 후보

5. 3D mocap 각도 기준을 MediaPipe 2D 각도에 그대로 복사하지 않는다. BioCV 또는 자체 동기화 pilot에서 2D 편향을 보정한다.

### 9-5. good 사례 확정

다음 조건을 모두 만족해야 `GOOD_METRIC`으로 확정한다.

1. 해당 속도의 전형적 범위 안이다.
2. 독립 평가자 2명이 모두 `ACCEPTABLE`로 판정한다.
3. phase와 metric을 측정할 수 있다.
4. 영상 QC와 pose confidence를 통과한다.

### 9-6. deviation 사례 확정

다음 조건을 모두 만족해야 `DEVIATION_METRIC`으로 확정한다.

1. 해당 속도의 외곽 분위수 밖이다.
2. 평가자 2명이 동일 metric과 동일 방향의 편차에 동의한다.
3. 단순한 촬영오류나 pose 실패가 아니다.

수치와 전문가 판정이 충돌하면 `REVIEW`로 보내고 good/deviation으로 강제하지 않는다.

### 9-7. cycle 라벨

- 모든 필수 metric이 acceptable이고 HOLD가 없음 → `GOOD_CYCLE`
- 하나 이상의 확정 원자 편차가 있음 → `DEVIATION_CYCLE`
- 평가불가·전문가 불일치·수치 충돌이 있음 → `HOLD_CYCLE`

제품 화면에서는 `BAD` 대신 “어느 단계의 어느 지표가 어느 방향으로 참조범위를 벗어났는지”를 표시한다.

### 9-8. 전문가 평가

1. 먼저 50개 stride로 코드북 pilot을 실시한다.
2. 스포츠 물리치료사·러닝 생체역학 전문가 등 2명이 독립 평가한다.
3. 평가자에게 injury, 진단명, 숙련도, 기록, 모델 예측을 숨긴다.
4. 속도, 동일한 3-stride 클립, 단계 정지화면만 제공한다.
5. 원 평가를 덮어쓰지 않고 `rater1`, `rater2`, `adjudicated`를 모두 보존한다.
6. 불일치는 제3 전문가가 코드북에 따라 판정한다.
7. 원자 라벨별 raw agreement와 weighted Cohen's kappa를 보고한다.
8. 연속 각도 재측정은 ICC를 확인한다.
9. 일치도가 낮은 metric은 모델을 학습하지 말고 코드북을 먼저 수정한다.

### 9-9. HOLD 규칙

다음은 나쁜 자세가 아니라 측정 불가다.

- 필요한 관절이 프레임 밖으로 나감
- 카메라가 시상면에서 크게 벗어나거나 촬영 중 움직임
- 모션 블러·가림 때문에 접촉을 식별할 수 없음
- 필수 keypoint가 event 주변에서 연속 3프레임 이상 누락
- 초기 기준으로 critical keypoint confidence가 0.70 미만
- 30fps 영상에서 IC/TO 평가자 차이가 2프레임 초과
- 한쪽 발의 scorable stride가 5개 미만
- 속도가 참조데이터 지원범위를 벗어남
- 한쪽 발이 보이지 않는데 좌우 비대칭을 요구함
- 학습분포 밖 입력으로 판정됨

0.70, 2프레임, 5 stride는 초기 엔지니어링 기준이다. Validation에서 고정하고 Test를 본 뒤 변경하지 않는다.

---

## 10. 절대 금지할 대리 good/bad 라벨

- 건강인 = good, 부상자 = bad
- 경쟁·엘리트 러너 = good, 취미 러너 = bad
- rearfoot = bad, forefoot = good
- 케이던스 180 이상 = good
- 빠른 속도 = good, 느린 속도 = bad
- 피로 전 = good, 피로 후 = bad
- 특정 경사·몸통기울기·cadence 조작 조건 = bad
- 성별·나이·키·체형·경력·기록을 품질 정답으로 사용
- 특정 데이터셋이나 카메라를 라벨로 사용
- 낮은 pose confidence를 bad로 사용
- 모델 예측을 다시 정답으로 넣는 순환 라벨링

---

## 11. 최종 데이터 조합

| 역할 | 데이터 | 모델에 넣는 것 |
|---|---|---|
| 영상 phase 학습 | BioCV | IC, midstance, TO, recovery frame과 측면 영상 |
| 속도별 참조범위 | Fukuchi + RIC 엄격 참조군 | 관절각·거리·cadence 분포 |
| IC/TO 외부검증 | King | force event time |
| 속도변화 강건성 | Reznick | acceleration·transition 조건의 외부 test |
| 환경·IMU 검증 | Zenodo running environments | TM/OG/OUT domain 비교 |
| pose 보조학습 | BML-MoVi | 허가된 비상업 연구에서만 pose robustness |
| 최종 품질 정답 | 자체 측면 treadmill 영상 | 전문가 합의 원자 라벨 |

### 최종 실행 순서

1. 라이선스·저장공간을 확인한다.
2. BioCV 참가자 3명, Fukuchi 전체, King 전체로 파이프라인을 dry run한다.
3. participant split manifest를 확정하고 이후 바꾸지 않는다.
4. BioCV에서 phase detector를 개발한다.
5. Fukuchi와 RIC train으로 속도별 reference candidate를 만든다.
6. 자체 영상 50 stride로 전문가 코드북 pilot을 한다.
7. 전문가 합의로 good/deviation/HOLD를 확정한다.
8. King·Reznick·외부 source는 training에 섞지 않고 external test로 유지한다.
9. Validation에서 임계값을 고정한다.
10. Locked test를 한 번 평가하고 결과와 실패 사례를 보고한다.

---

## 12. 완료 판정 체크리스트

- [ ] 모든 데이터셋의 DOI·버전·라이선스·checksum이 등록되어 있다.
- [ ] 원본은 수정되지 않았다.
- [ ] 모든 split은 participant 단위다.
- [ ] phase와 quality 라벨이 분리되어 있다.
- [ ] 건강·부상·숙련·착지유형을 good/bad로 사용하지 않았다.
- [ ] 각 deviation에는 단계·metric·방향이 있다.
- [ ] 두 평가자의 원본 판정과 합의 결과가 보존되어 있다.
- [ ] HOLD 샘플을 bad로 학습하지 않았다.
- [ ] 속도·신체크기·영상시점 조건을 통제했다.
- [ ] 외부 test 데이터는 training에 들어가지 않았다.

