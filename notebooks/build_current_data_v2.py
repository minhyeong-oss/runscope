from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "RunScope_현재_보유_데이터_전체_정리_v2.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    md(
        r"""
# RunScope 현재 보유 데이터·학습·4단계·예측 전체 정리 v2

작성 기준일: **2026-11-20**

이 Notebook은 현재 저장소에서 **실제 원본 파일 또는 재현 가능한 가공 산출물이 확인된 데이터만** 다룬다. 다운로드되지 않은 후보 데이터는 데이터 목록과 성능 주장에 포함하지 않았다. 기존 내용이라는 이유로 생략하지 않고, 초기 모델부터 현재 영상 모델과 사용자 영상 추론까지 전 과정을 다시 설명한다.

핵심 구분은 다음과 같다.

- **원본 보유**: 저장소 안에 영상·센서·C3D·TRC·ZIP/RAR 원본이 있다.
- **가공 산출물 보유**: 원본은 현재 저장소에 없지만, 이전에 만든 CSV/XLSX/NPZ가 남아 있다.
- **직접 학습**: 해당 데이터가 모델 가중치 학습에 실제 사용됐다.
- **참고/검증**: 분포·속도·이벤트 정의를 확인했지만 현재 최종 모델 가중치에는 직접 넣지 않았다.
- **외부 추론**: 정답 없이 새 영상에 예측만 수행했다. 이 경우 실제 F1은 계산할 수 없다.
"""
    ),
    code(
        r"""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown

def find_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / 'experiments').exists() and (candidate / 'data').exists():
            return candidate
    raise RuntimeError('RunScope 저장소 루트를 찾지 못했습니다.')

ROOT = find_root(Path.cwd().resolve())

def load_json(relative_path: str):
    return json.loads((ROOT / relative_path).read_text(encoding='utf-8'))

def size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / 1024**3
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) / 1024**3

pd.set_option('display.max_colwidth', 100)
print('ROOT =', ROOT)
print('Notebook은 로컬 파일만 읽으며 모델을 재학습하지 않습니다.')
"""
    ),
    md(
        r"""
## 1. 결론부터: 현재 무엇으로 모델을 만들었는가

현재 RunScope에는 서로 다른 세대의 모델이 있다.

1. **초기 관절각 ML 모델**은 Reznick 가공 프레임을 사용했다. 입력이 관절각·속도·보폭 진행률이므로, 스마트폰 영상에 바로 넣는 최종 제품 모델은 아니다.
2. **현재 핵심 영상 4단계 모델**은 Twente 측면 RGB에서 얻은 포즈와 동기화된 힘판 정답을 사용한다. Boundary Ridge, TCN, Robust TCN, Hybrid가 여기에 해당한다.
3. **Landing 최초 접지 전용 모델**도 Twente의 영상 포즈와 힘판 접지 시각으로 학습했다. LAAS, Zenodo 보행 접지, KTH 러닝은 보조학습·실험용이며 힘판 기반 최종 러닝 정답을 대체하지 않는다.
4. **test2·test3와 여러 공개 측면 영상**은 학습 데이터가 아니라 동결 모델의 외부 추론 사례다.

즉, 현재 실제 사용자 영상 예측의 중심은 **Twente 기반 영상 모델**이며, 나머지는 초기 연구·보조학습·분포 확인·외부 테스트 역할이다.
"""
    ),
    md(
        r"""
## 2. 현재 저장소 데이터 전체 목록

아래 표는 로컬에서 확인되는 데이터만 표시한다. `가공표만`은 원본을 다시 읽을 수 있다는 뜻이 아니라, 당시 생성된 표와 모델 입력 NPZ가 남아 있다는 뜻이다.
"""
    ),
    code(
        r"""
inventory = pd.DataFrame([
    ['3', 'Fukuchi RBDS', '가공표만', '3D 마커+힘판 러닝에서 만든 속도·이벤트·관절 지표 표', '초기 연구의 고속 러닝 기준/외부 참고', 'outputs/RunScope_Fukuchi_processed.xlsx'],
    ['4', 'King event timing', '가공표만', 'Initial Contact/Toe-off 이벤트 검출 시간 자료', '이벤트 검출 오차·속도 범위 참고', 'outputs/RunScope_King_event_timing_processed.xlsx'],
    ['5', 'Reznick continuous locomotion', '가공표+모델 입력 NPZ', '연속 속도 변화 보행/달리기의 관절각과 힘판 기반 단계', '초기 관절각 ML 모델의 직접 학습', 'model_v1/data/runscope_phase_frames_v1.npz'],
    ['7', 'Baker running environments', '가공표만', '트레드밀·지상·실외 러닝 조건의 타이밍/역학 요약', '환경 차이 외부 참고', 'outputs/RunScope_Baker_environment_processed.xlsx'],
    ['핵심', 'Twente RGB + sensor', '원본 보유', '측면 RGB, 마커/센서, 힘판이 함께 있는 트레드밀 러닝', '현재 영상 ML·DL·Hybrid와 Landing 정답', 'data/twente_rgb + data/twente_sensor'],
    ['보조', 'LAAS Parkour', '원본 보유', '파쿠르 착지 영상/C3D/힘판', 'Landing onset 보조 사전학습', 'data/landing_aux_v1'],
    ['보조', 'Zenodo 19720803', 'ZIP 원본 보유', '측면/정면 markerless CSV와 120 Hz TRC; 걷기·스쿼트 등', '영상 접지 보조학습; 러닝 힘판 정답 아님', 'data/landing_video_new_v1/zenodo_19720803'],
    ['보조', 'KTH Human Actions', '원본 영상 보유', '25 fps, 160×120 사람 running/jogging 영상', '러닝 영상 도메인 적응과 pseudo-label gate', 'data/landing_video_kth_v1'],
    ['외부', '측면 러닝 공개 영상', '원본 영상 보유', 'Vimeo/Quintic/biomechanics lab 측면 영상', '정답 없는 외부 추론·화질/속도 스트레스 테스트', 'test_videos'],
    ['외부', '사용자 test2·test3', '가공 결과 보유', '사용자가 촬영한 약 30 fps 러닝 영상', '재학습 금지 외부 추론; 실제 F1 없음', 'case_studies/test2_test3_landing_one_frame_four_stage_20261115'],
], columns=['번호/구분','데이터','로컬 상태','무슨 데이터인가','RunScope에서 실제 역할','확인 경로'])
inventory['경로 존재'] = inventory['확인 경로'].map(lambda p: (ROOT / p.split(' + ')[0]).exists())
display(inventory)
"""
    ),
    code(
        r"""
storage = pd.DataFrame([
    ['Twente sensor', size_gb(ROOT/'data/twente_sensor'), len(list((ROOT/'data/twente_sensor').glob('Subj*/Subj*.rar')))],
    ['Twente RGB', size_gb(ROOT/'data/twente_rgb'), len(list((ROOT/'data/twente_rgb').rglob('*.rar')))],
    ['KTH running/jogging', size_gb(ROOT/'data/landing_video_kth_v1'), len(list((ROOT/'data/landing_video_kth_v1/extracted').glob('*.avi')))],
    ['LAAS Parkour', size_gb(ROOT/'data/landing_aux_v1'), len(list((ROOT/'data/landing_aux_v1/extracted/laas/c3d').glob('*.c3d')))],
    ['Zenodo 19720803', size_gb(ROOT/'data/landing_video_new_v1'), len(list((ROOT/'data/landing_video_new_v1/zenodo_19720803').glob('*.zip')))],
    ['Local external test videos', size_gb(ROOT/'test_videos'), len(list((ROOT/'test_videos').rglob('*.mp4'))) + len(list((ROOT/'test_videos').rglob('*.avi')))],
], columns=['데이터 폴더','용량(GB)','대표 원본 파일 수'])
storage['용량(GB)'] = storage['용량(GB)'].round(3)
display(storage)
"""
    ),
    md(
        r"""
## 3. 데이터 3·4·5·7은 각각 무엇인가

### 3번 — Fukuchi RBDS

- 여러 러너의 트레드밀 달리기를 2.5, 3.5, 4.5 m/s 조건에서 측정한 3D 생체역학 자료다.
- RunScope에는 당시 만든 subject/condition/event/관절지표 CSV와 XLSX가 남아 있다.
- **현재 영상 모델을 직접 학습시키지는 않았다.** RGB 측면 영상이 아니라 마커·힘판 기반이기 때문이다.
- 현재 역할은 고속 달리기에서 단계와 관절 분포가 어떻게 달라지는지 확인하는 외부 기준이다.

### 4번 — King event timing

- 러닝의 Initial Contact와 Toe-off 검출 시각을 비교하는 이벤트 타이밍 자료다.
- RunScope에서는 접지·이륙 이벤트 검출 오차와 속도 범위를 확인하는 데 사용했다.
- 네 단계 전체를 프레임 영상에서 학습시키는 데이터는 아니며, 특히 회복 구간의 영상 포즈 정답을 제공하지 않는다.

### 5번 — Reznick continuous locomotion

- 속도가 계속 바뀌는 보행·달리기에서 하지 관절각과 힘판 이벤트를 제공한다.
- 초기 v0.1 모델은 이 가공 데이터의 100 Hz 관절각 프레임으로 직접 학습했다.
- 이 모델은 관절각 입력에서 높은 F1을 냈지만, **원본 사용자 RGB 영상을 곧바로 처리하는 현재 영상 모델과는 별개**다.

### 7번 — Baker running environments

- 트레드밀, 지상, 실외 등 서로 다른 환경에서 러닝 역학과 이벤트를 비교하는 자료다.
- RunScope에서는 환경 차이와 속도 범위를 점검하는 외부 참고로 사용했다.
- 현재 Hybrid 가중치 학습에는 직접 사용하지 않았다.
"""
    ),
    code(
        r"""
legacy_roles = pd.read_csv(ROOT/'model_v1/reports/dataset_roles_3457.csv')
legacy_roles = legacy_roles.rename(columns={
    'dataset_number':'번호', 'dataset':'데이터', 'role':'당시 역할', 'subjects':'대상 수',
    'events':'이벤트 수', 'speed_min_m_s':'최저 속도(m/s)', 'speed_max_m_s':'최고 속도(m/s)',
    'native_phase23_ground_truth':'2·3단계 원정답', 'note':'주의사항'
})
display(legacy_roles)
"""
    ),
    md(
        r"""
## 4. 초기 Reznick 관절각 ML 모델

초기 모델은 완성된 한 보폭의 각 프레임을 네 단계로 분류했다.

- 학습: AB01, AB02, AB03, AB05, AB06, AB09 — 1,480 strides
- 검증: AB07, AB08 — 484 strides
- 테스트: AB04, AB10 — 353 strides
- 입력 14개: 속도, cycle fraction, hip/knee/ankle/pelvis 각도, 각속도, 각가속도
- 모델: HistGradientBoosting 계열
- 장점: 정제된 관절각·힘판 단계에서 높은 성능
- 한계: 보폭 종료와 cycle fraction을 이미 알아야 하며 RGB 영상 포즈 오차가 없다. 따라서 이 점수를 현재 스마트폰 영상 성능이라고 말하면 안 된다.
"""
    ),
    code(
        r"""
v01 = load_json('model_v1/reports/metrics.json')
v01_rows = []
for split_name, info in v01['split_counts'].items():
    v01_rows.append([split_name, ', '.join(info['subjects']), info['events'], info['frames']])
display(pd.DataFrame(v01_rows, columns=['분할','참가자','보폭 수','프레임 수']))
display(pd.DataFrame([
    ['초기 ML', v01['test_ml_frame_metrics']['macro_f1'], v01['test_ml_frame_metrics']['accuracy']],
    ['규칙 baseline', v01['test_baseline_frame_metrics']['macro_f1'], v01['test_baseline_frame_metrics']['accuracy']],
], columns=['방법','테스트 Macro F1','테스트 Accuracy']).round(4))
"""
    ),
    md(
        r"""
## 5. 현재 핵심 데이터 — Twente RGB + 힘판/센서

Twente는 현재 RunScope 영상 파이프라인의 핵심이다.

- 측면 RGB에서 MediaPipe 또는 YOLO 포즈를 추출한다.
- 같은 trial의 힘판/센서에서 Initial Contact, AP force zero crossing, Toe-off를 계산한다.
- 영상과 센서를 시간 정렬한 뒤 영상 보폭과 힘판 보폭을 연결한다.
- 참가자 단위로 개발 7명과 역사적 잠금 테스트 2명을 분리했다.
- 개발: Subj05, 06, 07, 08, 09, 10, 12
- 역사적 잠금 테스트: Subj04, 11

동일 참가자의 다른 보폭이 train과 test에 섞이지 않도록 **subject-disjoint split**을 사용했다. Subj04·11 결과를 본 뒤 해당 두 사람으로 모델을 재학습하거나 threshold를 조정하면 안 된다.
"""
    ),
    code(
        r"""
split = load_json('data/twente_sensor/SPLIT_LOCK_v1.json')
manifest = pd.read_csv(ROOT/'data/twente_sensor/DOWNLOAD_MANIFEST_v1.csv')
display(manifest[['subject','file','size_bytes','md5','split']])
display(pd.DataFrame([
    ['development', ', '.join(split['development_subjects']), 7],
    ['historical locked test', ', '.join(split['test_subjects']), 2],
], columns=['역할','참가자','명수']))
"""
    ),
    md(
        r"""
## 6. 힘판에서 만든 4단계 정답

한 발의 Initial Contact부터 다음 같은 발의 Initial Contact까지를 한 보폭으로 본다.

1. **Landing / 착지**: 수직 지면반력(VGRF)이 20 N을 처음 넘은 Initial Contact부터 30 ms
2. **Braking / 제동**: Landing 종료부터 전후방 지면반력(AP force)이 0을 통과할 때까지
3. **Propulsion / 추진**: AP force 0-crossing부터 Toe-off까지
4. **Recovery / 회복**: Toe-off부터 다음 같은 발 Initial Contact까지

Landing의 30 ms는 실제 생체역학적 접지가 30 ms 동안만 존재한다는 뜻이 아니라, 순간 접지를 프레임 분류용 짧은 구간으로 만든 운영 정의다. 최초 접지 시각 자체는 별도 Landing event 모델로 예측한다.
"""
    ),
    code(
        r"""
stage_definition = pd.DataFrame([
    [1, 'Landing', 'IC ~ IC+30 ms', 'VGRF > 20 N 최초 시점', '순간 이벤트와 짧은 표시 구간'],
    [2, 'Braking', 'IC+30 ms ~ AP zero crossing', '전후방 힘의 감속 구간', '프레임 구간'],
    [3, 'Propulsion', 'AP zero crossing ~ Toe-off', '전후방 힘의 추진 구간', '프레임 구간'],
    [4, 'Recovery', 'Toe-off ~ next same-foot IC', '비접촉 회복 구간', '프레임 구간'],
], columns=['단계','이름','시간 범위','힘판 기준','평가 형태'])
display(stage_definition)
"""
    ),
    md(
        r"""
## 7. 영상이 64×26 입력으로 바뀌는 과정

1. 측면 영상을 프레임별로 읽는다.
2. 사람 영역을 추적하고 MediaPipe/YOLO Pose로 관절점을 얻는다.
3. 얼굴 방향과 발 궤적으로 진행 방향·좌우 발을 결정한다.
4. 뒤꿈치/발끝/발목의 주기와 후보 peak로 보폭 후보를 만든다.
5. 골반 중심과 몸통 크기로 좌표를 정규화한다.
6. 각 보폭을 0.48초 문맥 또는 한 보폭 범위에서 **64 sample**로 resampling한다.
7. 총 **26개 feature**를 모델에 넣는다.

26개 feature는 tracked foot 10개 좌표, opposite foot 10개 좌표, 양발 visibility 4개, trunk x/y 2개다. 모델 입력에는 원본 사람 얼굴이나 RGB 픽셀을 직접 넣지 않고 포즈 시계열을 넣는다.
"""
    ),
    code(
        r"""
bundle = np.load(ROOT/'experiments/temporal_tcn_v1/artifacts/development_sequences_64.npz')
landing_bundle = np.load(ROOT/'experiments/landing_event_v3/artifacts/landing_event_development_v3.npz')
print('4단계 TCN 입력 X shape:', bundle['x'].shape)
print('4단계 정답 y shape:', bundle['y'].shape)
print('Landing event 입력 X shape:', landing_bundle['x'].shape)
print('의미: (보폭 수, 64개 시간 sample, 26개 feature)')
"""
    ),
    md(
        r"""
## 8. 현재 4단계 모델: ML, DL, Robust DL, Hybrid

### 8.1 Boundary Ridge — 머신러닝

보폭 요약 특징으로 Landing/Braking/Propulsion/Recovery 경계 위치를 회귀한다. 선형 Ridge 계열이라 빠르고 해석이 쉽지만, 미세한 시간 패턴 표현은 제한된다.

### 8.2 Temporal TCN — 딥러닝

64×26 시계열을 받아 각 sample의 4단계 확률을 낸다. 4개의 dilation residual block, 48 channel을 사용하고, Viterbi decoder로 단계 순서가 `4→1→2→3→4`를 따르도록 한다.

### 8.3 Robust TCN

발 landmark jitter, visibility 저하, 가림, frame loss를 합성해 TCN을 다시 학습했다. 깨끗한 개발 성능을 거의 유지하면서 손상 입력 성능을 높이는 것이 목적이다.

### 8.4 Hybrid

Ridge와 TCN의 단계별 확률을 섞는다. Landing은 TCN을 더 신뢰하고 나머지는 두 모델을 혼합하는 구성이 선택됐다. 개발 참가자 LOSO 내부에서 선택했기 때문에 새 untouched test 성능으로 해석하면 안 된다.
"""
    ),
    code(
        r"""
ridge = load_json('experiments/boundary_regression_v1/reports/MODEL_MANIFEST.json')
tcn = load_json('experiments/temporal_tcn_v1/reports/MODEL_MANIFEST.json')
robust = load_json('experiments/temporal_tcn_robust_v2/reports/MODEL_MANIFEST.json')
hybrid = load_json('experiments/hybrid_v1/reports/MODEL_MANIFEST.json')

model_table = pd.DataFrame([
    ['Boundary Ridge', 'ML 경계 회귀', ridge['selected_loso_macro_f1_mean'], ridge['landing_f1_selected'], 'Twente 개발 7명 LOSO'],
    ['Temporal TCN', 'DL frame 분류', tcn['development_loso']['macro_f1_mean'], tcn['development_loso']['per_stage_f1_mean']['landing'], 'Twente 개발 7명 LOSO'],
    ['Robust TCN', 'DL+손상 증강', robust['development_loso_macro_f1_means']['robust_clean_macro_f1'], np.nan, '깨끗한 개발 입력'],
    ['Robust TCN', 'DL+손상 증강', robust['development_loso_macro_f1_means']['robust_corrupted_macro_f1'], np.nan, '합성 손상 개발 입력'],
    ['Hybrid', 'Ridge+TCN', hybrid['meta_loso_macro_f1_mean'], hybrid['meta_loso_per_stage_f1_mean']['landing'], 'nested meta-LOSO'],
], columns=['모델','종류','Macro F1','Landing 구간 F1','평가 범위'])
display(model_table.round(4))
"""
    ),
    code(
        r"""
hybrid_stage = pd.DataFrame([
    ['Landing', hybrid['meta_loso_per_stage_f1_mean']['landing']],
    ['Braking', hybrid['meta_loso_per_stage_f1_mean']['braking']],
    ['Propulsion', hybrid['meta_loso_per_stage_f1_mean']['propulsion']],
    ['Recovery', hybrid['meta_loso_per_stage_f1_mean']['recovery']],
], columns=['단계','개발 nested meta-LOSO 평균 F1'])
display(hybrid_stage.round(4))
"""
    ),
    md(
        r"""
## 9. Landing 최초 접지 모델과 보조 데이터

Landing은 다른 단계보다 짧고 30 fps에서 한 프레임이 약 33 ms라 가장 어렵다. 그래서 네 단계 구간 분류와 별도로 최초 접지 시각을 예측한다.

### 9.1 LAAS Parkour

- 원본 파쿠르 착지 C3D/영상/힘판을 보유한다.
- 43 trial에서 91 sequence(착지 49, 음성 42)를 만들었다.
- 파쿠르 착지는 러닝 접지와 분포가 다르므로 보조 사전학습일 뿐 최종 러닝 평가가 아니다.

### 9.2 Zenodo 19720803

- 4개 ZIP에 참가자 정보, 120 Hz marker-based TRC, front/side markerless CSV, 코드가 있다.
- HighKnees, JumpingJacks, Lunges, Squat, Walk 2/5/8 km/h가 중심이다.
- RunScope는 측면 30 fps 포즈와 120 Hz heel/toe marker를 맞춰 **시각적 접지 onset**을 만들었다.
- force plate 정답이 아니며 빠른 보행 접지에 가깝다. 러닝 힘판 F1로 부르면 안 된다.

### 9.3 KTH Human Actions

- 25 fps, 160×120 running 영상으로 다양한 배경의 영상 도메인을 보충했다.
- 힘판·수동 접지 정답이 없어서 동결 teacher와 ankle extremum의 합의로 pseudo-label을 만들었다.
- KTH 점수는 pseudo-label agreement이며 실제 힘판 F1이 아니다.

### 9.4 Twente Landing event v3

- 최종 접지 모델은 Twente 개발 7명, 460 matched stride, 64×26 포즈를 사용한다.
- Ridge와 TCN 후보를 개발 LOSO로 비교하고 `ridge_alpha1000`을 동결했다.
- test2·test3와 Subj04·11은 학습에 넣지 않았다.
"""
    ),
    code(
        r"""
laas = load_json('experiments/landing_aux_v2/reports/MODEL_MANIFEST.json')
visual = load_json('experiments/landing_visual_contact_v2/reports/MODEL_MANIFEST.json')
kth = load_json('experiments/landing_kth_adaptation_v1/reports/MODEL_MANIFEST.json')
kth_gate = load_json('experiments/landing_kth_event_gate_v1/reports/MODEL_MANIFEST.json')
landing = load_json('experiments/landing_event_v3/reports/HISTORICAL_TEST_REPORT.json')

landing_sources = pd.DataFrame([
    ['LAAS v2', '파쿠르 C3D+힘판', '보조 onset 사전학습', laas['mean_subject_loso_metrics']['landing_f1'], 'LAAS 내부 Landing frame F1'],
    ['Zenodo visual-contact v2', '측면 포즈+heel/toe TRC', '시각 접지 보조모델', visual['development_oof_metrics']['within_1_frames']['event_f1'], '개발 OOF ±1 frame; force 아님'],
    ['KTH adapted TCN', '저해상도 running 영상', '영상 도메인 적응', kth['validation_pseudo_label_agreement']['within_1_frames']['pseudo_label_agreement_f1'], 'pseudo-label agreement'],
    ['KTH event gate', 'KTH candidate event', '거짓 접지 후보 제거', kth_gate['validation_pseudo_label_agreement']['pseudo_label_agreement_f1'], 'pseudo-label agreement'],
    ['Twente event v3', '측면 포즈+힘판', '현재 힘판 기반 접지 모델', landing['development_selected_metrics']['event_f1_30ms'], '예측 연결 보폭의 개발 ±30 ms 조건부 값'],
], columns=['실험','데이터 정답','역할','보고 점수','점수의 정확한 의미'])
display(landing_sources.round(4))
"""
    ),
    md(
        r"""
## 10. Landing 0.633과 end-to-end 0.457은 왜 다른가

기존 0.633은 **모델 예측과 힘판 이벤트가 이미 연결된 보폭만** 분모로 한 조건부 정확도다. 전체 힘판 접지 이벤트에는 포즈 실패, 좌우 발 교환, 낮은 정렬 신뢰도, 보폭 후보 누락도 포함돼야 한다.

최신 감사에서는 전체 786개 힘판 접지 이벤트 중:

- 568개에 예측이 연결됨 — coverage 0.723
- 359개가 ±30 ms 안에 들어옴 — end-to-end timing success 0.457
- 조건부 정확도는 359/568 = 0.632

따라서 현재 실제 병목은 모델 오차만이 아니라 **정렬과 보폭 후보 연결**도 포함한다. 0.457은 전체 접지 기준 성공률/recall 성격이며, unmatched video candidate를 FP로 모두 세지 않았으므로 엄밀한 이벤트 F1이라고 부르면 안 된다.
"""
    ),
    code(
        r"""
audit = load_json('experiments/landing_failure_audit_v1/reports/AUDIT_SUMMARY.json')['summary']
audit_rows = []
for name, label in [('development_oof','개발 OOF'), ('historical_reference','역사적 참조'), ('all','전체')]:
    x = audit[name]
    audit_rows.append([
        label, x['eligible_force_events'], x['predicted_events'],
        x['end_to_end_prediction_coverage'], x['predictions_within_30ms'],
        x['end_to_end_timing_success_rate'], x['conditional_30ms_accuracy_given_prediction']
    ])
display(pd.DataFrame(audit_rows, columns=[
    '범위','전체 힘판 접지','예측 연결','coverage','±30ms 성공','end-to-end 성공률','연결된 예측 조건부 정확도'
]).round(4))
"""
    ),
    code(
        r"""
causes = audit['all']['primary_cause_counts']
cause_df = pd.DataFrame({'원인': list(causes.keys()), '건수': list(causes.values())})
cause_df['비율'] = cause_df['건수'] / audit['all']['eligible_force_events']
display(cause_df.assign(비율=cause_df['비율'].map(lambda x: f'{x:.1%}')))

colors = ['#9aa0a6','#e67e22','#f1c40f','#8e44ad','#e74c3c','#2ecc71']
ax = cause_df.set_index('원인')['건수'].plot(kind='bar', color=colors, figsize=(9,4), title='Landing end-to-end 실패 예산 (786 force events)')
ax.set_ylabel('events')
ax.set_xlabel('')
plt.xticks(rotation=25, ha='right')
plt.tight_layout()
plt.show()
"""
    ),
    md(
        r"""
## 11. 잠금 테스트와 성능 숫자를 읽는 법

서로 다른 모델·정답·분모의 점수를 한 줄로 평균내면 안 된다.

- **초기 Reznick ML 0.959**: 정제된 관절각 프레임 테스트. 영상 모델 성능이 아니다.
- **Twente frozen v3 0.760**: Subj04·11의 4단계 프레임 Macro F1. 과거 센서/영상 경계 모델 계열의 잠금 결과다.
- **현재 개발 Hybrid 0.725**: Twente 개발 7명 nested meta-LOSO. 새 untouched test가 아니다.
- **Landing event 0.633**: 연결된 접지 예측의 ±30 ms 조건부 값.
- **Landing end-to-end 0.457**: 전체 힘판 접지 분모의 성공률. 엄밀한 F1은 아니다.
- **자세 GOOD/IMPROVE**: 전문가 정답 라벨이 없으므로 F1이 없다.
"""
    ),
    code(
        r"""
locked = load_json('video_v1/test_outputs/twente_locked_test/final_v3/LOCKED_TEST_REPORT.json')
locked_stage = locked['overall_metrics']['per_stage']
score_summary = pd.DataFrame([
    ['초기 Reznick 관절각 ML', v01['test_ml_frame_metrics']['macro_f1'], '독립 subject test', '관절각 frame Macro F1'],
    ['Twente frozen v3', locked['overall_metrics']['macro_f1'], 'Subj04·11 locked', '4단계 frame Macro F1'],
    ['현재 Boundary Ridge', ridge['selected_loso_macro_f1_mean'], '개발 7명 LOSO', '4단계 frame Macro F1'],
    ['현재 Temporal TCN', tcn['development_loso']['macro_f1_mean'], '개발 7명 LOSO', '4단계 frame Macro F1'],
    ['현재 Hybrid', hybrid['meta_loso_macro_f1_mean'], '개발 nested meta-LOSO', '4단계 frame Macro F1'],
    ['Landing event v3', landing['overall_metrics']['event_f1_30ms'], '역사적 참조, 연결 109건', '±30 ms 조건부 event 값'],
    ['Landing end-to-end audit', audit['all']['end_to_end_timing_success_rate'], '전체 force event 786건', '전체 분모 성공률; true F1 아님'],
], columns=['모델/평가','점수','분할','정확한 의미'])
display(score_summary.round(4))
"""
    ),
    code(
        r"""
locked_table = pd.DataFrame([
    ['Landing', locked_stage['landing']['f1-score']],
    ['Braking', locked_stage['braking']['f1-score']],
    ['Propulsion', locked_stage['propulsion']['f1-score']],
    ['Recovery', locked_stage['recovery']['f1-score']],
    ['Macro', locked['overall_metrics']['macro_f1']],
], columns=['단계','Twente frozen v3 Subj04·11 F1'])
display(locked_table.round(4))
"""
    ),
    md(
        r"""
## 12. 새 사용자 영상의 실제 예측 과정

사용자 영상에는 힘판이 없어도 **예측은 가능**하다. 힘판은 학습 중 정답을 만들 때 사용했고, 배포 시에는 영상 포즈만 모델에 넣는다.

```text
새 측면 영상
  → 사람 ROI 추적
  → 프레임별 포즈 추출
  → 좌/우 발 궤적 정리 및 보폭 후보 생성
  → 각 보폭을 64×26으로 변환
  → Ridge + TCN + Hybrid로 4단계 확률 예측
  → Landing event v3로 최초 접지 프레임 보정
  → Landing / Braking / Propulsion / Recovery 대표 장면 출력
  → 신뢰도 gate 통과 시 자세 규칙 평가
```

힘판이 없는 새 영상에서도 모델은 과거 힘판 정답으로 배운 패턴을 이용해 출력한다. 다만 새 영상의 실제 정답이 없으므로, 그 영상 자체의 F1은 알 수 없다.
"""
    ),
    md(
        r"""
## 13. test2·test3 결과와 F1 제한

test2와 test3은 학습에 사용하지 않고 동결 모델로만 예측했다.

- test2: 약 30.09 fps, 1,007 frame, 89 detected strides
- test3: 약 30.11 fps, 1,020 frame, 91 detected strides
- Landing 장면은 중심 프레임과 ±1 native frame 불확실성 범위를 함께 표시한다.
- Braking, Propulsion, Recovery는 Hybrid 구간의 대표 프레임을 표시한다.
- 힘판이나 독립 수동 라벨이 없으므로 `observed F1 = None`이다.
- 품질 특징으로 계산한 expected F1은 예상치이지 측정 F1이 아니다.
"""
    ),
    code(
        r"""
external = load_json('case_studies/test2_test3_landing_one_frame_four_stage_20261115/reports/TEST2_TEST3_PREDICTION_REPORT.json')
expected = load_json('case_studies/test2_test3_landing_one_frame_four_stage_20261115/reports/EXPECTED_F1_SUMMARY.json')
external_rows = []
for name, info in external['videos'].items():
    external_rows.append([
        name, info['fps'], info['frame_count'], info['detected_strides'], info['representative_stride'],
        info['f1'], expected[name]['predicted_expected_macro_f1'], expected[name]['empirical_90_percent_range']
    ])
display(pd.DataFrame(external_rows, columns=[
    '영상','fps','frame 수','검출 보폭','대표 보폭','실측 F1','예상 Macro F1','경험적 90% 범위'
]).round(4))
"""
    ),
    code(
        r"""
for name in ['test2','test3']:
    board = ROOT / f'case_studies/test2_test3_landing_one_frame_four_stage_20261115/reports/{name}/{name}_four_stage_prediction_board.png'
    if board.exists():
        display(Markdown(f'### {name} 대표 4단계 출력'))
        display(Image(filename=str(board), width=1100))
"""
    ),
    md(
        r"""
## 14. 자세 GOOD / IMPROVE / UNKNOWN은 4단계 F1과 별개

현재 자세평가는 학습된 Good/Bad 분류기가 아니라 문헌과 보수적 제품 규칙을 사용한 **스크리닝**이다.

- **GOOD(초록)**: 반복 보폭에서 선택한 규칙을 충족
- **IMPROVE(빨강)**: 반복 보폭에서 규칙을 벗어나 개선 권장
- **UNKNOWN(회색)**: 근거, 시점, 관절 신뢰도 중 하나가 부족해 판정하지 않음

현재 규칙:

1. Landing: 지지 다리 정강이 수직 기울기 중앙값 ≤ 5°이고, 보폭의 80% 이상이 ≤ 8°이면 GOOD
2. Braking: 최소 5보폭에서 최대 무릎 굽힘 중앙값 ≥ 40°이면 GOOD, 미만이면 IMPROVE
3. Propulsion: 고관절 신전 대리값은 표시하지만 검증된 개인·속도별 절단값이 없어 UNKNOWN
4. Recovery: 측면 2D에서 검증된 v1 규칙을 선택하지 않아 UNKNOWN

공통 gate는 최소 5보폭과 관련 관절 중앙 confidence ≥ 0.50이다. 이 규칙에는 전문가 Good/Bad 정답이 없으므로 자세 F1을 붙이지 않는다. 측면 영상으로 무릎 외반, 골반 하강, 발뒤꿈치 외번을 평가하지 않는다.
"""
    ),
    code(
        r"""
form_rules = pd.DataFrame([
    ['Landing', '정강이 절대 수직 기울기', '중앙값 ≤5° AND 80% 이상 ≤8°', 'GOOD / IMPROVE'],
    ['Braking', '보폭별 최대 무릎 굽힘', '최소 5보폭 중앙값 ≥40°', 'GOOD / IMPROVE'],
    ['Propulsion', '고관절 신전 대리값', '검증 절단값 없음', 'UNKNOWN'],
    ['Recovery', '무릎 굽힘 참고값', '검증된 측면 2D 규칙 미선정', 'UNKNOWN'],
], columns=['단계','측정값','현재 규칙','출력'])
display(form_rules)

feedback_board = ROOT/'experiments/running_form_feedback_v1/reports/running_form_feedback_board.png'
if feedback_board.exists():
    display(Image(filename=str(feedback_board), width=1100))
"""
    ),
    md(
        r"""
## 15. Train / validation / test를 RunScope에서 어떻게 지켰는가

### 초기 Reznick 모델

- train 6명, validation 2명, test 2명
- test는 하이퍼파라미터 선택에 사용하지 않음

### 현재 Twente 영상 모델

- 개발 7명에서 subject-disjoint LOSO로 모델 선택
- Subj04·11은 동결 뒤 역사적 잠금 평가
- 현재는 이미 결과를 확인했으므로 Subj04·11을 다시 모델 개선에 사용하지 않음

### Zenodo visual contact

- 개발 10명, 과거 locked test 2명
- v2는 과거 test를 다시 성능 주장에 사용하지 않고 개발 OOF만 보고

### KTH

- train/validation/untouched test 참가자를 파일명 기준으로 분리
- 현재 보고된 값은 validation pseudo-label agreement
- official KTH test는 독립 힘판 정답이 아니므로 사용해도 true biomechanical F1은 되지 않음

### test2·test3

- inference only
- 재학습·threshold 조정 금지
- 독립 접지 라벨 전에는 실제 F1 없음
"""
    ),
    code(
        r"""
split_summary = pd.DataFrame([
    ['Reznick v0.1', '6명 / 1,480 strides', '2명 / 484', '2명 / 353', '관절각 frame'],
    ['Twente current video', '개발 7명 내 LOSO', 'LOSO held-out subject', 'Subj04·11 역사적 잠금', 'RGB pose + force labels'],
    ['Zenodo visual contact', '8명', '2명', '과거 locked 2명', 'kinematic contact'],
    ['KTH adaptation', '8 ID 그룹', '8 ID 그룹', '9 ID 그룹 untouched', 'pseudo-label'],
    ['test2·test3', '사용 안 함', '사용 안 함', '외부 추론만', '정답 없음'],
], columns=['파이프라인','train','validation/development','test/holdout','정답 종류'])
display(split_summary)
"""
    ),
    md(
        r"""
## 16. 현재 성능의 정직한 평가

### 잘된 점

- 사람 단위 분리와 모델 동결 규칙을 사용했다.
- 4단계 전체 중 Braking, Propulsion, Recovery는 Landing보다 안정적이다.
- Robust TCN은 합성 손상 입력 성능을 크게 개선하면서 clean 성능을 유지했다.
- 새 사용자 영상에서 힘판 없이 4단계와 대표 장면을 출력할 수 있다.
- 자세 출력을 단계 인식과 분리하고, 근거가 부족한 항목은 UNKNOWN으로 남겼다.

### 아직 부족한 점

- 현재 핵심 4단계 영상 학습은 Twente 개발 7명·460 matched stride로 작다.
- Landing은 30 fps에서 한 프레임이 약 33 ms라 시간 해상도 한계가 크다.
- 연결된 예측만 보면 ±30 ms가 약 0.633이지만 전체 힘판 접지 기준 성공률은 약 0.457이다.
- 실패는 모델 오차뿐 아니라 정렬 신뢰도와 보폭 누락에도 있다.
- test2·test3에는 독립 정답이 없어 실측 F1이 없다.
- 자세 Good/Improve는 전문가 라벨 검증이 끝난 분류기가 아니다.

### 현재 우선순위

1. low alignment trial과 non-low-alignment STRIDE_MISS를 분리해 파이프라인 coverage를 올린다.
2. unmatched video candidate까지 포함한 one-to-one event matching으로 진짜 precision/recall/F1을 계산한다.
3. 새 사용자 영상은 60 또는 120 fps 측면 촬영 후 독립 수동 접지 라벨을 만든다.
4. 모델 개선은 개발 OOF에서만 하고, test 영상은 재학습에 넣지 않는다.
5. 자세 규칙은 전문가 라벨 데이터가 생길 때까지 스크리닝으로만 표시한다.
"""
    ),
    md(
        r"""
## 17. 전체 학습·추론 의사코드

```python
# TRAIN — Twente development subjects only
for subject in development_subjects:
    pose = extract_pose(side_rgb_video)
    video_candidates = detect_stride_candidates(pose)
    force_events = extract_force_events(force_plate, threshold_n=20)
    synchronized = align_video_and_sensor(pose, marker_or_sensor)
    matched_strides = match(video_candidates, force_events, synchronized)
    X = resample_pose(matched_strides, length=64, features=26)
    y_stage = build_four_stage_labels(force_events)
    y_landing = build_initial_contact_target(force_events)

boundary_ridge = train_boundary_regressor(X, y_stage)
tcn = train_temporal_tcn(X, y_stage)
robust_tcn = train_with_pose_corruption(X, y_stage)
hybrid = select_stagewise_blend_from_development_oof(boundary_ridge, tcn)
landing_event = select_and_freeze_landing_model(X, y_landing)

# INFERENCE — new side-view video, no force plate
pose = extract_pose(new_video)
strides = detect_stride_candidates(pose)
X_new = resample_pose(strides, length=64, features=26)
stage_prob = hybrid.predict_proba(X_new)
landing_frame = landing_event.predict(X_new)
four_scenes = render_representative_frames(stage_prob, landing_frame)
form_feedback = screen_form_if_quality_gate_passes(pose, four_scenes)
```
"""
    ),
    md(
        r"""
## 18. 최종 요약

- 초기 3·4·5·7 데이터는 모두 역할이 달랐고, 현재 직접 남아 있는 것은 주로 가공표와 Reznick 모델 입력이다.
- 현재 영상 4단계 모델의 핵심 직접 학습 데이터는 **Twente 개발 7명·460 matched stride**다.
- 각 영상 보폭은 **64×26 포즈 시계열**로 바뀐다.
- ML Boundary Ridge, DL TCN, Robust TCN, Hybrid를 각각 별도 보존했다.
- 현재 Hybrid 개발 nested meta-LOSO Macro F1은 약 **0.725**다.
- Twente frozen v3의 Subj04·11 4단계 Macro F1은 약 **0.760**이지만 현재 Hybrid와 동일 모델이 아니다.
- Landing의 조건부 ±30 ms 값은 약 **0.633**, 전체 힘판 접지 분모 end-to-end 성공률은 약 **0.457**다.
- LAAS, Zenodo, KTH는 Landing 보조학습·영상 적응용이며 각 점수를 힘판 러닝 F1로 해석하지 않는다.
- test2·test3는 4단계 출력이 가능하지만 독립 정답이 없어 실측 F1은 없다.
- 자세 평가는 GOOD/IMPROVE/UNKNOWN 규칙 기반 스크리닝이며 4단계 인식 F1과 별개의 문제다.
"""
    ),
]


nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3",
    },
}

OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(OUT)
