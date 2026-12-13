# RunScope 영상 기술 평가

- 분석 영상: `test_videos/biomechanic_lab/biomechanic_15kmh_side_retimed_50fps.mp4`
- 자동 분석 stride: 9개
- Good extraction: 1개
- Review required: 8개
- 주의: 아래 평가는 영상 처리 및 운동학적 일관성 평가이며 의료 진단이나 부상 위험 판정이 아니다.

## 발별 요약

| 발 | stride 수 | stride 중앙값(ms) | 케이던스 추정(spm) | 버티기(ms) | 밀어내기(ms) | 회수(ms) | 모델확률 |
|---|---:|---:|---:|---:|---:|---:|---:|
| left | 9 | 1060 | 113.2 | 240 | 240 | 530 | 0.806 |

## 좌우 비교

양쪽 발의 유효 stride가 모두 있어야 좌우 비교를 계산할 수 있다.

## 판정 행동강령

- `GOOD_EXTRACTION`: 자동 결과표에 포함해도 되는 기술적 품질이다.
- `REVIEW_REQUIRED`: 원영상, 관절 가림, 단계 전환 프레임을 사람이 확인한다.
- 좌우 차이는 관찰값으로 보고하며 현재 단계에서 정상·비정상 판정 기준으로 사용하지 않는다.
- 실제 자세 Good/Bad 판정은 전문가 라벨 또는 임상·부상 기준 데이터로 별도 학습해야 한다.
