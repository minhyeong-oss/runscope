# RunScope 첫 모델 v0.1

## 결과

- 목적: 측면 영상에서 계산한 관절각 계열로 달리기 4단계를 분류
- 테스트 참가자: AB04, AB10
- 테스트 stride: 353건
- 테스트 프레임: 28,623개
- ML macro F1: 0.9585
- 타이밍 baseline macro F1: 0.8558
- 2→3 경계 MAE: 16.53 ms
- 3→4 경계 MAE: 23.35 ms
- PPT 목표 F1 ≥ 0.85: 통과

## 데이터 역할

- 3번 Fukuchi: 2.5–4.5 m/s 고속 phase 기준. 모델의 속도 외삽 점검에 사용
- 4번 King: IC/TO 검출 시각 기준. phase 2→3 정답은 없음
- 5번 Reznick: 100 Hz 관절각과 1000 Hz force 경계. 모델의 직접 학습·검증·테스트에 사용
- 7번 Baker: 실외와 트레드밀 force phase 기준. 환경 외부 검증에 사용

## 단계 라벨

1. landing_window: source heel strike 뒤 30 ms
2. braking: landing window 끝부터 AP force 0교차까지
3. propulsion: AP force 0교차부터 toe-off까지
4. recovery: toe-off부터 같은 발 다음 heel strike까지

## 사용 범위

- 현재 보증 속도 범위: 1.8–2.4 m/s
- 입력: 속도, cycle fraction, 골반·고관절·무릎·발목 시상면 각도와 1·2차 미분
- 영상 적용 시 MediaPipe landmark에서 동일한 각도 열을 생성해야 함
- 결과의 good/review는 추출 신뢰도이며 러닝 자세의 의학적 판정이 아님

## 다음 검증

3번의 2.5–4.5 m/s와 7번의 실외 조건은 현재 모델의 직접 테스트 범위 밖입니다. 같은 feature schema를 만든 뒤 별도 외부 검증해야 합니다.
