# RunScope 발표 앱 실행

이 폴더는 Mac에서 자세를 분석하고 브라우저 또는 Android에서 장면별 점수를 보는 버전입니다. Android에서 완전히 독립 실행하는 버전과 실행 환경이 다릅니다.

## 팀 모델 준비

Apple Silicon Mac, Python 3.13 기준입니다. 공개 저장소를 복제한 경로에서 실행하세요. 팀 전용 가중치에 접근할 GitHub 계정이 필요합니다.

```sh
git clone https://github.com/minhyeong-oss/runscope.git
cd runscope
brew install gh python@3.13
gh auth login
gh auth setup-git
"$(brew --prefix python@3.13)/bin/python3.13" -m venv .venv
.venv/bin/python -m pip install -r mobile/requirements.txt
.venv/bin/python -m pip check
gh repo clone minhyeong-oss/runscope-private-backup local_inputs/team -- --depth 1 --branch codex/mobile-video-analysis
gh release download mobile-tcn-v1 --repo minhyeong-oss/runscope-private-backup --pattern RunScope-models.zip --dir local_inputs
unzip -o local_inputs/RunScope-models.zip -d local_inputs/team
export RUNSCOPE_ASSET_ROOT="$PWD/local_inputs/team"
```

TCN과 MediaPipe 모델은 ZIP에 있고 Ridge는 팀 저장소에 있습니다. 서버는 세 파일의 SHA-256 해시를 확인합니다. 새 터미널을 열면 프로젝트 폴더에서 위의 `export`를 다시 실행하세요.

## 브라우저로 실행

```sh
.venv/bin/python mobile/server.py
```

Mac에서 http://127.0.0.1:8765 를 열고 화면 안내에 따라 연결한 뒤 측면 러닝 영상과 속도를 입력합니다. 같은 발의 최고·최저 보폭과 착지·제동·추진·회복 대표 장면을 확인할 수 있습니다. 장면 점수는 세 가지 자세 체크 항목의 충족률입니다. 힘판이나 독립 판독이 없는 업로드에서 F1은 계산하지 않습니다.

## Android 발표 경로

Android Studio의 SDK Platform 35, Build-Tools 35.0.0과 Platform-Tools를 설치하고 USB 디버깅을 허용한 기기 한 대를 연결합니다. Compose 원본 앱의 읽기 권한도 필요합니다. 팀 저장소에서 원본 앱에 적용할 패치를 복사한 후 실행하세요.

```sh
cp local_inputs/team/mobile/compose/connect.patch mobile/compose/connect.patch
bash mobile/RunScope.command
```

기기에서 영상을 선택하고 속도와 연결 코드를 입력합니다. 종료하려면 Mac 터미널에서 Ctrl+C를 누릅니다.
