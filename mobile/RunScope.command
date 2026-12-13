#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
root="$PWD"
assets="${RUNSCOPE_ASSET_ROOT:-$root}"
python="${RUNSCOPE_PYTHON:-$root/.venv/bin/python}"
if [ -z "${RUNSCOPE_PYTHON:-}" ] && [ ! -x "$python" ] && [ -x "$assets/.venv_yolo/bin/python" ]; then
    python="$assets/.venv_yolo/bin/python"
fi
if ! command -v "$python" >/dev/null; then
    echo "Python 환경을 찾을 수 없습니다. mobile/README.md의 최초 설치 단계를 진행하세요." >&2
    exit 1
fi
for model in experiments/pose_foot_keypoints_v1/models/pose_landmarker_full.task \
             experiments/temporal_tcn_v1/artifacts/temporal_tcn_v1.pt \
             experiments/boundary_regression_v1/artifacts/boundary_regression_v1.joblib; do
    if [ ! -r "$assets/$model" ]; then
        echo "모델 파일 누락: $model. 저장소 루트에 Release의 RunScope-models.zip을 풀고 다시 실행하세요." >&2
        exit 1
    fi
done
adb="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}/platform-tools/adb"
if [ -x "$adb" ] && "$adb" get-state >/dev/null 2>&1; then
    apk="$root/mobile/compose/build/RunScope-compose-debug.apk"
    [ -f "$apk" ] || bash "$root/mobile/compose/build.sh"
    "$adb" reverse tcp:8765 tcp:8765
    "$adb" install -r "$apk"
    "$adb" shell am start -n app.runscope.mobile/.MainActivity
else
    echo "Android 기기 한 대를 연결하면 앱을 실행할 수 있습니다. 지금은 Mac 브라우저로 분석할 수 있습니다."
fi
echo "Mac 브라우저: http://127.0.0.1:8765"
RUNSCOPE_ASSET_ROOT="$assets" exec "$python" "$root/mobile/server.py"
