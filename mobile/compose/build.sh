#!/bin/bash
set -eu
cd "$(dirname "$0")"
base="$PWD"
src="$base/build/upstream"
revision=9cfe7518dcfaf9793948a88464bbccf4b1df46ad
mkdir -p build
if [ ! -d "$src/.git" ]; then
    git init -q "$src"
fi
if ! git -C "$src" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$src" fetch --depth 1 https://github.com/JIHUN73/RunScope.git "$revision"
    git -C "$src" checkout --detach FETCH_HEAD
fi
if [ "$(git -C "$src" rev-parse HEAD)" != "$revision" ]; then
    echo "Expected original Android revision $revision" >&2
    exit 1
fi
cd "$src/android"
if ! git -C "$src" apply --reverse --check --directory=android "$base/connect.patch" 2>/dev/null; then
    (cd "$src" && git apply --directory=android "$base/connect.patch")
fi
mkdir -p app/src/main/res/xml
cp "$base/analysis_network.xml" app/src/main/res/xml/
cp "$base/LiveAnalysis.kt" app/src/main/java/app/runscope/mobile/ui/
export JAVA_HOME="${JAVA_HOME:-/Applications/Android Studio.app/Contents/jbr/Contents/Home}"
export ANDROID_HOME="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
bash gradlew :app:assembleDebug
cp app/build/outputs/apk/debug/app-debug.apk "$base/build/RunScope-compose-debug.apk"
