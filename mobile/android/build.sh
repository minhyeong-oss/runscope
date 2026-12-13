#!/bin/bash
set -eu
cd "$(dirname "$0")"
sdk="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
bt="$sdk/build-tools/35.0.0"
platform="$sdk/platforms/android-36/android.jar"
export JAVA_HOME="${JAVA_HOME:-/Applications/Android Studio.app/Contents/jbr/Contents/Home}"
export PATH="$JAVA_HOME/bin:$PATH"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/classes" "$tmp/dex" build
javac --release 8 -classpath "$platform" -d "$tmp/classes" src/app/runscope/personal/AnalysisActivity.java
jar cf "$tmp/classes.jar" -C "$tmp/classes" .
"$bt/d8" --min-api 26 --lib "$platform" --output "$tmp/dex" "$tmp/classes.jar"
"$bt/aapt2" link -I "$platform" --manifest AndroidManifest.xml -o "$tmp/base.apk"
(cd "$tmp/dex" && zip -q "$tmp/base.apk" classes.dex)
"$bt/zipalign" -f 4 "$tmp/base.apk" "$tmp/aligned.apk"
if [ ! -f build/debug.keystore ]; then
    keytool -genkeypair -keyalg RSA -keysize 2048 -validity 3650 -alias debug -keystore build/debug.keystore -storepass android -keypass android -dname "CN=RunScope local debug" >/dev/null
fi
"$bt/apksigner" sign --ks build/debug.keystore --ks-pass pass:android --out build/RunScope-debug.apk "$tmp/aligned.apk"
"$bt/apksigner" verify build/RunScope-debug.apk
