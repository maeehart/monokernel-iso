#!/usr/bin/env bash
set -euo pipefail

# Zero-Gradle Android arm64-v8a APK builder for Monokernel Iso Engine.
# Uses Android SDK build-tools 34 + platform 34 + NDK r28 directly.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${ANDROID_SDK_ROOT:-/opt/android-sdk}"
BT="${SDK}/build-tools/34.0.0"
PLATFORM="${SDK}/platforms/android-34/android.jar"
NDK="${ANDROID_NDK_ROOT:-${SDK}/ndk/28.2.13676358}"
CC="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android26-clang"

OUT="${ROOT}/build/android"
rm -rf "$OUT"
mkdir -p "$OUT/apk/lib/arm64-v8a" "$OUT/classes" "$OUT/gen" "$OUT/res_zip"

echo "[1/6] Compiling libmonokernel_iso.so (arm64-v8a, 16KB page aligned)..."
"$CC" -std=c99 -O3 -ffast-math -Wall -Wextra -Werror -Wpedantic \
  -shared -fPIC -Wl,-z,max-page-size=16384 \
  -I"${ROOT}/core" -I"${ROOT}/render" \
  "${ROOT}/core/monokernel.c" \
  "${ROOT}/render/renderer_gles3.c" \
  "${ROOT}/android/jni/android_bridge.c" \
  -o "$OUT/apk/lib/arm64-v8a/libmonokernel_iso.so" \
  -lGLESv3 -lEGL -landroid -llog -lm

echo "[2/6] Compiling resources (aapt2)..."
"$BT/aapt2" compile --dir "${ROOT}/android/res" -o "$OUT/res_zip/res.zip"
"$BT/aapt2" link \
  -I "$PLATFORM" \
  --manifest "${ROOT}/android/AndroidManifest.xml" \
  --java "$OUT/gen" \
  -o "$OUT/unaligned.apk" \
  "$OUT/res_zip/res.zip"

echo "[3/6] Compiling Java Activity..."
javac --release 11 -classpath "$PLATFORM" -d "$OUT/classes" \
  "$OUT/gen/dev/monokernel/iso/R.java" \
  "${ROOT}/android/java/dev/monokernel/iso/MainActivity.java"

echo "[4/6] Dexing (d8)..."
"$BT/d8" --lib "$PLATFORM" --output "$OUT/apk" \
  $(find "$OUT/classes" -name '*.class')

echo "[5/6] Packaging (python3 zipfile) + zipalign (-p 4)..."
cp "$OUT/unaligned.apk" "$OUT/packaged.apk"
python3 - "$OUT/packaged.apk" "$OUT/apk" <<'PY'
import os, sys, zipfile
apk_path, stage_dir = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(apk_path, "a") as zf:
    zf.write(os.path.join(stage_dir, "classes.dex"), "classes.dex", compress_type=zipfile.ZIP_DEFLATED)
    for root, _, files in os.walk(os.path.join(stage_dir, "lib")):
        for fn in files:
            full = os.path.join(root, fn)
            arc = os.path.relpath(full, stage_dir)
            zf.write(full, arc, compress_type=zipfile.ZIP_STORED)
PY
"$BT/zipalign" -f -p 4 "$OUT/packaged.apk" "$OUT/aligned.apk"

echo "[6/6] Signing with local debug keystore..."
KEYSTORE="${HOME}/.android/debug.keystore"
if [ ! -f "$KEYSTORE" ]; then
  mkdir -p "$(dirname "$KEYSTORE")"
  keytool -genkeypair -v -keystore "$KEYSTORE" -storepass android -alias androiddebugkey \
    -keypass android -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
fi
"$BT/apksigner" sign --ks "$KEYSTORE" --ks-pass pass:android --key-pass pass:android \
  --out "$OUT/monokernel-iso-debug.apk" "$OUT/aligned.apk"

ls -lh "$OUT/apk/lib/arm64-v8a/libmonokernel_iso.so" "$OUT/monokernel-iso-debug.apk"
