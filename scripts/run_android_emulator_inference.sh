#!/usr/bin/env bash
# Executed as ONE shell command by android-emulator-runner (multi-line YAML
# script commands are individually invoked by its /bin/sh runner).
set -euo pipefail

root="build/android-x64-emulator"
apk="$root/tinyai_smoke/build/app/outputs/flutter-apk/app-x86_64-release.apk"
adb install -r "$apk"
adb logcat -c
adb shell am force-stop com.example.tinyai_smoke || true
adb shell am start -n com.example.tinyai_smoke/.MainActivity

# An explicit success or failure signal is required. Polling has a hard
# ceiling, and the Python evaluator fails when no authentic response appears.
for attempt in $(seq 1 45); do
  adb logcat -d -v brief > "$root/emulator-logcat.txt"
  if grep -Eq 'TINYAI_ANDROID_INFER_(OK|FAIL)' "$root/emulator-logcat.txt"; then
    break
  fi
  sleep 2
done
python3 -m scripts.check_android_emulator_inference \
  --log "$root/emulator-logcat.txt" \
  --report "$root/emulator-inference-report.json"
