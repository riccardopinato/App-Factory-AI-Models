# TinyAI Android emulator real CPU inference — laboratory gate

This change builds a **new disposable Flutter project**, not an update to Notes-Ecosistema or any consumer app. It extends the existing pinned TAI-013 baseline/runtime-size harness without changing the model registry or claiming additional model quality.

## What runs

- Source SHA and exact 18,800-byte TAI-013 classifier checked by the existing canonical source-pack utility (the second 8,772-byte preprocessing model remains in the verified catalog, **not included in this graph-only Android smoke**).
- The baseline build is a Flutter release APK with no ML runtime. The variant adds the existing Kotlin MethodChannel and native CPU-only TFLite interpreter.
- The ML variant now calls `infer` from real Flutter/Dart code after launch, and the Kotlin native bridge evaluates one synthetic zero-initialized tensor.
- The Android x86_64 release variant is installed in a real API 35 x86_64 emulator; fresh logcat is inspected for exactly one `TINYAI_ANDROID_INFER_OK` event including positive tensor sizes and original model byte count.
- A failure event, missing success event, duplicate event, wrong model bytes or 15s timeout **fails** the job. Raw emulator logs, boot log, build-size JSON and outcome JSON are uploaded as artifacts, excluding model weights/APK.
- Existing ARM64 release size benchmark is unchanged by default and **is not numerically compared** to x86_64 sizes.

## Gate boundaries

A successful run verifies only Android-emulator CPU TFLite graph invocation with synthetic input (more than compilation alone). It does not show real microphone/audio front-end, spoken yes/no accuracy, energy/RSS p95 or physical phone behavior. No E4/E5 promotion is authorized. The performance field is latency for **one** call and must not be presented as a cold/warm distribution.

The original TAI-013 full two-stage preprocessing pipeline is verified on native Linux in its own historical E3 evidence, not by this Android graph-only smoke. Full Android waveform ingestion, permissions, model license/dataset attribution, physical ARM64 testing and 16 KB runtime remain open.

## Reproduction

Run workflow `TinyAI Android emulator CPU inference gate` on this branch or a PR. The workflow builds a separate x86_64 release variant expressly for the Android emulator. Existing `tinyai-arm64-release.yml` remains manual and measures the independently built ARM64 release APK.

Track [Issue #4](https://github.com/riccardopinato/App-Factory-AI-Models/issues/4).
