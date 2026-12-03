# Fast Track IA 4.9 — Parallel visual evidence batch 02

**Date:** 2026-12-03. **Purpose:** independent Linux CPU source-locked scene checks of three already E3-certified models. Cohort remains frozen at 52 and no automatic E4/E5 is claimed.

**CI evidence:** [Original source-head real inference 47125102091](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47125102091).

## Inputs and provenance

- `portrait.jpg` from official Google MediaPipe storage; SHA256 `a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e`.
- `woman_hands.jpg` from official Google MediaPipe Tasks storage; SHA256 `70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12`.
- Generated 384×384 all-white negative control (not an independent natural image).
- Runtime: MediaPipe Tasks CPU Linux `mediapipe==0.10.21`, model source URI, exact byte count and SHA256 all locked; original model weights not committed to GitHub.

## Three parallel model experiments

| Model | Size and SHA-256 lock | Real portrait | Original hands image | All-white negative |
|---|---|---|---|---|
| TAI-015 MediaPipe Hand Landmarker | 7,819,105 B, `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` | 0 hands | 2 hands, 21 landmarks each | 0 hands |
| TAI-035 BlazeFace face detector | 229,746 B, `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f` | 1 face, confidence 0.92189 | 1 face, confidence 0.77505 | 0 faces |
| TAI-043 Selfie Segmenter | 249,537 B, `191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b` | 50.7333% foreground >0.5 | 52.2119% foreground >0.5 | 0% foreground |

**Important:** the `woman_hands.jpg` image contains a detected face; the result 1 BlazeFace face is an actual model observation and is **not labelled a false positive**. The second positive can overlap in content with the portrait, so these two images are not an accurate demographic/pose generalization benchmark. Segmentation foreground fractions are unlabelled observations, not segmentation IoU or pixel correctness.

## Release/admission decision

The three models were **already E3**. Their existing grade is maintained and the new batch evidence stored on each exact ID under `quality_benchmark_batch02`. A successful three-image smoke is a stronger reproducibility record, **not an E4 certification**. Still needed: diverse held-out annotated images; geometric localization/segmentation IoU and false-positive performance; tested Android ARM64 binaries, latency/RAM/APK measurements; rights of pretrained weights and visual fixtures approved for distribution.
