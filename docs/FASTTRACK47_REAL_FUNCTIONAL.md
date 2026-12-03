# Fast Track IA 4.7 — real-input functional admission, source-locked

Date: **2026-12-03**. Factory Core baseline: `44bdca48b0c27ee4692780ff666102dac2221b2b`.

## Objective and provenance

Only the two existing TinyAI IDs **TAI-034** and **TAI-035** were advanced; no extra model IDs or third-party weights committed. All assets are fetched from explicit official publisher URLs at test time and checked against exact original SHA-256. Model packs remain independently **strictly below 10,000,000 bytes**. Test fixtures are not part of the deployable model pack.

| ID | Model pack | Official real positive input | Negative | Actual measured Linux CPU result |
|---|---:|---|---|---|
| TAI-034 YAMNet 521-class float32-I/O | 4,126,810 B | Google AudioSet `miaow_16k.wav`, 215,546 B, SHA-256 `f2a00c3a3e7596f1541c4cbd59d6034a674b76ae9c53c8784882345c044da558` | Equal-duration generated silence | Cat maximum **0.96875** vs silent Cat **0**; Meow also identified |
| TAI-035 BlazeFace FP16 | 229,746 B | Google MediaPipe `portrait.jpg`, 176,561 B, SHA-256 `a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e` | Generated 256×256 white | **1** face in portrait vs **0** in blank |

Original models:
- YAMNet SHA-256 `4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf`.
- BlazeFace SHA-256 `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f`.

Real CPU runtime: **mediapipe 0.10.21**, Google Tasks AudioClassifier/FaceDetector on Linux. The previously certified synthetic raw TFLite graph checks still exist, but **do not substitute for** these real-input tests.

## Exact-source CI evidence

- Discovery of both official test fixture digests with real functional invocation, CI **PASS**: https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47108109605
- Source updated to fail closed on test fixture/model SHA changes; YAMNet additionally verifies category-specific `Cat` score. **Exact pinned source** HEAD `e702881ad127d5110174ee02db8a3b8936ecb33e`.
- Pinned real-input regression CI **PASS** on that source: https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47108286585
- Only **YAMNet and BlazeFace** jobs ran; unchanged model jobs SKIPPED. Catalog audit PASS.
- Implementations: `scripts/yamnet_real_audio_probe.py`, `scripts/blazeface_real_image_probe.py`. Each source includes an explicit HTTPS official test URL allowlist, SHA-256 and sanity checks.

## Certification — intentionally narrow

Both are now **E3** for **only the executed Linux CPU positive/negative fixture regressions**, not full image/audio classification quality, generalized accuracy, arbitrary microphone/camera data or functional integration. TAI-007 YAMNet INT8 remains E0, and generic face-detection family TAI-005 remains E0. E4 actual phone and E5 consumer integration remain zero, with separate physical Android hardware, latency/RAM/battery, packaging and app-specific checks pending.

**Rights HOLD:** Google-hosted assets do not automatically establish legal redistribution rights to pretrained model weights, test image/audio or all runtime dependencies. No `commercial_rights` approval, no consumer APK integration and no third-party binaries inside this catalog. Source-verified use for isolated testing must not be interpreted as legal clearance.

## Count after this scoped promotion

**37 records preserved:** 21 E0, 1 E1, **7 E2, 8 E3**, no E4/E5. Existing six E3 proofs retained unchanged.

## Next verifiable stage

- Review licensing/weights/fixture documentation individually, then test a minimal real Android CPU inference adapter on an actual ARM64 device before any E4 claim.
- Benchmark real-input latency, peak memory, energy and release APK delta with explicit acceptance ranges, not borrowed synthetic Linux metrics.
- Keep quality benchmarks and target application integration as separate admission decisions.
