# Fast Track IA 4.8 — Wave 2: original-source vision/audio probes

**Date:** 2026-12-03. **App Factory baseline:** `44bdca48b0c27ee4692780ff666102dac2221b2b`. **Repository baseline:** `9450f3bfe9ffad9b75a168d4d5223097e6ea51bb`.

## TAI-043 Selfie Segmentation — E3 narrow Linux CPU

- Google MediaPipe official float16 `selfie_segmenter.tflite`, **249,537 B**, SHA-256 `191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b`.
- Google real original `portrait.jpg`, SHA-256 `a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e`.
- MediaPipe Tasks CPU 0.10.21 segmenter positive mask shape 1024x820: 50.7333% foreground >0.5; identical white blank negative foreground 0%. Assertions passed.
- Original-source run [47116643573](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47116643573), PR source head `baa3f74c0f815086f190e2605135ce4dc888c3a2`; independent test `scripts/selfie_segmentation_real_probe.py`.
- **Limit:** one portrait versus blank; no annotated mask IoU, multiple backgrounds, broader accuracy, real Android, commercial redistribution clearance.

## TAI-047 MoveNet Lightning INT8 — E2 graph invocation, NOT E3 pose quality

- Original TF Hub endpoint `https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/int8/4?lite-format=tflite`, response official Google Storage.
- Exact file **2,894,840 B**, SHA-256 `cd7cc22fa946e5d146a7b98d496853e1923e22828d3972d579973f27f91bb105`.
- `tflite-runtime==2.14.0` CPU Linux, uint8 [1,192,192,3] zero tensor, float32 [1,1,17,3] output finite. Code now fail-closed on byte/hash drift.
- Same actual source-head run. **No human/body image tested and no keypoint accuracy**, so E2 only.

## TAI-038 RNNoise — source discovery lane

- Official Git commit `70f1d256acd4b34a572f999a05c87bf00b67730d`, `model_version` file resolves weights archive SHA-256 `0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37`.
- `scripts/rnnoise_source_discovery.py` downloads official Xiph binary transport archive, checks the published digest, enumerates non-executable tar members without extracting. This **is not inference or audio quality proof**.
- RNNoise README explicitly states `autogen.sh` downloads official model files; weights are NOT in Git repository. The source COPYING license is not an independent rights grant for a specific weights archive. Redistribution requires review.
- Bounded discovery recorded the official transport archive exceeding 50 MB. This is **not the optimized weights-pack size**. Keep **E0 HOLD**, do not attribute any binary, actual inference or distribution rights. The probe now exits as a documented HOLD when its 10 MB discovery cap is exceeded.

## TAI-045 FSRCNN and TAI-046 ESPCN — research pending exact checkpoint

The links currently point to projects/architectures, not a publisher-authenticated, trained, quantized, product-appropriate pack. Do not equate paper parameter count or a network architecture with an available under-10MB model. Both remain E0. Next work: obtain explicit weight file and resampling scale (x2/x3/x4), test images with ground-truth, compare PSNR/SSIM with bicubic, assess artifacts/latency and licensing.

## Release gate

- Model weights not committed; scripts fetch strict original URLs.
- Check **full required pack <10,000,000 bytes** (exclusive); native runtime and APK delta measured separately.
- Linux E3 donor evidence is never Android E4 or consumer E5, and model rights require explicit approved exact-pack record before adopting in commercial apps.
