# TinyAI — intake 8 nuove categorie (2026-12-03)

Factory baseline: `44bdca48b0c27ee4692780ff666102dac2221b2b`. Registry prior to intake: 37 entries. After intake: 52 entries, 15 new E0/HOLD. No source binary downloaded and no model inference, device testing, license clearance or commercial rights asserted.

## Priorita e limiti

- **TAI-038 RNNoise** — P1; C noise reduction neural DSP; model weights+preprocessor complete pack unknown; no measured mobile speed. Upstream: https://github.com/xiph/rnnoise
- **TAI-039 DTLN quantized speech enhancement** — P1; INT8 candidate not a verified publisher checkpoint; 80KB-2MB claim unverified. Upstream: https://github.com/breizhn/DTLN
- **TAI-040 DeepFilterNet lite candidate** — P2; lite edition/checkpoint under 10MB unverified, package includes DSP assets. Upstream: https://github.com/Rikorose/DeepFilterNet
- **TAI-041 eSpeak NG offline speech synthesis engine** — P2; non-neural synthesizer, not a neural model; voice/dictionaries + runtime must be counted separately and verified. Upstream: https://github.com/espeak-ng/espeak-ng
- **TAI-042 Piper TTS x_low quantized candidate** — HOLD: standard x_low checkpoints commonly >10MB; requires distinct truly <10000000B weights+phonemizer assets. Upstream: https://github.com/rhasspy/piper
- **TAI-043 MediaPipe Selfie Segmentation** — P1; pin official specific selfie segmentation checkpoint and required preprocessing/asset hashes; no tested packaging. Upstream: https://github.com/google-ai-edge/mediapipe
- **TAI-044 DeepLabV3 MobileNetV2 INT8 segmentation** — P2; exact INT8 <10MB checkpoint is not established by this family label. Upstream: https://www.tensorflow.org/lite/examples/segmentation/overview
- **TAI-045 FSRCNN super-resolution quantized candidate** — P1; architecture alone not a trained mobile INT8 pack; evaluate PSNR/SSIM, runtime latency and image artifacts. Upstream: https://github.com/Saafke/FSRCNN_Tensorflow
- **TAI-046 ESPCN super-resolution quantized candidate** — P1; architecture and training source, no pinned tested INT8 weights; quality benchmarks required. Upstream: https://github.com/leftthomas/ESPCN
- **TAI-047 MoveNet Lightning INT8 pose estimation** — P1; ~2.9MB variant claimed by docs; exact pack/hash, 17-joint real inference and rights review pending. Upstream: https://www.tensorflow.org/hub/tutorials/movenet
- **TAI-048 MediaPipe Pose Landmarker Lite** — P1; total task asset may contain multiple network components; check complete .task bytes not just backbone. Upstream: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
- **TAI-049 MobileFaceNet INT8 face embeddings** — P2; no canonical specific INT8 file or rights verified; sensitive biometric templates, opt-in and avoid replacing system authentication. Upstream: https://github.com/deepinsight/insightface
- **TAI-050 Google Lyra neural speech codec** — P3; codec requires neural weights plus encoder/decoder; <10MB complete pack unverified. Upstream: https://github.com/google/lyra
- **TAI-051 Meta EnCodec ultra-light candidate** — P3; 'ultra-light' <10MB exact weights not established; must measure both codec directions and quality. Upstream: https://github.com/facebookresearch/encodec
- **TAI-052 Fast Neural Style Transfer INT8** — P2; per-style concrete checkpoint required; model family alone does not demonstrate 1.5-4MB or realtime. Upstream: https://www.tensorflow.org/tutorials/generative/style_transfer

## Evidenza e prossimi gate

1. Identify a specific downloadable weight artifact and record immutable upstream revision (Git commit or publisher SHA-256).
2. Download original complete pack, check strict `<10000000` bytes, sha256 every required asset, architecture, preprocessing and runtime separately.
3. Execute reproducible positive/negative functional inputs on Linux and keep checks in CI. Only then consider E3 with narrowly scoped evidence.
4. Review exact weights/dataset redistribution rights for commercial apps and test real phones before any E4/E5 promotion.

Notes: MediaPipe face detection already exists as TAI-035 and is NOT biometric identification; MediaPipe Hand Landmarker as TAI-015 and MobileNet families already catalogued. None of the eight categories licenses bypassing user consent/privacy in biometric use. Piper x_low is HOLD for standard checkpoint size uncertainty, not claimed eligible.
