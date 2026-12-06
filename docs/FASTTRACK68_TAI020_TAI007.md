# FastTrack 6.8 — TAI-020 / TAI-007 CPU experiments (6 Dec 2026)

Factory Core main fixed to `814302aedbe1c2de8b7890b7a901ecb7211ef47e`, Master v27, Golden Index v31, Registry v2.
TinyAI starting main `02a64a17ec82e65ff2809c65a8bdd33a4640ad04`.
No model weights committed. No paid inference API. Never change current `TAI-020 E0` or `TAI-007 E0` from CI job success alone.

## TAI-020 — NEW denoising INT8 autoencoders
- UCI original SHA-256 `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`, 561 official HAR features, TRAIN 7,352 / TEST 2,947 rows.
- Independent subject partition within TRAIN: 6 validation subjects (seed 20261204), all remaining training subjects. Fit scaler and weights on **walking only** from fit subjects. Noise augmentation 0.08 or 0.15 is **training-only**; export TFLite INT8 in+out.
- Denoise 96→24→96, and sparse denoise 64→12→64 are new architectures, NOT same as FastTrack 6.5 compact/wide. Validation evaluates other five activities as anomalous. Original heldout TEST subjects are only read after the validation-only threshold is selected.
- Gate unchanged: binary F1 ≥0.85, anomaly recall ≥0.85, normal false alarm ≤0.20, full model + preprocessing manifest strictly <10,000,000 bytes. Failing any criterion retains E0. This is classification of other **known activities as outliers**, NOT true safety fall/anomaly detection.

## TAI-007 — compare the exact INT8 to official FLOAT reference
- Community model `chayuto/yamnet-mel-int8-tflm` at frozen HF SHA `43178fa4e1adb03a3a108bf5453061e89f8de89c`; binary SHA-256 `d6f508a6a5cb9926f3e5d6fb20d21e2127c3d9eff42c37cf8e8b4c1f5c2b1948`, class-map SHA `cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2`.
- Reference publisher Google MediaPipe YAMNet `TAI-034`, genuine float waveform model, 4,126,810B, SHA-256 `4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf`. This reference is distinct, not an INT8 validation by itself.
- Same version-pinned real Google cat and TFLM yes/no recordings, plus all-zero silence. INT8 uses original Google mel frontend and published community input quantization; reference uses original MediaPipe Tasks waveform API. Report positive/negative Cat scores, model SHA, mel SHA, INT8 input clipping and fixed original gate (Cat score ≥.2, rank ≤5, margin ≥.1). Do not reinterpret a failed Cat score by optimizing on the same fixtures.
- This is a **root-cause comparison**, not a new independent model nor a broader validation corpus. TAI-007 stays E0 unless a genuinely different/repaired checkpoint, independent quality test and full rights review meet the gate.

## Pipeline and admission
`.github/workflows/fasttrack68-tai020-tai007.yml` runs offline contract tests and three parallel experiment jobs. All JSON evidence retained as GitHub Actions artifacts, models only in temporary test artifacts. Unit tests ensure registry immutable and thresholds, source SHAs, grade boundaries preserved. CI PASS means the experiment **executed**; each report separately declares `quality_gate_pass`, and promotion must be reviewed on the exact artifact plus source checksum.

No Android physical phone, E4/E5, consumer app changes, commercial license approval or real fall detection.
