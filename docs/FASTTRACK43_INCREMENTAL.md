# Fast Track IA 4.3 — incremental validation & hosted official models

## Incremental reuse policy
We preserve and **reuse** prior SHA-256, licenses, and exact-head test evidence. The `impact` GitHub Actions job compares the model-critical fields in `registry/MODELS.json`, relevant source scripts, and workflow model job definitions against the PR base/previous commit. Previously certified, unchanged model test jobs are SKIPPED, not rerun. `audit` always validates catalog/immutability, and a manual `workflow_dispatch` can force a complete regression. Changes to `scripts/pack_store.py` or `scripts/fetch_source_pack.py` conservatively rerun all affected models.

## New independent official publisher artifacts
- TAI-034: MediaPipe YAMNet 521-class event classifier, raw float32 audio I/O, source URL from Google MediaPipe. Not the exact INT8-input model of original TAI-007.
- TAI-035: MediaPipe BlazeFace short-range FP16 model. Face detection graph alone is not a full face detector without normalization, anchors and postprocessing; no identity recognition.
- TAI-036: MediaPipe MobileNetV3-Small float32 **image embedder**. Not 1000-class classification INT8 model and not a substitute for TAI-003.

The three official Google Cloud Storage URIs are explicit allowlisted constants. Discovery logs source bytes and SHA-256, verifies strict 10,000,000-byte ceiling and attempts CPU TFLite graph inference on zero-valued tensors. This is a **compatibility smoke test**, not accuracy evidence, mobile qualification or commercial license clearance. Once SHA-256 is captured, pin and rerun. No third-party model is committed to this source catalog.

## Certification boundaries
E0: exact artifact selected, download and rights under review.
E1: a publisher SHA-256 or source Git commit has been immutably recorded.
E2: pack integrity and meaningful source/test evidence recorded, per registry rules. A synthetic invoke is insufficient for E3 functional classification.
E3: only targeted successful inference tests with representatively labeled inputs and source-locked CI, scope explicitly bounded.

## Official model discovery — actual bytes and graph outputs

[GitHub Actions discovery run](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47087336396) tested only TAI-034/035/036; the seven previously verified model jobs were **SKIPPED**, not rerun.

| Model | Byte size | SHA-256 | Executed graph output |
|---|---:|---|---|
| TAI-034 YAMNet MediaPipe | 4,126,810 | `4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf` | 15600 float32 audio samples → 521 float32 outputs |
| TAI-035 BlazeFace FP16 | 229,746 | `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f` | 128×128×3 float32 image → 896 boxes/keypoints and 896 scores |
| TAI-036 MobileNetV3-Small embedder | 4,117,670 | `bbbb4c51a55a53905af1daec995ca1aae355046f8839bb8c9f5ce9271394bc40` | 224×224×3 float32 image → 1024 embedding values |

All three remain **E2 candidates** limited to source SHA-256 plus synthetic Linux graph invocation, explicitly **not** audio/face/image accuracy, image postprocessing, Android interoperability or model weight licensing. A publisher URL containing `latest` is never trusted by name alone; the exact file bytes are pinned by SHA-256 and later changes fail closed. The next CI repeats only these three changed model gates with expected checksums.
