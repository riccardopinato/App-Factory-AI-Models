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
