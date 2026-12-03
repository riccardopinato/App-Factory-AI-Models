
## MobileNetV2 INT8 source and real-image test — Fast Track IA 4.3

- TAI-008 moved from an unverified model family to a concrete, immutable Google Coral asset: `test_data/mobilenet_v2_1.0_224_quant.tflite`, 3,577,952 bytes, Imagenet labels 27,691 bytes, total full pack 3,605,643 bytes.
- Source pinned `5020de9386ff370dcc1f63291a2d0f98eeb98adb`, Apache-2.0 repository license; model/data distribution and runtime license still require downstream clearance.
- Independent CI downloads model+labels and validates Git blob SHA-1 and SHA-256, then tests original `test_data/cat.bmp` against expected Imagenet class 286 within top-3 as specified in upstream `classification_test_cases.csv`.
- Starts **E1** until real source/inference outputs are measured; E2/E3 only with exact evidence.
- Unchanged YAMNet/BlazeFace/MobileNetV3 and previous audio test jobs are skipped by the incremental CI policy.

## Real upstream image classification proof

[GitHub Actions discovery run](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47088157123) retrieved complete official source pack, verified original model and labels:

- Model SHA-256 `51e8256b05665529f8836fe6e8eeed41b2fc75a900d8eebda338d70a6726f8da` (3,577,952 bytes)
- Imagenet labels SHA-256 `50f42753c6c6a76d4257b5f72cb506e6b8f7266cf8819edf7d3812cf549c4d41` (27,691 bytes)
- Composite full pack digest `427a62609ed326cf88c224afb6ae72fbd32edf834686240f581f07e7a6f996cf`, total **3,605,643 bytes**.
- Original pinned Google Coral `cat.bmp` SHA-256: `34f235786382686111728287fd26d4c24dd8c25de8233469d6eeb301888ce0a9`.
- **Actual CPU inference**, RGB 224×224 quantized input, **1001 classes**. Top-3 class IDs **[286, 282, 283]**. Expected class 286 is top-1 and complies with upstream `classification_test_cases.csv`.

This is a relevant test with a real, labeled image—not synthetic tensor invocation. It does NOT prove general performance across 1000 categories, native Android compatibility, or commercial model/Imagenet license clearance. A second CI run will pin both asset checksums and verify identical source results before scoped donor admission.

## Scoped E3 exact-source donor admission

GitHub Actions pinned run https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47088363556 on PR source head `cf260d79988273868a42d5181a18c7f2ea57f6a2`: real cat.bmp inference with source-locked MobileNetV2 INT8 model+labels passed. **CERTIFIED DONOR E3 only for this exact Linux CPU 1-image regression**, not for general image recognition, Android or redistribution. No additional inference run is necessary for grade-only change under the incremental policy; catalog audit and certification-scope test must still pass.
