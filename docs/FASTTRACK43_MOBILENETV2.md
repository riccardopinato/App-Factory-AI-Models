
## MobileNetV2 INT8 source and real-image test — Fast Track IA 4.3

- TAI-008 moved from an unverified model family to a concrete, immutable Google Coral asset: `test_data/mobilenet_v2_1.0_224_quant.tflite`, 3,577,952 bytes, Imagenet labels 27,691 bytes, total full pack 3,605,643 bytes.
- Source pinned `5020de9386ff370dcc1f63291a2d0f98eeb98adb`, Apache-2.0 repository license; model/data distribution and runtime license still require downstream clearance.
- Independent CI downloads model+labels and validates Git blob SHA-1 and SHA-256, then tests original `test_data/cat.bmp` against expected Imagenet class 286 within top-3 as specified in upstream `classification_test_cases.csv`.
- Starts **E1** until real source/inference outputs are measured; E2/E3 only with exact evidence.
- Unchanged YAMNet/BlazeFace/MobileNetV3 and previous audio test jobs are skipped by the incremental CI policy.
