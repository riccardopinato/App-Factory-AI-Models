# TinyAI CPU-only Android ARM64 release benchmark

**Experimental, isolated Flutter project:** a new disposable Flutter Android shell is generated in CI; no consumer app repositories are modified.

Comparison A: Flutter ARM64 release APK, minSdk 26, with no ML runtime.
Comparison B: exactly the same Flutter release shell plus pinned TAI-013 18,800-byte classifier, Kotlin MethodChannel and an explicit CPU-only Android TensorFlow Lite Interpreter dependency, org.tensorflow:tensorflow-lite:2.17.0. No GPU library is added.

The model is downloaded and verified through the **existing** source pack, never committed to this catalog and not subjected to repeated model-inference tests. CI measures both APK lengths, SHA-256, native shared libraries and the absolute delta. The variant includes a real callable Kotlin method to perform offline inference with dynamically allocated native tensor buffers.

**Hard boundary:** CI compiles release ARM64 APKs but does not execute this Kotlin code on Android hardware. Therefore neither the runtime nor TAI-013 gains E4. The previous +43.56MB measurement was a multi-ABI debug APK and is not directly comparable. 16KB page-size compatibility, Android device CPU/memory/energy, commercial model/data/runtime rights and Play support still need separate checks.

Track issue 4. A passing build is not sufficient to deploy these binaries to any consumer app.

## Measured real ARM64 release APK delta — 3 December 2026

Exact-source GitHub Actions: https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47090148741, original branch head `ce4400fb3de64b8f3b16ceed3a250c8bdb4bba79`, both APKs built successfully.

| APK ARM64 release | Actual bytes |
|---|---:|
| Flutter baseline release | **15,045,239** |
| Same app + native CPU Interpreter + 18,800 B TAI-013 | **18,637,793** |
| APK delta | **+3,592,554** |
| Delta excluding model binary | **+3,573,754** |
| Embedded `libtensorflowlite_jni.so` | **3,549,376** uncompressed bytes |

The measured library and model are inside the release APK. The reference bridge contains a callable direct-buffer native TFLite inference path, compiled successfully, **not actually run on an Android device**. This is a package-size/build-only milestone, not an E4 certification. Static 16 KB memory-page compatibility remains unverified. More representative apps and JNI footprint may differ from this isolated Flutter shell.

The old +43,564,882 byte LiteRT measurement was multi-ABI debug rather than release ARM64; don't compare its delta numerically as a same-build A/B test. The next step is physical-device call/inference on the correct input shape, reliability, CPU/RAM/battery, and Android 16KB page-size validation before any consumer integration.
