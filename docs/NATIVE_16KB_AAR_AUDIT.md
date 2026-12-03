# TensorFlow Lite 2.17.0 Android ARM64 — 16 KiB native audit

This is a low-cost isolated examination of the same official Maven AAR used in our Flutter ARM64 release benchmark. It reads actual Android AArch64 JNI ELF program headers, checking PT_LOAD p_align of at least 16384 and congruence of file offset and virtual address modulo 16384.

A failure is recorded as **HOLD**, not called 16 KB-compatible. A passing ELF test is only one part of Android's requirements: no APK zipalign, bundle, device, model inference, energy, or commercial-rights clearance is implied.

Docs: https://developer.android.com/guide/practices/page-sizes and https://developer.android.com/tools/zipalign

Next steps after binary audit: lock Maven AAR SHA-256, test Android APK packaging with zipalign -c -P 16 -v 4, run on actual Android 16 KB device/emulator, verify model input tensor correctness.

## Critical dependency identity correction

The Gradle dependency previously used for the Flutter ARM64 build was **`org.tensorflow:tensorflow-lite:2.17.0`**. This Maven coordinate is **relocated**, i.e., it does not actually have a `tensorflow-lite-2.17.0.aar` file. Published Maven metadata redirects this coordinate to **`com.google.ai.edge.litert:litert:1.0.1`**. Our first two failed probing attempts (HTTP 429 then 404) exposed this difference; they did *not* prove any page-size property. Source evidence: [Maven artifact metadata](https://mvnrepository.com/artifact/org.tensorflow/tensorflow-lite/2.17.0).

The new probe targets the **actual Google Maven AAR** `com.google.ai.edge.litert:litert:1.0.1` that Gradle brings in for this dependency, and identifies the original requested coordinate explicitly in its report. **Do not infer page-size alignment without successful binary download and ELF inspection.** No consumer dependency version change is authorized yet.

## Official relocated native AAR — measured ELF source result

[Actual binary job](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47098400271) on source commit `a2cde2f1b29e18ca1c88de942bdabc5aa8a6732f` inspected the real Google Maven archive downloaded for the Gradle dependency relocation:
- Original requested coordinate: `org.tensorflow:tensorflow-lite:2.17.0`
- Actual vendor coordinate: `com.google.ai.edge.litert:litert:1.0.1`
- Actual AAR bytes: **6,487,444**, SHA256 `467679820f836fe70418f01c9f6689f328f79fbf2cbabe197eab70b209b43e8d`
- JNI ARM64 `libtensorflowlite_jni.so`: **3,549,384** bytes, SHA256 `cfecb1f2da022a555dc916fd890df385221034cc3bd27365706a3f91847a1990`.
- **Three PT_LOAD segments**, all `p_align=16384` bytes and offset/vaddr congruent at 16KiB boundary. **ELF 16KB alignment PASS for this one official prebuilt JNI library only**.

This corrects the false assumption that `tensorflow-lite-2.17.0.aar` exists: the Gradle declaration is a POM relocation to an independent LiteRT artifact. The original source probe HTTP 404 was a missing relocated file, not a native library incompatibility.

**Important:** this does NOT yet prove `zipalign -c -P 16 4` on the generated Android release APK, AAB delivery, Android physical device/execution, OEM variants or model licensing. The next CI repeats the native test only with the exact AAR SHA pinned.
