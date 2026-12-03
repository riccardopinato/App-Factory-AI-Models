# Flutter TinyAI reference adapter — experimental

Location: `packages/tinyai_flutter`. This is a reusable Dart wrapper around `flutter_litert:3.8.0`, **not** an Android/iOS device-certified feature.

## Design

```dart
final session = await TinyAiModelSession.openVerified(
  modelFile: File(localModelFilePath), // already activated trusted pack
  expectedBytes: sourceModelBytes,
  expectedSha256: sourceModelSha256,
);
try {
  session.run(preprocessedInput, outputBuffer); // shape/model-specific
} finally {
  session.close();
}
```

The wrapper validates the exact model bytes **before** opening the interpreter, uses the verified in-memory bytes to close the file swap window and prevents use-after-close. The pack manager verifies **all** model dependencies; do not treat a model-only hash as a complete pack check.

The package intentionally does not download the model itself, does not include third-party model assets and does not send data to APIs. It does not process microphone/audio/image data; the model-specific preprocessing, label semantics, permission and privacy boundaries are owned by app-specific adapters.

**Licenses:** upstream `flutter_litert` Apache-2.0; the selected model, data, runtime and native binaries must each be reviewed. Android and iOS host min SDK/OS settings, privacy, and native library size must be checked with a real consumer build before production reuse.

The package tests have an injected fake backend. A green Flutter unit test **does not establish native TFLite inference**. A separate Linux classifier probe executes an actual TensorFlow Lite graph on synthetic spectrograms; it cannot establish Android compatibility or voice accuracy.

The bundled LiteRT interpreter and next-generation runtimes can increase the APK materially; baseline-vs-adapter APK measurement is mandatory. The model is <10 MB; the **native inference runtime can be larger than 10 MB**. Record full APK delta, RAM and device latency. If this cost erases the app benefit, prefer a custom native classifier/algorithm or do not integrate.

## Android runtime selection — 2026-12-03

The initial `tflite_flutter:0.12.1` path passed Flutter static analysis and fake-backend tests, but failed a real Android debug build with **JVM target mismatch (Java 11 vs Kotlin 25)** using Flutter 3.50.1. Switched to the newer Apache-2.0 `flutter_litert:3.8.0` for direct access to an updated Android runtime. This is a new candidate dependency, not certified until the actual APK build and size delta succeed. Upstream documentation: https://pub.dev/packages/flutter_litert . Its two native runtimes may be large relative to a TinyAI model: use the APK measurement before recommending it for any production app.
