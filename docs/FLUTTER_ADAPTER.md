# Flutter TinyAI reference adapter — experimental

Location: `packages/tinyai_flutter`. This is a reusable Dart wrapper around `tflite_flutter:0.12.1`, **not** an Android/iOS device-certified feature.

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

**Licenses:** upstream `tflite_flutter` Apache-2.0; the selected model, data, runtime and native binaries must each be reviewed. Android and iOS host min SDK/OS settings, privacy, and native library size must be checked with a real consumer build before production reuse.

The package tests have an injected fake backend. A green Flutter unit test **does not establish native TFLite inference**. A separate Linux classifier probe executes an actual TensorFlow Lite graph on synthetic spectrograms; it cannot establish Android compatibility or voice accuracy.

The model is <10 MB; the **native inference runtime can be larger than 10 MB**. Record full APK delta, RAM and device latency. If this cost erases the app benefit, prefer a custom native classifier/algorithm or do not integrate.
