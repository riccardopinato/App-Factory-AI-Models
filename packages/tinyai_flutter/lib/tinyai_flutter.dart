/// TinyAI: checks exact package evidence before opening the native model.
///
/// Only compatible .tflite models are supported by this adapter.
/// This is NOT a generic fastText / ONNX / GGUF runtime.
library tinyai_flutter;

import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

typedef TinyAiBackendFactory = TinyAiBackend Function(Uint8List verifiedBytes);

/// An explicit interface keeps validation testable without native binaries.
abstract class TinyAiBackend {
  void run(Object input, Object output);
  void close();
}

class _TfliteBackend implements TinyAiBackend {
  _TfliteBackend(Uint8List bytes)
      : _interpreter = Interpreter.fromBuffer(bytes);
  final Interpreter _interpreter;

  @override
  void run(Object input, Object output) => _interpreter.run(input, output);

  @override
  void close() => _interpreter.close();
}

/// A verified, bounded-size, locally loaded TFLite interpreter session.
///
/// External model downloads / license validation / shared package activation
/// are performed before this code is called, not silently by this class.
/// Opening a model performs file IO and hashing. Do not call repeatedly
/// on the UI hot path.
class TinyAiModelSession {
  TinyAiModelSession._(this._backend);

  static const int maxPackBytes = 10000000;
  final TinyAiBackend _backend;
  bool _closed = false;

  /// SHA-256 must come from the trusted, versioned registry/pack manifest,
  /// not from the untrusted file that will be loaded.
  static Future<TinyAiModelSession> openVerified({
    required File modelFile,
    required int expectedBytes,
    required String expectedSha256,
    TinyAiBackendFactory? backendFactory,
  }) async {
    if (expectedBytes <= 0 || expectedBytes >= maxPackBytes) {
      throw ArgumentError.value(expectedBytes, 'expectedBytes',
          'Expected model bytes must be between 1 and 9,999,999');
    }
    if (!RegExp(r'^[a-f0-9]{64}$').hasMatch(expectedSha256)) {
      throw ArgumentError.value(expectedSha256, 'expectedSha256',
          'Expected model SHA-256 must be lowercase 64-digit hex');
    }
    final actualSize = await modelFile.length();
    if (actualSize != expectedBytes) {
      throw StateError('TinyAI model length mismatch');
    }
    final bytes = await modelFile.readAsBytes();
    if (bytes.lengthInBytes != expectedBytes ||
        sha256.convert(bytes).toString() != expectedSha256) {
      throw StateError('TinyAI model integrity verification failed');
    }

    // Hash-to-open window is eliminated: bytes verified here are the same
    // bytes handed to the native interpreter. This only enforces MODEL size;
    // the total multi-asset pack limit is separately enforced by pack_store.
    final factory = backendFactory ?? (Uint8List buffer) => _TfliteBackend(buffer);
    final runtime = factory(bytes);
    return TinyAiModelSession._(runtime);
  }

  /// Inference shapes and data types are task/model specific.
  void run(Object input, Object output) {
    if (_closed) {
      throw StateError('TinyAI session has been closed');
    }
    _backend.run(input, output);
  }

  void close() {
    if (!_closed) {
      _closed = true;
      _backend.close();
    }
  }

  bool get isClosed => _closed;
}
