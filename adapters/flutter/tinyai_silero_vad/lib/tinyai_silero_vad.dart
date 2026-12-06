import 'dart:typed_data';

import 'package:flutter/services.dart';

/// Original Silero VAD ONNX CPU model, E3 Linux scope.
/// No microphone recording; application supplies normalized mono PCM 16 kHz.
class SileroVad {
  const SileroVad({MethodChannel? channel})
      : _channel = channel ?? const MethodChannel('appfactory.tinyai/silero_vad');

  final MethodChannel _channel;

  /// Load exact source file (2,204,103 bytes, fixed SHA-256), without network.
  /// Bundle only after reviewing the upstream weights/distribution terms.
  Future<void> openBundled(Uint8List originalOnnxBytes) async {
    await _channel.invokeMethod<void>('openBytes', {'bytes': originalOnnxBytes});
  }

  /// Detect speech probabilities per 512-sample block (32 ms), with recurrent
  /// state and 64-sample context reset at the start of each call.
  ///
  /// The remainder (<512 samples) is ignored. Mono Float32 PCM only, [-1,+1].
  Future<Map<String, dynamic>> classify(Float32List mono16k) async {
    if (mono16k.length < 512) {
      throw ArgumentError('At least 512 samples at 16 kHz required');
    }
    final result = await _channel.invokeMapMethod<String, dynamic>(
      'classify',
      {'sampleRate': 16000, 'samples': mono16k},
    );
    if (result == null) throw StateError('Silero returned no result');
    return result;
  }

  Future<void> close() => _channel.invokeMethod<void>('close');
}
