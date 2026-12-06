import 'dart:typed_data';

import 'package:flutter/services.dart';

/// Existing E3 TAI-001: original compressed fastText LID-176 loaded natively.
/// Runs on-device, no network or language-data collection.
class TinyAiFastText {
  const TinyAiFastText({MethodChannel? channel})
      : _channel = channel ?? const MethodChannel('appfactory.tinyai/fasttext');

  final MethodChannel _channel;

  Future<void> openOriginal(Uint8List originalFtzModel) async {
    if (originalFtzModel.lengthInBytes != 938013) {
      throw ArgumentError('Expected exact original lid.176.ftz size');
    }
    await _channel.invokeMapMethod<String, dynamic>(
      'open', {'modelId': 'TAI-001', 'bytes': originalFtzModel},
    );
  }

  /// Loads EXACTLY one of the source-SHA-pinned E3 fastText compressed
  /// models. The app supplies assets from the pinned artifact or publisher.
  /// TAI-025 is English film-review sentiment; TAI-026 is English SMS spam.
  Future<void> openE3({
    required String modelId,
    required Uint8List modelBytes,
  }) async {
    const sizes = {'TAI-001': 938013, 'TAI-025': 718004, 'TAI-026': 705637};
    if (sizes[modelId] != modelBytes.lengthInBytes) {
      throw ArgumentError('Unexpected fastText E3 model or byte count');
    }
    await _channel.invokeMapMethod<String, dynamic>(
      'open', {'modelId': modelId, 'bytes': modelBytes},
    );
  }

  /// Returns a source task label and its model confidence.
  /// Returns a language code such as "it" or "en" and its model confidence.
  Future<Map<String, dynamic>> identify(String text) async {
    if (text.trim().isEmpty || text.length > 8192) {
      throw ArgumentError('Text length must be 1..8192 characters');
    }
    final result = await _channel.invokeMapMethod<String, dynamic>(
      'identify', {'text': text},
    );
    if (result == null) throw StateError('fastText returned no result');
    return result;
  }

  Future<void> close() => _channel.invokeMethod<void>('close');
}
