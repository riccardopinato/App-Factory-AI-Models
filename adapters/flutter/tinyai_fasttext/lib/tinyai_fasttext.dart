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
      'open', {'bytes': originalFtzModel},
    );
  }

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
