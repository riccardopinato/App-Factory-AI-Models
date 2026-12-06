import 'dart:typed_data';

import 'package:flutter/services.dart';

/// On-device CPU bridge for existing App Factory TinyAI E3 source assets.
/// The host app must obtain model files from prepare_e3_app_pack, review
/// redistribution rights, then supply an absolute *app-private* model path.
/// No model is downloaded at runtime. Android only in this iteration.
class TinyAiBridge {
  TinyAiBridge({MethodChannel? channel})
      : _channel = channel ?? const MethodChannel('appfactory.tinyai/e3');

  final MethodChannel _channel;
  static const supportedIds = <String>{
    'TAI-003', // Arm MobileNetV3 internally INT8 ImageNet classification
    'TAI-044', // DeepLabV3 VOC 21-class segmentation
    'TAI-008', // MobileNetV2 INT8 image classification
    'TAI-047', // MoveNet Lightning INT8 pose 17 keypoints
    'TAI-015', // hands
    'TAI-034', // audio
    'TAI-035', // short-range face detection
    'TAI-036', // image embeddings
    'TAI-043', // person segmentation
    'TAI-048', // pose landmarks
  };
  static const blockedIds = <String, String>{
    'TAI-001': 'fastText requires a verified Android JNI runtime.',
    'TAI-005': 'BlazeFace full-range sparse requires its original full-range detector/decoder.',
  };

  /// Loads a source-SHA-pinned model, rejects an unexpected file or unrecognized ID.
  /// Initialization may be relatively expensive. Call outside UI hot paths.
  Future<void> open({
    required String modelId,
    required String modelPath,
  }) async {
    if (blockedIds.containsKey(modelId)) {
      throw UnsupportedError(blockedIds[modelId]);
    }
    if (!supportedIds.contains(modelId)) {
      throw ArgumentError.value(modelId, 'modelId', 'Unsupported TinyAI E3 model');
    }
    await _channel.invokeMethod<void>('open', {
      'modelId': modelId,
      'modelPath': modelPath,
    });
  }

  /// Takes the exact E3 model bytes from a locally bundled Flutter asset,
  /// verifies its publisher SHA-256 on Android, and caches it in app-private storage.
  /// The app is responsible for legally bundling the model.
  Future<void> openBundled({
    required String modelId,
    required Uint8List modelBytes,
  }) async {
    if (blockedIds.containsKey(modelId)) {
      throw UnsupportedError(blockedIds[modelId]);
    }
    if (!supportedIds.contains(modelId)) {
      throw ArgumentError.value(modelId, 'modelId', 'Unsupported TinyAI E3 model');
    }
    await _channel.invokeMethod<void>('openBytes', {
      'modelId': modelId,
      'bytes': modelBytes,
    });
  }

  /// JPEG/PNG/WebP bytes supported by Android BitmapFactory.
  /// Response is typed by `modelId`: detections, landmarks, embeddings or mask.
  Future<Map<String, dynamic>> inferImage(Uint8List encodedImage) async {
    if (encodedImage.isEmpty) throw ArgumentError('Image bytes cannot be empty');
    return _decode(await _channel.invokeMapMethod<String, dynamic>(
      'inferImage',
      {'image': encodedImage},
    ));
  }

  /// Mono 16 kHz, finite float PCM [-1,+1], samples from an audio clip.
  /// Neither records audio nor asks for microphone permissions.
  Future<Map<String, dynamic>> classifyPcm16k(Float32List samples) async {
    if (samples.isEmpty) throw ArgumentError('Audio samples cannot be empty');
    return _decode(await _channel.invokeMapMethod<String, dynamic>(
      'classifyAudio',
      {'sampleRate': 16000, 'samples': samples},
    ));
  }

  Future<void> close() async => _channel.invokeMethod<void>('close');

  Map<String, dynamic> _decode(Map<String, dynamic>? value) {
    if (value == null) throw StateError('TinyAI bridge returned a null result');
    return value;
  }
}
