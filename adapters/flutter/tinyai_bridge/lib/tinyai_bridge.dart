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

  /// Loads BOTH exact original TAI-052 Magenta models. The source-pinned
  /// files must be legally bundled by the application; no network calls.
  Future<void> openStyleTransfer({
    required Uint8List predictionModel,
    required Uint8List transferModel,
  }) async {
    await _channel.invokeMethod<void>('openStyle', {
      'prediction': predictionModel,
      'transfer': transferModel,
    });
  }

  /// Real two-stage CPU arbitrary style transfer. PNG 384x384 returned.
  /// Supply encoded source photo and a distinct encoded reference style photo.
  Future<Uint8List> stylize({
    required Uint8List contentImage,
    required Uint8List styleImage,
  }) async {
    if (contentImage.isEmpty || styleImage.isEmpty) {
      throw ArgumentError('Two non-empty photographs are required');
    }
    final result = await _channel.invokeMapMethod<String, dynamic>(
      'stylize',
      {'content': contentImage, 'style': styleImage},
    );
    final png = result?['png'];
    if (png is! Uint8List) throw StateError('TAI-052 produced no PNG');
    return png;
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
