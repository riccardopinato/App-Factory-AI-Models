import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tinyai_flutter/tinyai_flutter.dart';

class FakeBackend implements TinyAiBackend {
  int calls = 0;
  bool closed = false;
  @override
  void run(Object input, Object output) => calls++;
  @override
  void close() => closed = true;
}

void main() {
  late Directory temp;
  late File model;
  late Uint8List payload;
  late String digest;
  late FakeBackend fake;

  setUp(() async {
    temp = await Directory.systemTemp.createTemp('tinyai-flutter-test-');
    model = File('${temp.path}/model.tflite');
    payload = Uint8List.fromList(List.generate(80, (n) => n % 17));
    await model.writeAsBytes(payload);
    digest = sha256.convert(payload).toString();
    fake = FakeBackend();
  });

  tearDown(() async {
    await temp.delete(recursive: true);
  });

  test('correct verified bytes open a reusable fake-backed session', () async {
    final session = await TinyAiModelSession.openVerified(
      modelFile: model,
      expectedBytes: payload.length,
      expectedSha256: digest,
      backendFactory: (_) => fake,
    );
    session.run([1], [0]);
    expect(fake.calls, 1);
    expect(session.isClosed, isFalse);
    session.close();
    session.close();
    expect(fake.closed, isTrue);
    expect(session.isClosed, isTrue);
    expect(() => session.run([1], [0]), throwsStateError);
  });

  test('tampering fails before interpreter is created', () async {
    await model.writeAsBytes(Uint8List.fromList(List.filled(80, 77)));
    bool instantiated = false;
    await expectLater(
      TinyAiModelSession.openVerified(
        modelFile: model,
        expectedBytes: 80,
        expectedSha256: digest,
        backendFactory: (_) {
          instantiated = true;
          return fake;
        },
      ),
      throwsStateError,
    );
    expect(instantiated, isFalse);
  });

  test('invalid size and weak hashes fail closed', () async {
    await expectLater(
      TinyAiModelSession.openVerified(
        modelFile: model,
        expectedBytes: 10000000,
        expectedSha256: digest,
        backendFactory: (_) => fake,
      ),
      throwsArgumentError,
    );
    await expectLater(
      TinyAiModelSession.openVerified(
        modelFile: model,
        expectedBytes: payload.length,
        expectedSha256: 'not-a-sha',
        backendFactory: (_) => fake,
      ),
      throwsArgumentError,
    );
  });

  test('length mismatch is rejected', () async {
    await expectLater(
      TinyAiModelSession.openVerified(
        modelFile: model,
        expectedBytes: payload.length + 1,
        expectedSha256: digest,
        backendFactory: (_) => fake,
      ),
      throwsStateError,
    );
  });
}
