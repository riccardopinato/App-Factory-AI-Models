# TinyAI Silero VAD — adapter Flutter Android ONNX CPU

Modello **originale E3 TAI-002**, già presente nel registro; nessun nuovo training. Questo plugin è **separato** dal bridge MediaPipe/LiteRT, per non aggiungere ONNXRuntime alle app che non usano VAD.

## Recupero modello originale

Dalla radice del repository TinyAI:

```bash
python3 -m scripts.fetch_source_pack --model-id TAI-002 --output-dir build/silero-e3
```

File verificato: `build/silero-e3/assets/silero_vad.onnx`, **2.204.103 byte**, SHA-256 `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`.

Dopo aver verificato i diritti del modello, includere il file come asset Flutter privato oppure distribuirlo separatamente in base alla licenza. Non è incluso nel repository.

```yaml
dependencies:
  tinyai_silero_vad:
    path: ../tinyai_silero_vad
flutter:
  assets:
    - assets/tinyai/silero_vad.onnx
```

```dart
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:tinyai_silero_vad/tinyai_silero_vad.dart';

const vad = SileroVad();
final modelData = await rootBundle.load('assets/tinyai/silero_vad.onnx');
await vad.openBundled(modelData.buffer.asUint8List(modelData.offsetInBytes, modelData.lengthInBytes));
// samples: Float32List of 16 kHz, MONO, normalized [-1,+1], 512 or more samples
final report = await vad.classify(samples);
final probabilities = report['probabilities'] as List;
await vad.close();
```

## Implementazione reale

Il bridge Kotlin ricostruisce la pipeline originale del test E3 Linux: 512 campioni per passo, 64 campioni del precedente blocco come contesto, stato ricorrente ONNX `[2,1,128]`, parametro `sr=16000` `int64`, con input `[1,576]`. La risposta contiene le probabilità di voce per finestra da 32 ms, non una trascrizione. Il modello non ascolta il microfono da solo.

Non confondere il risultato del build Android con una prova sul dispositivo. Questo adapter necessita ancora di validazione ARM64 fisica, prova audio Android originale, RAM/latenza e compatibilità 16KB. Modello MIT verificato, dipendenze/diritti downstream da verificare prima della redistribuzione commerciale.
