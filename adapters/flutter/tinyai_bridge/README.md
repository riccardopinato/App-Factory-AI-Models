## TAI-052 — stile fotografico IA offline, due modelli originali

L'adapter esegue davvero i due checkpoint E3 **Magenta Arbitrary Style Transfer**: prima calcola l'embedding della fotografia di riferimento a 256×256, poi applica lo stile alla fotografia originale a 384×384. Produce un PNG 384×384. Non è un generatore text-to-image.

Acquisire i due asset originali SHA256 (non committati nel repo):

```bash
python3 -m scripts.prepare_e3_style_pack --output-dir build/e3-app-packs
```

Dopo aver verificato i diritti di distribuzione, copiarli nella cartella assets dell'app Flutter e caricarli con rootBundle.

```dart
final ai = TinyAiBridge();
final predict = await rootBundle.load('assets/tinyai/magenta_arbitrary-image-stylization-v1-256_int8_prediction_1.tflite');
final transfer = await rootBundle.load('assets/tinyai/magenta_arbitrary-image-stylization-v1-256_int8_transfer_1.tflite');
await ai.openStyleTransfer(
  predictionModel: predict.buffer.asUint8List(predict.offsetInBytes, predict.lengthInBytes),
  transferModel: transfer.buffer.asUint8List(transfer.offsetInBytes, transfer.lengthInBytes),
);
final png = await ai.stylize(
  contentImage: await contentFile.readAsBytes(),
  styleImage: await styleFile.readAsBytes(),
);
await ai.close();
```

Il modello e l'elaborazione sono locali, CPU, senza rete. Nessuna garanzia di qualità estetica universale né E4 (test Android fisico non effettuato). La compilazione Android e la legalità di ridistribuzione dei pesi sono gate separati.

---

# Flutter/Android TinyAI E3 bridge — codice nativo, CPU, zero API cloud

## Batch 03 — altri due E3 tramite lo stesso motore LiteRT

- `TAI-003` Arm MobileNetV3-Small INT8 interno: input torchvision ImageNet RGB center-crop 224, NCHW Float32 normalizzato, output INT8 di classificazione, `data.top5`. Non confondere INT8 interno con interfaccia INT8.
- `TAI-044` DeepLabV3 MobileNetV2 INT8: immagine 513×513 con normalizzazione e quantizzazione secondo metadata, output `data.categoryMask` 513×513, classi 0–20 PASCAL VOC. Non è automaticamente una maschera alpha o un ritaglio scontornato.

```bash
python3 -m scripts.prepare_e3_litert_pack --model-id TAI-003 --output-dir build/e3-app-packs
python3 -m scripts.prepare_e3_litert_pack --model-id TAI-044 --output-dir build/e3-app-packs
```

Entrambi richiedono validazione su dispositivo Android e diritti di distribuzione prima dell'uso commerciale. Per ogni nuova app, scegliere solo l'adapter funzionalmente adatto e NON includere tutti i modelli/runtime nel package.

## Batch 02 — adapter aggiunti per altri due E3 originali

- `TAI-008` MobileNetV2 INT8: `inferImage` restituisce `data.top5` (indice classe e score uint8); la class map `imagenet_labels.txt` è fornita separatamente. La preparazione è RGB 224×224 con center-crop, come nel test originale. Non dichiarare generalizzazione dell'accuratezza.
- `TAI-047` MoveNet Lightning INT8: `inferImage` restituisce `data.keypoints` con 17 punti (x,y,confidence) in coordinate `letterboxed_192x192`, non coordinate originali del sensore. Il preprocessing riprende resize-with-pad a 192×192, input UINT8, output FLOAT32.

Si possono recuperare i due checkpoint *già certificati E3* senza cercare nuovi modelli:

```bash
python3 -m scripts.prepare_e3_litert_pack --model-id TAI-008 --output-dir build/e3-app-packs
python3 -m scripts.prepare_e3_litert_pack --model-id TAI-047 --output-dir build/e3-app-packs
```

Entrambi usano la stessa API Dart `TinyAiBridge.openBundled` o `open`, dopo aver copiato il `model.tflite` nell'app secondo i diritti verificati. La verifica SHA-256 avviene anche su Android. TensorFlow Lite CPU 2.16.1 viene aggiunto al plugin: serve ancora misurare il delta APK *release*.


Plugin `tinyai_bridge` da collegare via dipendenza Flutter locale: copiare **solo** `adapters/flutter/tinyai_bridge/` nella app oppure usare il repository come package Flutter Git con path al plugin.

## Sei adapter implementati

- `TAI-015`: Hand Landmarker, output `data.hands` con landmark x/y/z normalizzati.
- `TAI-034`: YAMNet MediaPipe Audio Classifier, `data.windows` no: l'output è `windows` direttamente, con timestamp, categorie e score. Solo mono Float32 PCM 16 kHz, 0.975–60 sec.
- `TAI-035`: BlazeFace short-range, output `data.faces`, bbox pixel e score, non riconoscimento identità.
- `TAI-036`: MobileNetV3 Image Embedder, output `data.embeddings`, vettori numerici.
- `TAI-043`: Selfie Segmenter, output `data.categoryMask` Uint8List + maskWidth/maskHeight; maschera classi, non un'immagine composta.
- `TAI-048`: Pose Landmarker Lite, output `data.poses` con landmark x/y/z normalizzati.

`TAI-001` fastText 176 lingue: **non implementato**; richiede libreria C++/JNI compilata e verificata su Android.
`TAI-005` BlazeFace full-range sparse: **non implementato**; il modello richiede il decoder/anchor full-range originario e non deve essere trattato come `TAI-035`.

## Istruzioni rapide

Nella app Flutter:
```yaml
dependencies:
  tinyai_bridge:
    path: ../tinyai_bridge

flutter:
  assets:
    - assets/tinyai/blaze_face_short_range.tflite
```

Dopo aver acquisito il file e valutato la licenza prima di inserirlo nell'APK, copiarlo dal modello originale verificato:
```bash
python3 -m scripts.prepare_e3_app_pack --model-id TAI-035 --output-dir build/e3-app-packs
```
`build/e3-app-packs/TAI-035/model.tflite` → `assets/tinyai/blaze_face_short_range.tflite`.

Nella app:
```dart
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:tinyai_bridge/tinyai_bridge.dart';

final ai = TinyAiBridge();
final modelData = await rootBundle.load('assets/tinyai/blaze_face_short_range.tflite');
await ai.openBundled(
  modelId: 'TAI-035',
  modelBytes: modelData.buffer.asUint8List(modelData.offsetInBytes, modelData.lengthInBytes),
);
final result = await ai.inferImage(await imageFile.readAsBytes());
final faces = (result['data'] as Map)['faces'];
await ai.close();
```

**Senza asset in APK:** l'app può invece copiare il checkpoint originale in `Context.filesDir` con codice Android specifico dopo aver validato licenza/permessi e chiamare Dart `open(modelId: ..., modelPath: ...) `. Un file arbitrario all'esterno di `filesDir` viene rifiutato. Il runtime non effettua mai download e non richiede Internet/microfono/camera: la app controlla la propria acquisizione dei dati.

## Sicurezza e limiti

- Strict SHA-256 e byte-count hardcoded per i sei E3 originali, ricontrollati ad ogni apertura; niente modelli sostituiti silenziosamente.
- Runtime CPU, job inferenza su executor dedicato, `close()` rilascia la task.
- Solo Android e solo input immagine statica / PCM preregistrato; no streaming camera, nessun job iOS.
- File pesi di terzi non committati nel repository. MediaPipe Tasks vision e audio pin versione `0.10.21`; runtime/APK delta da misurare nell'app.
- Licenza modello e redistribuzione **non automaticamente approvate** dal livello E3.
- E4 richiede build APK ARM64 realmente eseguita, test fisico, latenza/RAM/16 KB. La compilazione Java/Kotlin e unit test Flutter sono gate tecnici distinti.

Non usare questo plugin come dipendenza di produzione in una app pubblica finché non sono completati build Android, test su dispositivo e diritti sul modello specifico.
