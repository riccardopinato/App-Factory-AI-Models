# FastTrack 6.6 — TAI-005: BlazeFace Sparse Full Range E3 Linux (2026-12-04)

## Nuovo modello originale, NON duplicato

TAI-035 già certifica **Google BlazeFace short-range float16**, 229.746 byte, SHA256 `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f`.

TAI-005 ha ora un checkpoint **diverso**: **Google BlazeFace sparse full-range float16**, [URL originale GCS](https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/latest/blaze_face_full_range_sparse.tflite), **676.746 byte**, SHA256 `2c3728e6da56f21e21a320433396fb06d40d9088f2247c05e5635a688d45dfe1`. Il contenuto scaricato da Google e il checkpoint nativo `mediapipe/modules/face_detection/face_detection_full_range_sparse.tflite` in `mediapipe==0.10.21` sono stati confrontati via hash SHA256 e sono **byte-identici**. Il modello non deriva da un fine-tuning o duplicazione di TAI-035. Nome precedente **«MediaPipe Face Detection»** mantenuto in `aliases`.

## Prova CPU originale e risultati

[GitHub Actions — prova originale PASS #47347072761](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47347072761), head esatto `eae339eab5845abbd907041b25e9bf43e766f6bd`, [script](../scripts/fasttrack66_full_range_sparse_face.py).

Il modello è stato eseguito con `mp.solutions.face_detection.FaceDetection(model_selection=1)` che usa gli **ancoraggi e il decoder originali del modello full-range**; il wrapper nuovo `mp.tasks.vision.FaceDetector` 0.10.21 non è compatibile con le dimensioni dei tensori di questo modello. Il tentativo con Tasks ha fallito con `TensorsToDetectionsCalculator: num_boxes` e NON è contato come E3. La prova finale usa il vero detector originale full-range. L'originale `portrait.jpg` di Google è verificato da SHA256 `a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e`.

| Evidenza | Misura |
|---|---:|
| Un volto nella foto originale Google, 1024×820 | 1 |
| Confidence rilevata | 0,9145947098731995 |
| Falsi volti su bianco 256×256 | 0 |
| Falsi volti su nero 256×256 | 0 |
| Dimensioni modello completo originale | 676.746 byte |
| SHA256 modello interno = SHA256 GCS originale | Sì |

**Limiti:** una sola foto di una persona e due immagini vuote non misurano il richiamo su volti piccoli/lontani, soggetti diversi, carnagioni, più persone, immagini reali senza volti, occlusioni, falsi positivi in ambienti o video. Nessuna prova ARM64 Android, benchmark latenza/memoria live, installazione in app o diritto di redistribuzione commerciale. Il modello pesa meno di 10MB, ma il runtime MediaPipe e l'APK completo non sono inclusi nella cifra. Questa è certificazione **E3 tecnica Linux limitata**, non E4 o E5.

**Coorte TinyAI:** 52 ID immutati, 12 E0, 0 E1, 1 E2 HOLD, 39 E3 Linux, zero E4/E5.
