# FastTrack 6.0 — TAI-003 Arm MobileNetV3 Small INT8 (E3 Linux circoscritto)

**Decisione:** E0 → E3 per una variante **realmente quantizzata internamente INT8**, non per un classificatore con input/output pienamente INT8 né per accuratezza generale ImageNet.

## Identità dell'artefatto

- **Autore/provenienza:** [Arm/mobilenet-v3-small-int8-litert](https://huggingface.co/Arm/mobilenet-v3-small-int8-litert), revisione immutable `0b9acaaed20112352ee720ad002653930fe98c8b`.
- **File:** `mobilenet_v3_small_android_litert_optimized.tflite`, **2.952.376 byte**, SHA-256 `6a6b1d103220c1c2b45e297c58659b8dad5664850c0234791311ea8de6bfbb6e`.
- **Runtime:** interprete TFLite Linux CPU; input `float32` `[1,3,224,224]` con normalizzazione ImageNet standard, grafo con tensori `int8` interni e uscita logit `int8`. Quindi **non** dichiarare I/O interamente INT8.
- **Test originale eseguito:** [run #47328038797 PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47328038797), head `347d7bdb0b484107a60afff6019c57d7958098be`; [audit generale PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47328039014).
- **Foto #1:** PyTorch Hub `dog.jpg` SHA-256 `f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a`; classi top5 `[258,259,270,257,248]`; gruppo canino incluso.
- **Foto #2:** TensorFlow `YellowLabradorLooking_new.jpg` SHA-256 `d4cb12ea8a768582562e1f1c0c930ea6fc4757f5b66551b986b41498efd75ca1`; top5 `[208,207,176,173,151]`; gruppo canino incluso.
- **Controllo negativo:** immagine bianca elaborata con output finiti; non è una misura dei falsi positivi.
- **Riproducibilità:** [script di inferenza](../scripts/mobilenetv3_small_int8_original_probe.py) e [workflow](../.github/workflows/tinyai-mobilenetv3-int8-original.yml), entrambi realmente eseguiti prima della promozione.

## Confini della certificazione

Questa evidenza dimostra **esattamente**: classificazione top5 di due immagini di cani autentiche con sorgente e checkpoint fissati, inferenza Linux CPU e size gate del modello. Non dimostra benchmark sulle 50.000 immagini ImageNet, accuratezza generale top1, altre categorie, Android, benchmark hardware ARM/NPUs, latenza/energia reali, diritti d'uso commerciale o integrazione consumer. La pagina Arm può riportare dati di benchmark propri: **non** li attribuiamo ai due test del catalogo. Il modello non va confuso con TAI-036, che è un embedder MobileNetV3 float32 diverso.

**Stato:** E3 come donor tecnico Linux **candidate**, non E4/E5 né licenza commerciale approvata. Coorte congelata 52 modelli: con il separato RNNoise E3, **18 E0, 1 E2, 33 E3**.
