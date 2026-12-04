# FastTrack 6.1 — TAI-044 DeepLabV3-MobileNetV2 INT8: E3 Linux circoscritto

**Data:** 2026-12-04. **Decisione:** E0→E3 solo sulla qualità misurata su quattro esempi pubblici originali. Non E4/E5, non benchmark Pascal standard.

## Fonte e dimensioni immutabili

- Fonte NXP per l'identità dell'architettura: [nxp/deeplabv3-imx](https://huggingface.co/nxp/deeplabv3-imx), commit `0c7fa190bf31f82314319a85201e8f79d8937e94`. Il repository contiene la ricetta per scaricare il modello pre-quantizzato originale da TensorFlow Hub, non il peso sotto `original_model` scaricabile direttamente dal repo.
- Fonte binaria original: [TFHub sayakpaul lite-model DeepLabV3 MobileNetV2 dm05-int8](https://tfhub.dev/sayakpaul/lite-model/deeplabv3-mobilenetv2_dm05-int8/1/default/2?lite-format=tflite), modello di **1.006.324 B** SHA-256 `e993b00474b75da6b424da30bc1e548305b397ea43a8facf20365c06165123ab`.
- CPU originale TFLite INT8, input RGB 513×513 con normalizzazione verso [-1,+1], 21 classi per pixel.
- Pagina originale [PASCAL VOC2007 examples](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/segexamples/index.html) SHA-256 `f1c214810bcd5abb3dbca66b29a8b2a7896071322026ec0c29b3d2df0daea87a`; le etichette sono maschere `P` indicizzate 0..20/255 (void escluso), mai generate dalle predizioni.

## Quattro prove effettive

| Immagine | IoU medio classi primo piano |
|---|---:|
| `000661.jpg` / `000661_class.png` | 0,065995 |
| `004707.jpg` / `004707_class.png` | 0,150379 |
| `006585.jpg` / `006585_class.png` | 0,477895 |
| `006004.jpg` / `006004_class.png` | 0,439014 |

**Media non pesata per immagine del foreground mIoU = 0,283321**; gate predefinito della prova = ≥0,25. Due immagini hanno qualità molto bassa; non nasconderle. Le singole maschere e immagini hanno hash SHA-256 individuali nel registro canonico, e i risultati per classe nel report JSON del workflow.

[Run eseguito PASS su HEAD `d4c2ffae87530bc9226dc2f6668378b0947ebc05`](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47337563649). [Script originale](../scripts/fasttrack61_deeplabv3_voc_int8.py); [workflow concorrente](../.github/workflows/fasttrack61-parallel-original-int8.yml).

## Limitazioni e separazione

Il test usa **quattro esempi del sito VOC2007 indicati come esempi di training**, quindi NON dimostra un insieme di validazione indipendente né il mIoU pubblicato da TensorFlow Model Zoo, né prestazioni generalizzabili. Le classi con IoU 0 restano nei risultati. Il solo peso quantizzato è stato misurato (1.006.324B; le librerie native e l'integrazione dei nomi classe sono fuori dal peso), non un APK. Le licenze del modello e delle fotografie per la redistribuzione commerciale non sono approvate. Nessun dispositivo Android fisico, E4, E5 o app consumer è testato. Source/metriche E3 non sostituiscono quality gate per l'adozione prodotto.

**Il risultato parallelo per TAI-007 YAMNet INT8 è negativo**: original Google Cat WAV punteggio Cat 0,628906, silenzio 0,71875. Il modello si esegue ma il frontend log-mel di laboratorio non riproduce le caratteristiche originali, pertanto E0 HOLD; non sostituire col TAI-034 float32.

**Coorte TinyAI congelata:** 52 ID, 17 E0, 0 E1, 1 E2 HOLD, 34 E3, zero E4/E5.
