# App Factory AI Models — personal TinyAI library

Catalogo permanente per modelli ultraleggeri: **meno di 10.000.000 byte** per pesi e asset necessari. Il runtime nativo e il delta APK sono conteggiati separatamente.

## Catalogo verificato al 4 dicembre 2026

**52 voci correnti**: 11 E0, 0 E1, 1 E2 HOLD, **40 E3** limitati a verifiche Linux CPU. **E4/E5: zero**. Il precedente conteggio a 37 voci appartiene alla fase storica Fast Track 4.8, non allo stato attuale.

- [Catalogo navigabile](docs/CATALOG.md) e [registro canonico con SHA-256](registry/MODELS.json).
- [Fast Track IA 4.3 — verifica incrementale e nuovi modelli Google](docs/FASTTRACK43_INCREMENTAL.md).
- [Silero VAD e Model2Vec, E3 Linux circoscritti](docs/FASTTRACK43_BATCH01.md).
- [microWakeWord V2 — sorgente e grafo](docs/FASTTRACK43_BATCH02.md).
- [microWakeWord nuove varianti e TFLM person detector HOLD](docs/FASTTRACK43_BATCH03.md).
- [Proposte e conservazione storica](docs/CATALOG_POLICY.md).
- [Fast Track IA 4.7: prove reali YAMNet e BlazeFace (E3 circoscritti)](docs/FASTTRACK47_REAL_FUNCTIONAL.md).
- [Nuova roadmap Fast Track IA 4.8 — quattro corsie parallele, 37 ID, coorti e gate E3/E4](docs/FASTTRACK48_PARALLEL_CERTIFICATION_ROADMAP.md) · [Queue machine-readable](reports/FASTTRACK48_PARALLEL_QUEUE.json).
- [Fast Track IA 4.9 — consolidamento e certificazione dei 52 modelli](docs/FASTTRACK49_CERTIFICATION_FREEZE.md) · [Matrice completa dei gap e prove registrate](reports/FASTTRACK49_CERTIFICATION_MATRIX.json).
- [Roadmap reale](docs/ROADMAP.md).

I controlli GitHub Actions analizzano quali modelli, script condivisi o workflow sono cambiati. **Modelli già verificati e invariati non vengono ripetuti automaticamente.** L'audit del catalogo si esegue sempre; è possibile una regressione completa manuale. Pesi di terzi mai committati nel repository.

YAMNet ufficiale da 4,13 MB (I/O float32) e BlazeFace FP16 da 230 KB sono ora **E3 soltanto sui loro due test Linux CPU con input reali e negativi fissati da SHA-256** (miagolio vs silenzio, ritratto con 1 volto vs immagine bianca). MobileNetV3-Small image embedder da 4,12 MB (I/O float32) è **E3 limitato** su due fotografie originali Google, sei trasformazioni e un confronto negativo fra fotografie distinte, con [CI eseguita](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47112387734). **Non** equivalgono a varianti INT8 né a benchmark di accuratezza generale. Licenze dei singoli pesi, test Android/iOS, dati diversi dalle fixture e distribuzione commerciale restano non certificati.

Il runtime Flutter sperimentale precedentemente misurato aggiungeva circa 43,56 MB a un APK *debug* senza pesi. Serve un adapter CPU-only più piccolo, il delta ARM64 release, diritti su tutti i componenti e test fisici prima di riutilizzare i modelli in app.

**Factory baseline**: App-Factory-Core `44bdca48b0c27ee4692780ff666102dac2221b2b`.

**MobileNetV2 INT8 (TAI-008)**: variante originale Google Coral da 3,605,643 byte con etichette e inferenza reale sul campione Google Coral, E3 strettamente limitato; qualità generalizzata e licenza dei pesi ancora da verificare. [Lotto](docs/FASTTRACK43_MOBILENETV2.md).

**Fast Track IA 4.4:** [triage dei 23 candidati E0](docs/FASTTRACK44_E0_INTAKE.md), senza ripetere verifiche su donor invariati. [Report JSON](reports/FASTTRACK44_E0_23_TRIAGE.json). Hand Landmarker FP16 TAI-015 E3 circoscritto: immagine originale Google con 2 mani e 21 landmark ciascuna, immagine vuota con 0 mani. Licenza e Android ancora aperti.

**Runtime Android laboratorio:** [benchmark ARM64 release CPU-only](docs/ARM64_CPU_RUNTIME_BENCHMARK.md) e [misure JSON](reports/ARM64_CPU_TFLITE_2026-12-03.json). Delta APK +3,592,554 byte rispetto a Flutter release ARM64 base, senza GPU; inferenza fisica E4 e compatibilità 16KB non ancora verificate. Il benchmark pesante si avvia manualmente solo quando necessario.

**PaddleOCR intake:** [detector TAI-027 e riconoscitore inglese TAI-037](docs/FASTTRACK44_PADDLE_OCR.md) — misure complete e vincoli di licenza prima di qualunque livello superiore a E0.

**PP-OCRv4 anche con inferenza CPU di grafo:** [TAI-027 4.923.617 B e inglese TAI-037 7.826.541 B](docs/FASTTRACK44_PADDLE_OCR.md), entrambi E1 senza inferenza; pacchetto combinato TAI-009 12.750.158 B è HOLD oltre 10MB.

**PP-OCRv4 E2:** detector e riconoscitore inglese invocati realmente su immagini di testo generato tramite CPU Paddle 3: [prova sorgente e output](docs/PADDLE_OCR_CPU_INFERENCE.md). Non ancora trascrizione corretta, OCR completo o Android.

**ELF nativo a 16 KB (non ancora APK):** [prova del binario reale LiteRT 1.0.1](docs/NATIVE_16KB_AAR_AUDIT.md). AAR Google da 6.487.444 B SHA-256 verificato; tre segmenti ARM64 ELF allineati a 16 KB. ZIP APK, 16 KB Android fisico, inferenza e diritti restano da verificare.

**OCR inglese CTC:** [12 immagini generate riconosciute dopo normalizzazione](docs/PADDLE_CTC_FUNCTIONAL.md), test Linux CPU; fase di promozione E3 limitata in corso, nessuna prova su documenti fotografati.

**Fast Track IA 4.7:** [TAI-034 e TAI-035 E3 Linux CPU limitati, input reali/source fixture SHA-256](docs/FASTTRACK47_REAL_FUNCTIONAL.md). Baseline storica 37 voci, 21 E0 / 1 E1 / 7 E2 / 8 E3 prima della Wave 1; E4/E5 zero. Licenze e Android in HOLD.

**Fast Track IA 4.8, prima verifica:** [TAI-036 E3 su due immagini originali (sei positivi, una coppia negativa reale)](docs/FASTTRACK48_WAVE1_RESULTS.md); 37 voci, 21 E0 / 1 E1 / 5 E2 / 10 E3, E4/E5 zero. [PR e CI](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47112387734). OCR detector TAI-027 raggiunge E3 solo su una immagine publisher/bianco; audio e TinyStories rimangono in HOLD.

**PP-OCRv4 detector TAI-027:** [prova DB su immagine demo originale, 32 contorni candidati vs 0 blank](models/TAI-027.md); SHA256 pack completo, source e sample fissati, CI [PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47113203270). Senza annotazioni ground truth dei contorni, accuratezza o OCR integrato, diritti e Android.

## Fast Track IA 5.0 — Functional Parallel Certification

52 modelli mantenuti nel registro unico, assegnati automaticamente a sei famiglie (vision, audio, text, OCR, generative, sensor). [Mappa delle corsie, criteri e stato](docs/FASTTRACK50_FUNCTIONAL_PARALLEL_CERTIFICATION.md) · [Matrice machine-readable dei 52 candidati](reports/FASTTRACK50_FUNCTIONAL_LANES.json). Job CI indipendenti, audit centralizzato e nessuna promozione senza evidenze.

**TAI-041 eSpeak NG (E3 limitato Linux):** mini pack italiano/inglese di 1.137.357 byte di dati, C engine originale compilato, quattro WAV bit-identici all'installazione completa. Sintesi non neurale, qualità percettiva/Android/licenze non certificati. [Prova Batch 04](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47216825556).

**TAI-026 English SMS antispam (E3 Linux narrow only):** 705637 B, SHA256 5acaea12ccdf8bd045e6a41bb4e669ed3fe5e3039197ebafca0445ff3abaf2b6, 5160 original pinned UCI SMS and three 1032-item holdouts, F1 0.862–0.936. **Not certified for general spam/email, Italian, Android or commercial integration**. [Technical evidence](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47218237682).

**TAI-025 English movie-review sentiment (E3 Linux narrow only):** 718004 B, SHA256 e59c07ea8162ce7565c5fbd49159c33010d7cd0afd9d591f6ffe212838fbe472, 2000 pinned NLTK movie_reviews and three 500-item holdouts, accuracy 0.814–0.840. **Not certified for general notes, Italian, Android or commercial integration**. [Technical evidence](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47218207670).

**TAI-052 Magenta arbitrary Style Transfer INT8-weight (E3 narrowly scoped Linux):** 2 original TFLite files, 3,113,236B, float32 interface despite int8 internal tensors, four real source×style output images. No mobile/commercial or aesthetic claim. [Original CI](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47221301650).

**TinyStories 1M e 3M, INT8 E3 Linux scope stretto:** pacchetti completi pesi+tokenizer+config 3.385.114 B e 7.179.947 B, SHA256 pinned, generazione reale da tre prompt con top1 originale preservato 3/3 per entrambi, [CI originale](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47227891726). Non sono GGUF, non includono il runtime e non sono approvati per distribuzione commerciale/Android.

**FastTrack 5.6 (4 real E3 Linux donors, one PR):** TAI-012 XGBoost UCI banknote 76,953 B; TAI-018 XGBoost UCI red/white wine 79,617 B; TAI-021 original Google GO/STOP audio TFLite INT8+frontend 33,931 B, 500 real heldout WAV from unseen speakers, F1 0.941; TAI-023 UCI HAR 6-class activity INT8+preprocessing 46,375 B, 2,947 holdout from unseen subjects, macro F1 0.931. TAI-020 autoencoder HOLD due anomaly recall 0.833 < 0.85. [Original model CI](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47231156308). None is a ready Battery Guard/TrailPath, licensed commercial or Android E4 model.

**FastTrack 5.8:** TAI-019 LightGBM E3 **solo UCI 186 rosso/bianco**, 100.485 B, cinque holdout F1 ≥0,9951 e ROC AUC ≥0,9974, [prove originali](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47306134700). Rimanenti 11 E0 dopo gli E3 circoscritti di RNNoise, MobileNetV3 Small INT8 e DeepLabV3 MobileNetV2 INT8; le famiglie duplicative e i modelli senza checkpoint originale, licenza o benchmark non diventano E3 automaticamente. [Audit originale 21 candidati](docs/FASTTRACK58_ALL21_E0_RESULTS.md).

**FastTrack 6.0 — TAI-038 RNNoise certificato E3 Linux limitato:** [benchmark su 8 voci registrate × 2 rumori per voce](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47327305192), 15/16 guadagni SI-SDR positivi, mediana +12,4445 dB. Pesi originali 3.544.320 B; pacchetto Linux conservativo pesi+libreria+eseguibile 7.339.208 B. Non equivale a prova Android, qualità del rumore ambientale naturale, diritti commerciali o E4/E5. [Rapporto di certificazione](docs/FASTTRACK60_RNNOISE_E3.md).

**FastTrack 6.0 — TAI-003 MobileNetV3 Small interno INT8 E3 Linux limitato:** [inferenza originale](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47328038797), checkpoint Arm 2.952.376 B, 2 foto originali di cani correttamente classificate top5 e controllo bianco. **I/O float32 in ingresso, quantizzazione INT8 interna e logit INT8**: NON completamente INT8 I/O; no E4/E5. [Rapporto di certificazione](docs/FASTTRACK60_MOBILENETV3_INT8_E3.md).

**FastTrack 6.1 — TAI-044 DeepLabV3-MobileNetV2 INT8 E3 Linux limitato:** [inferenza originale](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47337563649), modello TensorFlow Hub 1.006.324 B, quattro immagini PASCAL VOC2007 originali con maschere di classe, IoU medio foreground 0,283321 (soglia minima del test 0,25). **Non** certifica mIoU su VOC intero o accuratezza di produzione; due immagini sono inferiori a 0,16. YAMNet INT8 TAI-007 **E0 HOLD**, perché non separa miagolio da silenzio con il frontend di prova. [Rapporto E3](docs/FASTTRACK61_DEEPLABV3_E3.md).

**FastTrack 6.2 — TAI-039 DTLN due-stage quantized E3 Linux circoscritto:** 2 originali vocali SHA-pinned, 3 rumori aggiunti per voce, 6/6 guadagni SI-SDR positivi (+4,36...+16,85dB), elaborazione originale recurrent 512/128 con ritardo fisso architetturale 384 campioni; modello completo due file 1.027.232B, hash pack registrato. [CI originale PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47339029076). **Non** certifica rumore naturale, Android, diritti commerciali o E4/E5. [Prova e limiti](docs/FASTTRACK62_DTLN_E3.md).

**FastTrack 6.3 — TAI-040 DeepFilterNet3 originale E3 Linux circoscritto:** checkpoint+config originali **8.716.140B** dal publisher SHA256 verificato, inferenza 48kHz completa (PyTorch+libDF DSP originale), 6/6 miglioramenti SI-SDR su due originali vocali con rumore aggiunto sintetico da +7,38 a +19,65 dB. [CI originale PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47342910382). **Non** certifica rumore ambientale naturale, il runtime Android entro10MB, licenza commerciale o E4/E5. [Rapporto e limiti](docs/FASTTRACK63_DEEPFILTERNET3_E3.md).

**FastTrack 6.4 — TAI-010 YOLO11n e TAI-014 YOLOv8n INT8 E3 Linux circoscritti:** file TFLite prodotti da checkpoint originali SHA-pinned del publisher, originali COCO8 train 4 per PTQ INT8 e COCO8 val 4 separati per la misura mAP; YOLO11n 2.835.657B, mAP@50 0,568857 e mAP@50:95 0,350164; YOLOv8n 3.280.355B, mAP@50 0,609268 e mAP@50:95 0,367699. Input/output **float32**, INT8 interno, non completo I/O INT8. [CI originale PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47343617151). **Entrambi restano catalog_status HOLD per licenze Ultralytics AGPL/Enterprise, no commercial rights / Android E4 / consumer E5.** [Report](docs/FASTTRACK64_DUAL_YOLO_INT8_E3.md).

**FastTrack 6.6 — TAI-005 MediaPipe BlazeFace sparse full-range float16 originale E3 Linux, variante distinta da TAI-035 short-range:** checkpoint Google SHA-256 `2c3728e6...`, **676.746B**, esattamente lo stesso file nel wheel MediaPipe 0.10.21; CPU full-range legacy FaceDetection detect 1/1 immagine portrait.jpg ufficiale, confidence 0,914595, e 0/2 controlli sintetici senza volto. [CI originale PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47347072761). No benchmark su volti diversi, diritti commerciali, Android E4 o consumer E5. [Rapporto](docs/FASTTRACK66_FULL_RANGE_FACE_E3.md).

**FastTrack 6.7 — TAI-006 microWakeWord originale ESPHome V2 sperimentale «Choo Choo Homie» E3 Linux circoscritto:** 62.562 B di pesi+manifest, SHA256 esatti e source commit immutabile. Frontend C originale, TFLite ricorrente, **2/3 positivi sintetici espeak-ng** riconosciuti e **0/5 falsi trigger** su brevi controlli negativi. Quattro modelli experimental di upstream provati in parallelo: anche Hey Peppa Pig supera il gate ristretto ma non si duplica nel catalogo; Hey Home Assistant e Okay Computer falliscono. [CI originale PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47349188778). **Publisher: experimental, minimally trained, unsupported → catalog_status HOLD. Non sono prove di reali speaker, FAR/h, Android E4 o consumer E5.** [Report](docs/FASTTRACK67_MICROWAKE_EXPERIMENTAL_E3.md).
