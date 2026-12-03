# App Factory AI Models — personal TinyAI library

Catalogo permanente per modelli ultraleggeri: **meno di 10.000.000 byte** per pesi e asset necessari. Il runtime nativo e il delta APK sono conteggiati separatamente.

## Catalogo al 3 dicembre 2026

**42 voci preservate**: 26 E0, 1 E1 HOLD (TFLM Person Detection su runtime Linux standard), **9 E2** (sorgente/pacchetti e test circoscritti), **6 E3** certificati soltanto nelle rispettive prove Linux CPU. **E4/E5: zero**.

- [Catalogo navigabile](docs/CATALOG.md) e [registro canonico con SHA-256](registry/MODELS.json).
- [Fast Track IA 4.3 — verifica incrementale e nuovi modelli Google](docs/FASTTRACK43_INCREMENTAL.md).
- [Silero VAD e Model2Vec, E3 Linux circoscritti](docs/FASTTRACK43_BATCH01.md).
- [microWakeWord V2 — sorgente e grafo](docs/FASTTRACK43_BATCH02.md).
- [microWakeWord nuove varianti e TFLM person detector HOLD](docs/FASTTRACK43_BATCH03.md).
- [Proposte e conservazione storica](docs/CATALOG_POLICY.md).
- [Roadmap reale](docs/ROADMAP.md).

I controlli GitHub Actions analizzano quali modelli, script condivisi o workflow sono cambiati. **Modelli già verificati e invariati non vengono ripetuti automaticamente.** L'audit del catalogo si esegue sempre; è possibile una regressione completa manuale. Pesi di terzi mai committati nel repository.

YAMNet ufficiale da 4,13 MB (I/O float32), BlazeFace FP16 da 230 KB e MobileNetV3-Small image embedder da 4,12 MB (I/O float32) sono stati verificati con SHA256 e inferenza sintetica TFLite Linux. **Non** equivalgono a modelli INT8 generalisti, né a benchmark di accuratezza. Licenze dei singoli pesi, test su dati veri e build Android/iOS rimangono in HOLD.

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

**Gemma 4 / LiteRT-LM (registrazione senza inferenza):** cinque varianti Gemma 4 conservate come E0/HOLD oltre 10 MB (TAI-038–042). Il runtime Flutter e le guide di tuning sono risorse tecniche, non modelli certificati: [valutazione](docs/GEMMA4_LITERT_LM_INTAKE_2026-12-03.md). Nessun runtime LLM o peso multimiliardario è incluso nel repository o nelle app.
