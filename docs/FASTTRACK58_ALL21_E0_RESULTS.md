# FastTrack 5.8 — original 21 E0, stato verificato 04/12/2026

**Factory baseline** `riccardopinato/App-Factory-Core@814302aedbe1c2de8b7890b7a901ecb7211ef47e`, Master v27, Golden Index v31. Registro congelato 52 ID; coorte iniziale **21 E0**. [PR cumulativa #68](https://github.com/riccardopinato/App-Factory-AI-Models/pull/68).

## Risultato concreto, non promesse di certificazione

- **TAI-019 → E3 Linux CPU limitato alla classificazione UCI-186 rosso vs bianco**: LightGBM 100.485 B verificato SHA256 `37bd5a20ca2602c23ed4751f8815bb2d102fc3bc4942a60283a8d14fc98ca135`; originale UCI SHA `3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4`. 5 holdout disgiunti per split, 1.625 righe ciascuno, 5 checkpoint salvati/ricaricati, F1 minimo 0,995110, AUC minimo 0,997487. [Run originale PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47306134700).
- **TAI-003**: URL tentativo original INT8 MobileNetV3 Small classifier 404; TAI-036 E3 riguarda un embedder FLOAT32 differente. E0.
- **TAI-007**: URL tentativo original YAMNet INT8 404; TAI-034 E3 è FLOAT32 e non dimostra conversione INT8. E0.
- **TAI-044**: URL tentativo checkpoint publisher segmentation 403 (non prova inesistenza); manca variante MobileNetV2 INT8 identificata e benchmark pixel-masked IoU. E0.
- **TAI-049**: URL archivio InsightFace risponde 200, ma non identifica un checkpoint MobileFaceNet INT8 verificato sotto 10 MB né prove genuine di face-pair verification. E0.

## I 20 modelli ancora E0: ragioni specifiche

| ID | Gate bloccante / perché non falsificare E3 | Priorità pratica |
|---|---|---|
| TAI-003 | Classificatore MobileNetV3-Small INT8 esatto non trovato, non confondere con embedder E3 TAI-036 | Alta |
| TAI-005 | Famiglia Face Detection, donor BlazeFace TAI-035 già E3; serve wrapper/postprocess completo distinto | Bassa: evitare doppione |
| TAI-006 | Famiglia microWakeWord, figli TAI-029–032 già catalogati; niente E3 per categoria generica | Bassa: evitare doppione |
| TAI-007 | YAMNet INT8 originale specifico assente nel percorso esaminato; originale float32 TAI-034 non equivale | Alta |
| TAI-009 | PP-OCRv4 end-to-end con detector, riconoscitore e dizionario; somma <10MB ed effettiva accuratezza OCR | Media |
| TAI-010 | YOLO11n INT8 originale + dimensione+annotazioni mAP; AGPL/Enterprise da valutare | Media |
| TAI-011 | Famiglia TinyStories: TAI-016 e TAI-017 già E3, non esiste un terzo modello canonico | Bassa: evitare doppione |
| TAI-014 | YOLOv8n INT8; AGPL/Enterprise e vera valutazione detection | Media |
| TAI-020 | Autoencoder allenato su UCI HAR: recall anomalie 0,833129 sotto gate 0,85, non cambiare soglia sul test | Alta con nuovo set indipendente |
| TAI-022 | Riconoscimento cadute safety-critical, nessun dataset device-specific positivo e falso negativo sicuro | Bassa finché dati reali |
| TAI-024 | SentencePiece è un tokenizer, non un traduttore multilingue neurale completo <10MB | Media |
| TAI-028 | Riconoscitore PP-OCR English già coperto da TAI-037 E3; serve variante realmente nuova | Bassa |
| TAI-038 | RNNoise originale e codice DSP/weights da ricostruire sotto 10MB + test audio clean/noisy | Alta |
| TAI-039 | DTLN due-stage originale non ha superato la qualità: SI-SDR positivo solo 2/6 | Media con revisione DSP |
| TAI-040 | DeepFilterNet checkpoint originale lite e intero runtime DSP non confermati | Media |
| TAI-042 | Piper x_low: assenti voice ONNX+JSON, fonemizzatore e pacchetto completo sotto 10MB | Media |
| TAI-044 | DeepLabV3 MobileNetV2 INT8 con output/eval IoU veri; modello float32 non è originale INT8 | Alta |
| TAI-049 | MobileFaceNet INT8 originale esatto + <10MB, dataset real face pairs senza leakage | Media |
| TAI-050 | Google Lyra checkpoint encoder+decoder e file/runtime completi <10MB, speech quality real | Media |
| TAI-051 | EnCodec ultra-light original weights+runtime e round-trip audio <10MB non provati | Media |

Il fatto che un repository, archivio ZIP o SDK sia raggiungibile non equivale all'esistenza del checkpoint esatto; un report CI che completa inventario è un **PASS del test**, non certificazione E3.

**Nessuna scorciatoia:** E3 richiede checkpoint/artefatto preciso, dimensioni complessive verificate, inferenza dopo ricaricamento e qualità su originali indipendenti pertinenti. Nessuna promozione di categorie/nomi senza modello; nessun Android E4, integrazione E5 o diritti commerciali impliciti.

**Metodo per le prossime wave:** una PR cumulativa per obiettivo coerente, cinque lane indipendenti al massimo, campionamento fonti una volta, nessun riaddestramento dopo modifica documentale, audit cheap prima di GPU/CPU run, isolamento HOLD individuale. Nessuna esecuzione in background continua fittizia.
