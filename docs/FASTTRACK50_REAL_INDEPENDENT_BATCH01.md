# Fast Track IA 5.0 — sei campagne reali indipendenti (Batch 01)

**Factory baseline**: `b2ccbf651e27dcd27055e1bde00853df1e972a10`. **Repository TinyAI baseline**: `760c1df1d5596864c8d4188fc10d0a216c3d222b`. **Stato iniziale**: 52 modelli (32 E0 / 1 E2 / 19 E3 / 0 E4 / 0 E5).

Questa non è un'altra sola classificazione: la CI `tinyai-ci.yml` avvia **sei job autonomi** con veri download di sorgenti/documenti o inferenze addestrate/CPU; ciascuno installa solo le dipendenze pertinenti e deposita un JSON per famiglia come artefatto GitHub Actions (retention 30 giorni), con console JSON e log consultabili. I processi mantengono lo stesso catalogo e la CI principale di certificazione obbligatoria. Nessuna promozione viene fatta per il solo fatto che il job è verde.

| Corsia | Modello | Prova indipendente | Cosa NON dimostra |
|---|---|---|---|
| Vision | TAI-048 MediaPipe Pose Landmarker Lite (E0) | **Modello Google originale** float16 lite task (~5.8MB), SHA-256 publisher fissato, MediaPipe CPU e due immagini originali + bianco negativo; landmarks 33 per posa | accuratezza su pose annotate, Android, costo completo con runtime |
| Audio | TAI-030 microWakeWord VAD (E2) | Originale ESPHome TFLite e C DSP, reali **yes/no/silence** di TensorFlow Micro a 3 livelli di volume, 9 inferenze streaming indipendenti; conserva gli errori | controllo robustezza su parlanti indipendenti, basso tasso di falsi positivi, E3 automatico |
| Text | TAI-025 fastText sentiment (E0) | NLTK corpus original English movie reviews (2000 etichette) su commit sorgente immutabile, addestramento **vero** modello fastText supervisionato e compressione FTZ, set di test separato | checkpoint preaddestrato ufficiale esistente per TAI-025, qualità su testi non cinematografici, diritti dati |
| OCR | TAI-028 PP-OCRv4 mobile recognizer (E0) | Scarica **archivio publisher PP-OCRv4 cinese** e misura dimensioni/SHA256 di ogni componente con parsing TAR sicuro | inferenza OCR realmente riuscita, modello multilingue italiano, pack completo incl. runtime e dizionario |
| Generative | TAI-016 TinyStories 1M (E0) | Verifica revisione immutabile HF upstream e inventario originale checkpoint/tokenizer con dimensioni quando disponibili | quantizzazione, inferenza testo reale, memorie e runtime |
| Sensor | TAI-018 XGBoost task-specific (E0) | Dataset originale **AI4I 2020** (10.000 campioni, manifattura *sintetica*) da GitHub commit pin; train/test stratificato e vero XGBoost, PR-AUC, F1, dimensione del booster | predittore già adatto a Battery Guard, generalizzazione su dati Android, peso del runtime Android |

## Criteri e verifiche

- Tutte le corsie operano con **frozen cohort 52 ID**; ogni prova legge `MODELS.json` e rifiuta l'ID se il livello E0/E2 atteso non coincide.
- Download con limite dimensionale, HTTPS, host allowlisted; Google MediaPipe pose e immagini originali con SHA-256 attesi; dataset NLTK, PaddleOCR e Hugging Face revisioni/source misurati prima di ogni eventuale pin SHA finale.
- Un modello allenato in CI non diventa il checkpoint originale di un prodotto, e i risultati del benchmark sono **osservazioni di laboratorio**, non metriche generali garantite.
- L'audio VAD rimane bloccato se si attiva sul silenzio o manca il parlato. Le varianti con volume modificato non sono speaker indipendenti.
- CI reali in parallelo `fasttrack50-real-{vision,audio,text,ocr,generative,sensor}`. Un singolo fallimento non nasconde quelli degli altri; correggere la causa ed eseguire una nuova CI prima del merge.

**La promozione di Pose Landmarker Lite a E3 è stata rivalutata dopo la prova originale CPU**, con modello e immagini SHA256 fissati; nessun altro candidato viene promosso dalle sole prove esplorative.

## Risultati realmente misurati (CI dopo correzione runtime)

[GitHub Actions — sei lane reali, run #47141045521](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47141045521). I dati sono JSON stampati dai processi e allegati come sei artefatti indipendenti in Actions (retention 30 giorni).

| Corsia | Modello | Misure | Esito registrato |
|---|---|---|---|
| Vision | TAI-048 MediaPipe Pose Lite | **5.777.746 B**, SHA `59929e1d...`; 2 foto persone originali → **1 posa × 33 landmark ciascuna**, bianco → **0** | **E0→E3**, limitato al runtime Linux MediaPipe Tasks CPU |
| Audio | TAI-030 VAD | 3 registrazioni publisher × 3 volumi = **9 prove**: parlato 3/6 trigger; silenzio 2/3 senza trigger, **4 errori** | **E2 HOLD**, persistente |
| Testo | TAI-025 fastText sentiment | IMDb/NLTK 2.000 recensioni; train 1.500, holdout 500; **accuracy 0,856**, **F1 0,85366**; modello FTZ **700.171 B** vs pesi non compressi **194.790.018 B** | **E0**, prototipo addestrato nel job, checkpoint da pubblicare/versionare e valutazione per Notes ancora assenti |
| OCR | TAI-028 PP-OCRv4 recognizer cinese | TAR **10.977.280 B** SHA `830ea228...`; 3 file inference estratti **10.966.951 B** >10 MB anche senza runtime/dizionario | **E0 HOLD**, supera limite pack |
| Generativo | TAI-016 TinyStories 1M originale | checkpoint PyTorch **48.578.813 B** (LFS SHA `07f9609e...`); peso checkpoint + tokenizer/config **51.943.120 B** | **E0 HOLD**, manca modello quantizzato verificato sotto 10 MB |
| Sensori | TAI-018 XGBoost | Dataset AI4I2020 originale sintetico, **10.000 righe**; test 2.000/positivi 68; PR-AUC **0,682422**, ROC-AUC **0,965511**, precision@0,5 **0,303922**, recall@0,5 **0,911765**, F1 **0,455882**; booster **104.332 B** | **E0**, modello addestrato per macchine industriali; non è il predittore per Battery Guard |

**Provenienza dati:** NLTK `movie_reviews.zip` fissato a commit `550b6625bcef1f2abff2ff770a5a0d272c9c6b2a` SHA `a41211ae...`, sensori `jackquill/ai4i-predictive-maintenance@39c054c6c16d49575d130280624a9b5905901148` CSV SHA `59db4f1d...`; tutti controllati con SHA256 nel codice. TinyStories `roneneldan/TinyStories-1M@31b56c644cc4c1a22fab966be0dff14c8e997b2f`, snapshot API con dimensioni reali `blobs=true`.

**Decisione di ammissione:** TAI-048 è assimilabile ai precedenti E3 MediaPipe Landmarker: esecuzione dell'esatto modello del publisher, SHA asset, positivi reali, negativo sintetico e documentazione della semantica dei 33 landmark. L'E3 indica solo questa **funzionalità dimostrata sul runner**, non accuratezza generale, diritti di distribuzione o Android. Gli altri cinque modelli non passano automaticamente, anche quando il prototipo di addestramento o il download sono riusciti.

**Distribuzione dopo il lotto:** 52 ID immutati = **31 E0, 0 E1, 1 E2, 20 E3, 0 E4/E5**. Il passaggio da E0 a E3 per Pose Lite non rimuove il bisogno di un test E4 su dispositivo fisico.

## Azioni successive misurabili

- **Audio:** confrontare il VAD TAI-030 con TAI-002 Silero VAD già E3 sugli *stessi* WAV e su un corpus con persone e rumori indipendenti, prima di decidere di sostituirlo nel catalogo.
- **Testo:** rendere riproducibili e versionati i pesi FTZ del prototipo, separare un corpus più simile a Notes e rivedere la licenza dei dati.
- **OCR:** cercare riconoscitore PP-OCRv4 specifico più piccolo per lingua e verificare dizionario + runtime prima di E3; la variante cinese scelta non rientra nel cap.
- **Generativo:** identificare una quantizzazione reale 1M sotto 10 MB *incluso tokenizer*, poi solo dopo eseguire generazione con checkpoint esatto.
- **Sensori:** raccogliere dati realmente pertinenti a Battery Guard/Trailpath e metriche temporalmente holdout, evitando dataset industriali sintetici come sostituti.

Lavoro operativo già svolto: ci sono sei job CI reali in parallelo e artefatti JSON; non soltanto un piano di ricerca.
