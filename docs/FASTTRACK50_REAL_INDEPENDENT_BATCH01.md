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

**Nessun E3/E4/E5 aggiuntivo è previsto da queste sole campagne**, a meno di prova completa con sorgente/pesi/dati/qualità e rivalutazione documentata del singolo modello.
