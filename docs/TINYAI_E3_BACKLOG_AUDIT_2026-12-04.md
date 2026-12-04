# TinyAI — audit dei 12 candidati ancora sotto E3 (4 dicembre 2026)

**Decisione:** nessuna nuova promozione automatica. L'audit identifica test eseguiti, fallimenti e gate misurabili; non cambia i gradi, non scarica o redistribuisce pesi e non modifica app consumer.

**Source of truth:** `registry/MODELS.json` a `main@02a64a17ec82e65ff2809c65a8bdd33a4640ad04`; 52 record = **40 E3 / 1 E2 / 11 E0**, E4/E5 zero. Factory bootstrap `App-Factory-Core@814302aedbe1c2de8b7890b7a901ecb7211ef47e`, CURRENT Master v27 / Index v31 / Registry v2.

## Evidenze sperimentali decisive, già eseguite

1. **TAI-030 VAD (E2):** modello e manifest ESPHome esatti **34.701 B**, SHA binario `7aa4db6d5fb7c5358609f6931e7847d303c16a43d178638bc14104f50d7eff5f`. Frontend C originale, streaming CPU. [Head-to-head #47150350043](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47150350043) stessa PCM 16kHz: **4/9 errori** (tre false negative su `no` ai gain correlati, un falso positivo `silence` al gain 1), contro **0/9** per TAI-002 Silero. Nove condizioni derivano da **tre WAV**, non nove speaker indipendenti. **HOLD:** non correggere le etichette o le soglie dopo aver visto il test. Next: corpus naturale indipendente con rumore/musica/silenzio e soglie scelte prima del holdout; valutare se il modello specifico meriti ulteriori tentativi dato TAI-002 E3.
2. **TAI-020 autoencoder INT8 (E0):** [due veri training train/validation subject-disjoint #47346169484](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47346169484). Originale UCI HAR, train only WALKING, soglia selezionata **senza usare i test subjects**. `compact` pack **83.427 B**, holdout F1 **0,848175**, recall anomaly **0,744186**, false alarm **0,052419**; `wide` pack **140.768 B**, F1 **0,828910**, recall **0,713586**, false alarm **0,040323**. Gate preesistente: F1 ≥0,85, recall ≥0,85, false alarm ≤0,20; nessuno passa. Un risultato precedente arrivava a recall 0,833129, comunque sotto soglia. Next: nuove architetture/feature addestrate **senza leak**; preferire valutazione su nuova coorte, non tuning sul test ufficiale; non confondere "altra attività UCI HAR" con un'anomalia reale Android.
3. **TAI-007 YAMNet INT8 (E0):** [test effettivo Google frontend + checkpoint comunitario #47349464937](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47349464937). Originale source revision Hugging Face `43178fa4e1adb03a3a108bf5453061e89f8de89c`; binary SHA256 `d6f508a6a5cb9926f3e5d6fb20d21e2127c3d9eff42c37cf8e8b4c1f5c2b1948`; pack modello+mappa 521 classi **4.066.768 B**; frontend YAMNet Google originale da commit `bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd`. Su WAV Google `Cat`, cat score **0,53125** e rank **143**; su silenzio cat score **0,71875** e rank **9**; margine sul controllo più forte **−0,1875**. Gate qualità **FAIL**. Next: verificare conversione/calibrazione INT8 di un checkpoint diverso e valutare un corpus bilanciato audio reale e class-map originale; non attribuire E3 al file solo perché il grafo esegue.

## Tutti i 12 candidati non E3: decisione operativa

| ID | Livello | Blocco specifico | Prossima decisione | Priorità |
|---|---|---|---|---|
| TAI-030 microWakeWord V2 VAD | E2 | False negative su parole udibili e false positive su silenzio; TAI-002 Silero già E3 | Nuovo benchmark indipendente prima di considerare un ulteriore tentativo E3 | P1 verifica, HOLD |
| TAI-020 autoencoder INT8 | E0 | Holdout genuino fallisce F1/recall prefissati | Un nuovo esperimento con architettura diversa e soglie fissate su validation, test indipendente | P1 ricerca |
| TAI-007 YAMNet INT8 | E0 | Il checkpoint quantizzato supera il cap dimensionale ma fallisce semantica Cat-vs-controls | Correggere/risostituire il vero checkpoint/calibrazione, poi benchmark originale audio | P1 ricerca |
| TAI-009 PP-OCRv4 detection+recognition | E0 HOLD | Detector **4.923.617 B** + English recognizer **7.826.541 B** = **12.750.158 B**, esclusi dizionario/runtime: >10.000.000 B | Cambiare architettura o modello e misurare pack COMPLETO | P2 HOLD |
| TAI-028 PP-OCRv4 recognizer | E0 HOLD | Variante cinese verificata con asset **10.966.951 B** prima di dizionario/runtime; English recognizer è già distinto in TAI-037 E3 | Solo una nuova variante realmente diversa e sotto cap merita ID/promozione | P3 duplicato/size |
| TAI-011 TinyStories 1M/3M quantized family | E0 | I due modelli specifici TAI-016 e TAI-017 risultano già E3; la famiglia non è un terzo checkpoint | Non duplicare il livello; registrare solo nuovo checkpoint originale distinto | P3 |
| TAI-022 TinyML fall detector | E0 HOLD | Safety-relevant, dataset e falsi negativi indipendenti device-specific assenti | Non promuovere su esempi sintetici senza valutazione reale | P3 |
| TAI-024 ultra-pruned NMT / neural dictionary | E0 HOLD | Nessun vero encoder-decoder traduttivo completo con pesi + tokenizzazione <10MB; SentencePiece da solo è tokenizer | Confermare coppia di lingue, checkpoint originale, qualità BLEU/chrF su holdout | P3 |
| TAI-042 Piper x_low TTS | E0 HOLD | Non dimostrato pacchetto completo sotto 10MB con voice weights, fonemizzatore e config | Misurare un checkpoint specifico davvero completo, poi audio intelligibility | P2 ricerca |
| TAI-049 MobileFaceNet INT8 | E0 | Nessun esatto checkpoint INT8 autentico <10MB con licenza e test di coppie indipendenti | Solo benchmark consentito con dataset pubblico appropriato, no biometria consumer automatica | P2 cautela privacy |
| TAI-050 Google Lyra | E0 | Encoder+decoder, pesi/codec e dimensione/qualità end-to-end non verificati | Acquisire pack bidirezionale e benchmark intelligibility/bitrate | P3 |
| TAI-051 Meta EnCodec ultra-light | E0 | Variante "ultra-light" e complete weights+runtime <10MB non identificati | Solo checksum/checkpoint e roundtrip audio autentici prima di test E3 | P3 |

## Scelta per il prossimo lotto

**Non è corretto promuovere nessuno oggi.** Due modelli sono prossimi *come stato dei test* ma non come qualità:
- `TAI-020`: dati/dataset, pipeline INT8, provenienza e holdout già esistono; il problema è il richiamo delle anomalie. Un nuovo modello architetturalmente diverso, con schema e gate congelati, è un esperimento legittimo.
- `TAI-007`: esiste un pack completo quantizzato sotto il limite; va sostituito o validato un checkpoint realmente discriminante, senza riutilizzare i risultati FLOAT32 di TAI-034.

`TAI-030` ha il percorso più corto verso un ulteriore benchmark, ma una penalizzazione funzionale evidente rispetto a Silero: evitare di inseguire la promozione per mera numerica del catalogo. `TAI-011` e `TAI-028` non meritano risorse se rappresentano solo duplicati.

**Regola di promozione:** artifact e SHA fissati, modello distinto, pack originale <10.000.000 byte incluse risorse non-runtime obbligatorie, inferenza positiva/negativa riproducibile, holdout genuino, qualità sufficiente al task e dichiarazione chiara dell'ambito Linux. Confronti E3 non implicano Android E4, integrazione E5, rights clearance o generalizzazione.
