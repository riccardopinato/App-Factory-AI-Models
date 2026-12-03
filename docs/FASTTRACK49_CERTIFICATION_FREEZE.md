# Fast Track IA 4.9 — Certificazione dell'intero catalogo esistente

**Ciclo avviato:** 2026-12-03 · **Ambito:** congelamento e consolidamento di 52 ID; nessuna nuova ricerca o ammissione di modelli durante il ciclo. **Factory baseline:** `44bdca48b0c27ee4692780ff666102dac2221b2b`. **TinyAI baseline:** `6189206fc783998b72706ea4333432748c091068`.

## Stato verificato prima delle nuove prove

| Grado | Voci | Significato effettivo |
|---|---:|---|
| E0 | 32 | Proposte, famiglie senza checkpoint/pesi verificati, e casi HOLD |
| E1 | 0 | Sorgente individuata, inferenza non attestata |
| E2 | 1 | Sorgente/grafo verificati parzialmente, campioni reali insufficienti |
| E3 | 19 | Inferenza funzionale circoscritta su Linux CPU, NON qualità generale |
| E4 | 0 | Nessuna prova ARM64 su dispositivo fisico registrata |
| E5 | 0 | Nessuna integrazione consumer certificata |
| **Totale** | **52** | **0** record con diritti commerciali approvati per esatto pacchetto |

**Attenzione:** la fonte di verità per ogni voce è [la matrice machine-readable](../reports/FASTTRACK49_CERTIFICATION_MATRIX.json), derivata senza inferenze speculative dal [registro dei modelli](../registry/MODELS.json); il ciclo non conferisce alcun nuovo grado E3/E4/E5. La presenza di un test Linux positivo NON sostituisce Android, licenze o benchmark indipendenti.

## Quattro corsie di lavoro indipendenti

### Corsia A — 14 E3: benchmark di qualità e ripetibilità
Rinforzare i test reali con dataset rappresentativi indipendenti, confidenza, falsi positivi, metriche appropriate (per OCR CER/WER e layout; audio false accepts/rejects; per vision precision/recall; retrieval mAP; upscaling PSNR/SSIM, artefatti). La matrice assegna un gap di benchmark a ciascuno dei 14 E3. Non riscrivere il livello E3 precedente: è valido soltanto per lo scope certificato.

- **Vision e immagini:** TAI-008, TAI-015, TAI-035, TAI-036, TAI-043, TAI-045, TAI-046, TAI-047. Per FSRCNN/ESPCN ricorda che i due originali x3 sono grafi TensorFlow `.pb`, **non checkpoint INT8**.
- **Audio:** TAI-002, TAI-034, test con audio reale variato e negativi difficili.
- **OCR:** TAI-027, TAI-037, testo non sintetico, lingue supportate, errori e lettura.
- **Testo:** TAI-001, TAI-004, campioni brevi, multilingui e hold-out.

### Corsia B — 1 E1 + 5 E2: risoluzione puntuale dei blocchi
- **TAI-033 E1 (TFLM Person Detection):** inferenza necessaria con MicroInterpreter/runtime nativo compatibile; il precedente runtime TFLite standard non interpreta correttamente il grafo. Non promuovere soltanto perché si importa il modello.
- **TAI-013 E2 (Micro Speech):** audio originali yes/no + negazioni e frontend TFLite Micro da verificare.
- **TAI-029–032 E2 (microWakeWord):** vere registrazioni 16 kHz, frontend e stato streaming equivalente, soglie, falsi positivi e negativi. I test su feature sintetiche non equivalgono a rilevamento wake word.

### Corsia C — 32 E0: completamento o HOLD motivato
Ogni voce richiede checkpoint **preciso** (non solo repository di codice), licenza del file pesi, SHA-256, pack completo **inferiore a 10.000.000 byte**, inferenza rappresentativa e costo runtime separato. Mantieni i blocchi storici: TAI-009 OCR detector+recognizer oltre la soglia per il bundle, TAI-016/017 TinyStories senza checkpoint quantizzato verificato, TAI-038 RNNoise con archivio di trasporto originale oltre il limite di verifica iniziale (non misura dei pesi compatti), TAI-042 Piper x_low privo di bundle idoneo verificato. Non convertire automaticamente un framework o un motore non neurale in un modello neurale certificato.

### Corsia D — Distribuzione, licenze e Android (52 voci)
Nessun E4/E5 senza dispositivo fisico e prova consumer, rispettivamente. Una prova realistica deve registrare per esatto SHA del pacchetto: dispositivo/ABI e sistema Android, comando o app eseguibile, output numerico, latenza p50/p95, picco RAM, impatto APK, peso dipendenze, consumo/batteria se applicabile, input positivi/negativi e regressioni. I diritti dei pesi, delle fixture e degli asset vanno revisionati **prima di integrare nelle app commerciali**. Accesso CI a runner Linux non dimostra l'esecuzione su telefono.

## Controlli implementati ora

- `registry/FASTTRACK49_COHORT_LOCK.json`: 52 ID fissati, blocca ingressi, rimozioni e riordini accidentali. Espandere la coorte richiede una modifica esplicita, separata e revisionata.
- `scripts/fasttrack49_certification.py`: ricostruisce la matrice in modo deterministico, controlla il registry corrente e rifiuta prove/permessi inventati.
- `reports/FASTTRACK49_CERTIFICATION_MATRIX.json`: tutte le 52 schede e i gap individuali. L'evidenza E3 esistente viene conservata.
- Quattro job `fasttrack49-cohort-gates` in parallelo su GitHub Actions: `quality`, `source`, `candidate`, `release`; **sono gate di provenienza e completezza documentale, non nuove inferenze**.
- Test di regressione contro aggiunta di 53° ID, cancellazione/rimescolamento, E3 privo di inferenza/peso, E4 senza telefono e adozione senza licenza.
- Il workflow continua a lanciare **solo** le prove tecniche dei modelli che cambiano, evitando di ripetere inutilmente i test invariati.

## Comandi riproducibili

```bash
python3 scripts/validate_registry.py
python3 -m scripts.fasttrack49_certification --check
python3 -m scripts.fasttrack49_certification --check --lane quality
python3 -m scripts.fasttrack49_certification --check --lane source
python3 -m scripts.fasttrack49_certification --check --lane candidate
python3 -m scripts.fasttrack49_certification --check --lane release
python3 -m unittest discover -s tests -v
```

Per ricalcolare dopo una modifica reale del registro (senza aggiungere ID):
`python3 -m scripts.fasttrack49_certification --write`, poi verificare e revisionare il diff prima della PR. L'output non dichiara da sé alcuna certificazione.

## Primo lotto E3 eseguito

La valutazione di FSRCNN/ESPCN su **due fotografie originali e tre ritagli ciascuna** è disponibile in [Batch 01 — qualità super-resolution](FASTTRACK49_SUPERRES_BATCH01_RESULTS.md). Include miglioramenti e peggioramenti: non attribuire qualità universale sulla base di un precedente campione singolo. Questi risultati non producono alcuna promozione E4/E5.

## Secondo lotto E3 real-scene in parallelo

Ulteriori tre modelli E3 — Hand Landmarker, BlazeFace e Selfie Segmenter — sono stati collaudati su due foto originali più un controllo negativo ciascuno, in tre corsie CI indipendenti. [Risultati visuali batch 02](FASTTRACK49_PARALLEL_VISION_BATCH02_RESULTS.md), con limiti espliciti. Nessun E4/E5 dichiarato.

## Batch 03 — robustezza testo in due corsie parallele

[Fast Track 4.9 — Text robustness batch 03](FASTTRACK49_TEXT_BATCH03_RESULTS.md): fastText 21/24 frasi brevi corrette, con 3 saluti monoverbali non riconosciuti; Model2Vec 3/3 confronti semantici inglesi e 2/3 italiani. Tutti gli errori documentati; nessun innalzamento E4/E5.

## Batch 04 — sei modelli E1/E2 e due promozioni native documentate

[Fast Track 4.9 batch 04 — TFLM native e microWakeWord](FASTTRACK49_E1E2_NATIVE_AUDIO_BATCH04.md): Micro Speech TAI-013 e Person Detection TAI-033 promossi a E3 per i soli test C++ originali Linux con corrispondenza byte-per-byte degli array compilati. Quattro microWakeWord restano E2 e richiedono ancora frontend audio esatto e voci positive. Nuova distribuzione 32 E0 / 0 E1 / 4 E2 / 16 E3.

## Batch 05 — C microfrontend reale e tre E3 wakeword

[Fast Track IA 4.9 — risultati batch 05](FASTTRACK49_WAKE_C_FRONTEND_BATCH05.md): C microfrontend originale, streaming, checkpoint e WAV versionati; Okay Nabu, Hey Jarvis e Hey Mycroft promossi ad **E3 limitato**, con **3/3, 2/3, 3/3** positivi riconosciuti e **3/3 negativi** non attivati ciascuno. VAD **resta E2 HOLD**: falso positivo sul silenzio e mancata attivazione su un parlato reale. Totale attuale: **32 E0 / 0 E1 / 1 E2 / 19 E3**, zero E4/E5.

## Condizioni per chiudere Fast Track 4.9

Non fissare obiettivi numerici fittizi di promozione. Ogni candidato deve ricevere o prove verificabili e grado coerente, oppure HOLD con motivazione. Le 14 prove E3 non possono essere trasformate in E4 tramite CI Linux. Lo stato finale va distinto tra **certificazione funzionale circoscritta**, **benchmark indipendente**, **dispositivo reale**, **diritti commerciali** e **integrazione consumer**.
