# Fast Track IA 5.0 — Functional Parallel Certification

**Stato:** implementazione del *routing funzionale* e certificazione parallela, non auto-certificazione dei checkpoint. **Factory baseline fissata:** `b2ccbf651e27dcd27055e1bde00853df1e972a10`. **Catalogo sorgente:** 52 ID congelati ereditati da 4.9; nomi/ID e licenze restano controllati; nuovi stadi richiedono prove e aggiornamento della matrice. Valido fino a modifica esplicita del lock.

## Sei famiglie e stato verificato

| Famiglia | Totale | E0 | E1 | E2 | E3 | E4/E5 | Prossimi esperimenti |
|---|---:|---:|---:|---:|---:|---:|---|
| Vision (immagini/visione) | 17 | 1 | 0 | 0 | 16 | 0 | Correzione checkpoint E0 e benchmark etichettati per rilevamento, pose, maschere, SR |
| Audio e voce | 17 | 4 | 0 | **1** | 12 | 0 | **TAI-030 VAD HOLD**: voce/rumore/silenzio con frontend originale; gli altri E3 su corpus indipendenti |
| Testo e NLP | 5 | 1 | 0 | 0 | 4 | 0 | Accuratezza lingue su frasi brevi e confronto semantico italiano |
| OCR/documenti | 4 | 2 | 0 | 0 | 2 | 0 | Dataset documenti annotati, scoring riconoscitore e detector |
| Generazione di testo | 3 | 1 | 0 | 0 | 2 | 0 | TAI-016 e TAI-017: prove E3 Linux INT8 limitate a tre prompt, prossimo test su dataset indipendenti |
| Sensori/dati tabellari | 6 | 3 | 0 | 0 | 3 | 0 | Dataset per manutenzione/anomalie, training data leakage, target/app specifici |
| **Totale** | **52** | **11** | **0** | **1** | **40** | **0** | |

`registry/MODELS.json` resta l'unica source of truth degli stadi. Il nuovo [registro derivato delle corsie](../reports/FASTTRACK50_FUNCTIONAL_LANES.json) viene rigenerato da `scripts/fasttrack50_functional_lanes.py` e verifica l'assegnazione **esatta una volta** di tutti i 52 ID. Le corsie non sono rami Git permanenti: sono unità di lavoro, PR indipendenti per le modifiche reali e job CI separati (niente sei copie divergenti di un catalogo).

## Pipeline pratica

1. **Classificazione deterministica**: la categoria del registro determina esattamente una delle sei famiglie. Categoria nuova/sconosciuta = errore bloccante; nessuna categoria assegnata tramite supposizioni o similarity.
2. **Grado E0**: source, checkpoint esatto, runtime/test realmente disponibili e total pack inferiore al limite, inclusi tokenizer e dati necessari. Non eseguire un candidato senza asset autentici.
3. **E1/E2**: riprodurre le inferenze originali, sia positive sia negative, sull'hardware/runtime appropriato, mantenendo visibili i fallimenti. Il VAD TAI-030 **non passa**; non diventa E3 semplicemente cambiando ramo.
4. **E3**: test su corpora holdout, asset versionati e scoring specifico del dominio; nessuna automatica attribuzione di accuratezza generale.
5. **E4**: Android ARM64 su dispositivo fisico, misure RAM/latency/energia, dimensioni esatte inclusi i runtime e 16 KB ELF dove applicabile.
6. **E5 / release**: integrazione consumer tracciata e diritti commerciali approvati per il pacchetto esatto; gate centrale non aggirabile.

**CI:** la job sempre attiva `audit` valida registro, cohort, matrice 4.9, matrice funzionale 5.0, immutabilità dei 52 ID, sintassi/test e assenza di checkpoint nel repo. In parallelo vengono eseguiti i sei job della matrice `fasttrack50-functional-lanes`, indipendenti, `max-parallel: 6`, `fail-fast: false`; ogni job valuta un'unica famiglia. `scripts/ci_impact.py` continua a decidere i job di inferenza incrementali per singolo modello, **non** si riavviano 19 E3 per ogni cambio documentale.

**Comandi:**

```bash
python3 -m scripts.fasttrack50_functional_lanes --check
python3 -m scripts.fasttrack50_functional_lanes --lane audio
python3 -m scripts.fasttrack50_functional_lanes --write
python3 -m unittest discover -s tests -v
```

**Nota sulle prestazioni:** sei job indipendenti riducono la contesa logica e isolano i fallimenti, ma non significano accelerazione 6×: per le inferenze dominano download, compilazione, dataset, cache, limiti GitHub Actions e test fisici. Questa prima PR realizza **routing, audit e CI**, non inventa sei nuove campagne di benchmark o certificazioni E4.

## Batch 01 — nuove prove reali

[Rapporto sei campagne indipendenti](FASTTRACK50_REAL_INDEPENDENT_BATCH01.md). Pose Landmarker Lite TAI-048 raggiunge E3 limitato su Linux MediaPipe con due foto originali e bianco negativo; text, audio, OCR, generative e sensor mantengono gli stadi originali con osservazioni reali dei blocchi. Le CI di questa wave restano indipendenti e producono JSON per ciascuna famiglia.

## Batch 04 — nuova certificazione E3 limitata, eSpeak NG TAI-041

La [CI originale https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47216825556](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47216825556) su commit `770f16e23c15847cb1ed77f7a907656021e15718` verifica la compilazione dal commit Git `ee9fa7cc4704d683020526f47a9655f14c8d5f4c`, la sintesi di due frasi italiane e due inglesi e l'identità byte-per-byte dei quattro WAV (22.050 Hz PCM16) fra il pacchetto completo e quello selezionato. Il pacchetto di dati contiene **261 file**, **1.137.357 byte**, SHA256 manifesto `172befe915848678c98add08ba381f49f977bfdddac73b983df1213466b68968`; eseguibile Linux **634.008 byte** separato. Livello E3 soltanto sul funzionamento TTS offline Linux con le quattro fixture, **non** qualità percettiva, Android E4, licenze commerciali né prodotto E5. Modello **non neurale**.

## Batch 05 — TAI-026 SMS spam E3 strettamente circoscritto

[CI di certificazione](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47218237682) e [CI di addestramento con checkpoint](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47215485333) entrambe PASS: originale UCI SMS ZIP SHA256, 5160 esempi inglesi deduplicati, tre train/holdout stratificati (4128/1032), F1 spam 0.861538–0.936; file .ftz seed49 705637 byte, SHA256 `5acaea12ccdf8bd045e6a41bb4e669ed3fe5e3039197ebafca0445ff3abaf2b6` identico in due esecuzioni. **E3 solo su questo corpus SMS inglese**, modello addestrato nel laboratorio (non publisher-pretrained), nessuna prova su email, italiano, Android, diritti commerciali o qualità esterna. Il file originale rimane artefatto GitHub Actions con retention limitata e ricostruibile dal codice/data hash.

## Batch 06 — TAI-025 sentiment E3 strettamente circoscritto

[CI di certificazione](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47218207670) e [CI di addestramento](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47215470830) entrambe PASS: originale NLTK movie_reviews SHA256, 2000 recensioni inglesi, tre train/holdout stratificati (1500/500); accuratezza 0.814–0.840, F1 positivo 0.809–0.845, checkpoint .ftz seed49 **718004 byte**, SHA256 `e59c07ea8162ce7565c5fbd49159c33010d7cd0afd9d591f6ffe212838fbe472` identico in due esecuzioni. **E3 solo su recensioni film inglesi**, modello addestrato nel laboratorio (non publisher-pretrained), nessuna prova su note in italiano, dominio indipendente, Android, diritti commerciali o qualità esterna. Il file originale resta artefatto GitHub Actions con retention limitata e ricostruibile dal codice/data hash.

## Batch 07 — TAI-052 E3 Linux reale per stile con due reti TFLite quantizzate

[Originale CI https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47221301650](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47221301650) PASS: due checkpoint Google Magenta originali 3.113.236 byte totali con hash SHA256 indipendenti, I/O float32 e kernel interni INT8, 2 foto originali SHA-pinned × 2 riferimenti di stile, 4 output RGB non banali e sensibili allo stile. Qualità artistica, Android, diritti commerciali e runtime completo non certificati.

## Batch 08 — TAI-016 e TAI-017 Linux INT8 TinyStories E3 (solo tre prompt)

[Originali due CI dei modelli, PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47227891726): conversione riproducibile di safetensors originali e SHA-pinned in archivio INT8 personalizzato con tokenizer/config inclusi. TAI-016 **3.385.114 byte**, SHA256 `aef091c2f4fb86a0c8917ff534390787ef2f2f02af0e8dd3113e9eaa6c2f77db`; TAI-017 **7.179.947 byte**, SHA256 `606686c4aa51708f0555e58fb148ef01ec5ee916eeeaefae471306e6d94c4f79`. Ambedue: GPTNeo originale vs ricostruito INT8 su tre incipit inglesi, top1 3/3 identico e cosine logits >0,998, 18 token generati. Esperimento su prompt scelti non è una valutazione linguistica generale. Runtime completo, ricostruzione tokenizer offline, device Android, usabilità commerciale e benchmark indipendenti sono gate separati. E3 SOLO funzionalità originale Linux e prova di dimensione.

## Batch 09 — FastTrack 5.6: quattro E3 reali e un HOLD

Original source-labeled data: UCI 267 banknote (XGBoost TAI-012), UCI 186 wine red vs white (XGBoost TAI-018), original Google Mini Speech Commands speaker-disjoint GO/STOP (TAI-021 INT8), UCI HAR subject-disjoint six real daily activities (TAI-023 fully INT8). [Training e risultati](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47231156308). E3 limitate a questi compiti con corpus singoli e assenza di originali Android o diritti commerciali. Autoencoder TAI-020 rimane E0 poiché recall 0.833129 < gate 0.85; non modificare soglia dopo aver visto il test. Il processo resta 1 PR, 5 job disgiunti, 1 audit e merge.

## Batch 10 — FastTrack 5.8: TAI-019 LightGBM E3, original 21-model E0 cohort

[Original publisher-source training / five holdouts CI](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47306134700): UCI 186 Wine Quality 6.497 rows; selected genuine LightGBM checkpoint 100.485 byte SHA256 `37bd5a20ca2602c23ed4751f8815bb2d102fc3bc4942a60283a8d14fc98ca135`; original archive SHA256 `3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4`. Five 1.625-row stratified holdouts, original LightGBM booster saved/reloaded and CPU inference matched; F1 0,995110–0,998369, ROC AUC 0,997487–0,999596. **Only wine red-vs-white task**, not Battery Guard, CashMate or generic framework. Remaining 20 E0 have explicit original-source/quality/rights blockers. No E4/E5.

## FastTrack 6.0 — E3 RNNoise (nuovo risultato, 04/12/2026)

TAI-038 è passato E0 → E3 *solo Linux C nativo, sorgente Xiph fissata, con 8 registrazioni vocali reali e 16 confronti con rumore aggiunto sintetico*. [Run originale PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47327305192). Il modello e la libreria/eseguibile misurati insieme a 7.339.208 B includono per conservatività anche i pesi esportati separatamente. Non sostituisce test Android, rumore reale non sintetico, MOS o chiarimento licenze commerciali. Vedi [certificazione E3 circoscritta](FASTTRACK60_RNNOISE_E3.md).

## FastTrack 6.0 — E3 MobileNetV3 Small (nuovo risultato)

TAI-003 è passato E0 → E3 *solo Linux CPU su 2 foto reali originali di cani e controllo bianco*, checkpoint Arm interno INT8 2.952.376 B, **input float32 NCHW e output INT8**. [Run originale PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47328038797). No accuratezza generale di ImageNet da inferire, né Android E4, licenza commerciale o E5. Vedi [certificazione E3 circoscritta](FASTTRACK60_MOBILENETV3_INT8_E3.md).

## FastTrack 6.1 — E3 DeepLabV3 (04/12/2026)

TAI-044 E0→E3 solo su quattro originali PASCAL VOC2007 class-palette-annotati, original TFHub NXP documented 1.006.324 B; foreground IoU medio 0,283321; [CI PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47337563649). Non è un benchmark VOC standard né compatibilità Android. TAI-007 YAMNet INT8 ha eseguito il modello ma ha fallito la separazione originale miagolio/silenzio e resta E0, non E3.

## FastTrack 6.2 — E3 DTLN originale limitato

TAI-039 E0→E3 solo su due originali WAV e sei rumori aggiunti gaussiani; modello TFLite stateful quantized in due stadi, real CPU SI-SDR 6/6 positivo dopo correzione del lag fisso (512-128=384 campioni) analitico, senza ottimizzazione sul test. [Run fonte PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47339029076). No test naturale multi speaker, diritti commerciali, Android E4 o consumer E5. [Rapporto](FASTTRACK62_DTLN_E3.md).

## FastTrack 6.3 — E3 DeepFilterNet3 originale (04/12/2026)

TAI-040 E0→E3 solo su vero modello SHA verificato 8.716.140 byte, pipeline DeepFilterNet3 PyTorch+libDF originale su 2 WAV vocali e 6 rumori gaussiani aggiunti, 6/6 miglioramenti SI-SDR. [Run fonte PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47342910382). Il pacchetto misurato contiene pesi+config, **non** il runtime nativo; nessuna prova qualità su rumori naturali, Android E4 o consumer E5. [Rapporto](FASTTRACK63_DEEPFILTERNET3_E3.md).

## FastTrack 6.4 — 2 E3 YOLO interni INT8, licenze HOLD

TAI-010 e TAI-014 E0→E3 tecnico Linux solo su checkpoint originali e quattro immagini originali COCO8 di validazione distinte dalle quattro immagini di calibrazione TRAIN. mAP@50 rispettivamente 0,568857 / 0,609268, checkpoint TFLite da 2,84 MB / 3,28 MB. [CI sorgente PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47343617151). Non certifica COCO standard 5k o 50k immagini. **Licenza commerciale AGPL-3.0/Enterprise HOLD**: i due modelli non sono autorizzati al riuso nelle app proprietarie, Android E4/E5 assente. [Rapporto](FASTTRACK64_DUAL_YOLO_INT8_E3.md).

## FastTrack 6.6 — E3 Google BlazeFace full-range sparse

TAI-005 E0→E3 tecnico Linux **solo dopo scelta di checkpoint distinto TAI-035 short-range**, SHA ufficiale 676.746 B, vero runtime MediaPipe full-range legacy 0.10.21, 1 fotografia publisher con 1 volto e 2 controlli bianchi/neri con 0 rilevamenti. [Run fonte PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47347072761). Assenza benchmark volti diversi, Android E4/E5 o diritti commerciali. [Report](FASTTRACK66_FULL_RANGE_FACE_E3.md).

## FastTrack 6.7 — E3 ESPHome microWakeWord Choo Choo Homie sperimentale

TAI-006 è ora una variante **indipendente** dal gruppo di E3 029–032: vero checkpoint originale ESPHome experimental Choo Choo Homie, hash pesi+manifest, **62.562B**, 2/3 utterance TTS espeak-ng riconosciute e 0/5 falsi positivi in originali C 40-band e TFLite stateful Linux CPU. [CI sorgente PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47349188778). **HOLD** applicativo esplicito perché il produttore dichiara modelli experimental minimamente addestrati e non supportati; non valida voci umane, falsi trigger/ora, wake word commerciale, Android E4 o E5. [Rapporto](FASTTRACK67_MICROWAKE_EXPERIMENTAL_E3.md).
