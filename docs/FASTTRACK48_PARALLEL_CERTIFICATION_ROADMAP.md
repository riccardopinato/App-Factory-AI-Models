# Fast Track IA 4.8 — Roadmap di certificazione massiva parallela TinyAI

**Data di pianificazione:** 2026-12-03 · **Tipo:** piano operativo (non certificazione eseguita) · **Stato:** pronto per avvio delle coorti previa verifica dei gate, non esecuzione automatica asincrona.

**Baseline verificata:** App-Factory-Core `44bdca48b0c27ee4692780ff666102dac2221b2b`; TinyAI `main@7690b40a055196a06491d3d848b4e32a50c1fead`. Source of truth: [registro canonico](../registry/MODELS.json); [catalogo](CATALOG.md); [prove E3 Fast Track 4.7](FASTTRACK47_REAL_FUNCTIONAL.md); [triage 23 E0](../reports/FASTTRACK44_E0_23_TRIAGE.json). Vale [GOLDEN_SINGLE_DONOR_CAPABILITY_ADMISSION](https://github.com/riccardopinato/App-Factory-Core/blob/44bdca48b0c27ee4692780ff666102dac2221b2b/golden/governance/GOLDEN_SINGLE_DONOR_CAPABILITY_ADMISSION_v1.txt).

## 1. Punto di partenza e scopo

| Evidenza reale al baseline | Numero | Implicazione |
|---|---:|---|
| Modelli/famiglie con ID stabili | **37** | Nessuna voce persa, cancellata o riaggiunta con nuovo ID |
| E3 Linux CPU limitati | **8** | Riutilizzare le prove, non ricertificare senza variazione |
| E2 con evidenza tecnica insufficiente per E3 | **7** | Bacino prioritario per test su input rappresentativi |
| E1 | **1** | TAI-033: runtime TFLM specifico necessario, non promuovere con TFLite standard |
| E0 / HOLD / famiglie non ancora verificate | **21** | Selezionare esatti checkpoint, asset, dimensioni e diritti; non attribuire loro inferenza |
| E4 / E5 | **0 / 0** | Nessun test su telefono fisico o consumer provato |

**Obiettivo:** ottenere il massimo numero possibile di **nuove prove E3 reali e circoscritte**, in parallelo, senza usare il numero di promozioni come incentivo a ridurre la qualità. Una coorte con HOLD motivati e zero promozioni è un risultato valido se le prove non superano i gate.

**Vincoli permanenti:** **pacchetto completo <10.000.000 byte** per pesi + tokenizer, vocabolari, dizionari e asset obbligatori; il runtime e il delta APK sono misurati separatamente. Solo inferenza locale gratuita, nessuna nuova API IA a pagamento, nessun invio di dati utente, nessun binario di terzi committato, niente modifiche ad app consumer, Factory/Core, Golden o store in questa roadmap. Il limite è *esclusivo*: 10.000.000 B esatti sono fuori soglia.

## 2. Quattro corsie con ownership esclusiva degli ID

Avviare **massimo quattro lavori indipendenti in parallelo**, compatibilmente con runner, rate limit, dimensione e dipendenze; abbassare il parallelismo se il costo di download/setup domina. Ogni corsia controlla **un insieme disgiunto di ID** e crea test/report propri. Tutte le modifiche a `registry/MODELS.json`, `docs/CATALOG.md` e alle viste globali sono consolidate **serialmente** in **una sola PR cumulativa di certificazione per coorte**; niente scritture concorrenti sulla stessa risorsa e niente piccole PR ripetitive.

| Corsia | Responsabilità e ID esclusivi (37 in totale) | Primo obiettivo indipendente |
|---|---|---|
| **A · Visione** (7) | TAI-003, 005, 008, 015, 033, 035, **036** | TAI-036: somiglianza tra immagini diverse, immagini correlate e controlli negativi; TAI-033 TFLM resta isolato |
| **B · Audio** (10) | TAI-002, 006, 007, 013, 021, **029, 030, 031, 032**, 034 | Quattro microWakeWord E2: campioni audio positivi/negativi e front-end corrispondente; no E3 senza test acustici |
| **C · Testo / OCR** (9) | TAI-001, 004, 009, 024, 025, 026, **027**, 028, 037 | TAI-027: detector su testi fotografici/documenti con bounding box e metriche; TAI-037 è già E3 limitato |
| **D · Source intake / training** (11) | TAI-010, 011, 012, 014, **016, 017**, 018, 019, 020, 022, 023 | Identità di checkpoint TinyStories e diritti/peso; distinguere modelli reali da framework non addestrati |

Il [manifest di esecuzione](../reports/FASTTRACK48_PARALLEL_QUEUE.json) contiene l'assegnazione **37/37**, livello iniziale, priorità, wave e stato `planned`; non contiene risultati inventati o promozioni automatiche. Aree comuni (security, licenze, Android) sono **gate trasversali**, non proprietari di un secondo ID.

## 3. Coorti con parallelismo reale

### Wave 1 — attaccare sei E2 indipendenti + identificare checkpoint

**In parallelo (quattro corsie reali):**

1. **A / TAI-036 MobileNetV3 image embedder (E2):** stesso oggetto/scene visualizzate sotto crop, luce, scalatura vs oggetti indipendenti; decodifica/preprocessing ufficiali, vettori numerici e ranking; tre o più coppie positive e tre negative **per un primo screening**, misure ripetibili con hash dei fixture. La somiglianza geometrica di un'unica coppia non dimostra retrieval generale. L'output è un possibile **E3 limitato a quel corpus**, non approvazione Art Drift.
2. **B / TAI-029, 030, 031, 032 (4 × E2):** un unico harness di feature extraction ma **quattro test case/versioni indipendenti** con sample audio effettivo, corrispondenza tra lingua/keyword/threshold, positivi e negativi, valutazione false activation e wake detection. Se mancano audio di test leciti o front-end specifico, registrare `HOLD_MISSING_REAL_AUDIO_FRONTEND` senza riciclare il PASS dei tensori sintetici.
3. **C / TAI-027 PP-OCRv4 detector (E2):** usare esempi reali utilizzabili legalmente, sorgente fissata, preprocessing e decode delle mappe/bounding box; confrontare box/linee con annotazioni e campioni senza testo. Il punteggio di detection non certifica un OCR completo; TAI-009 combinato resta HOLD perché **12.750.158 B >10 MB**.
4. **D / TAI-016, 017 (E0), con esame TAI-003/007 in fasi successive:** ricercare due checkpoint TinyStories esatti e tokenizer/asset obbligatori, commit/revisione, SHA-256, full-pack e licenza. Non dichiarare qualità generativa o E1 senza checkpoint verificato. Se il modello eccede il limite, mantenere ID e stato HOLD.

**Output Wave 1:** al massimo **sei possibili promozioni E2→E3** (TAI-036, 029–032, 027), **solo se** CI finale ha realmente eseguito prove rappresentative, input/weights SHA bloccati, output e limiti documentati. Due checkpoint TinyStories costituiscono intake, non certificazione automatica.

### Wave 2 — secondo gruppo e anomalie tecniche

- **A:** TAI-033 (E1) soltanto in ambiente TFLite Micro/MicroInterpreter compatibile per input 96×96 e campione person/no-person verificabile. L'errore esistente su `tflite-runtime 2.14` standard è un **HOLD**, non un motivo per saltare il test. TAI-003 richiede INT8 classifier autentico, non usare TAI-036 float32 embedder come surrogato.
- **B:** TAI-013 Micro Speech yes/no (E2) con modello/asset di entrambe le fasi, frontend audio e campioni parlati veri; TAI-007 YAMNet INT8 richiede asset quantizzato distinto da TAI-034 float32. TAI-006 è famiglia, riusare i quattro figli senza duplicazione.
- **C:** TAI-037 (già E3) qualità su fotografie/documenti indipendenti e limiti CTC; TAI-028 (E0) solo se esiste riconoscitore *generalista* completo, compatibile e sotto 10 MB, senza usare due volte TAI-037. TAI-009 combinato resta escluso dal package.
- **D:** TAI-003 e 007: cercare publisher verificabile e checkpoint esatto; TAI-011/012 mantengono distinzione fra famiglie e varianti. Valutare TAI-018/019 solo con task, dati leciti, training e benchmark dichiarati.

**Output Wave 2:** prove nuove/restrizioni dei singoli ID, graduazione per ognuno, zero promozioni basate su output simulati o su componenti combinati non distribuibili.

### Wave 3 — ricerca difficile, training mirato e controlli negativi

- **Visione:** ampliare TAI-008/015/035 con dataset indipendenti e regressioni per confrontare affidabilità, non ri-certificare gli stessi fixture. TAI-005 rimane famiglia se non esiste proprio un pack autonomo.
- **Audio e text:** TAI-021 (keyword spotter), TAI-025 (sentiment), TAI-026 (spam) richiedono **pesi addestrati**, dataset legittimo, separazione train/test, risultati su negativi e misure falsi positivi.
- **Modelli tabulari/sensori:** TAI-018/019 (XGBoost/LightGBM), TAI-020 (autoencoder), TAI-023 (gesti) richiedono task specifici e misure indipendenti. Framework senza pesi resta E0, non promuovere al livello modello.
- **Rischio e compliance:** TAI-010/014 YOLO AGPL/Enterprise restano in HOLD per app proprietarie fino a verifica dei diritti. TAI-022 fall detector resta **safety-critical HOLD**, senza affermazioni di affidabilità personale. TAI-024 SentencePiece non è un traduttore multilingue pronto e resta HOLD finché non esistono pesi NMT e corpus di valutazione.

**Output Wave 3:** portafoglio E0/HOLD riconciliato, con motivi e condizioni di sblocco concreti, e solo le promozioni supportate da prove.

### Wave 4 — Android reale e diritti (gate trasversale, non automatico)

Se è disponibile **accesso effettivo a telefono ARM64 fisico** e un modello E3 con diritti da esaminare, eseguire un pilota isolato: iniziare da **TAI-035** (229.746 B) per minima occupazione del modello o **TAI-036** (4.117.670 B) dopo test E3; eventuale TAI-029 per voice previa frontend completa. Verificare inferenza **sul dispositivo**, risultato etichettato, latenza p50/p95, picco RAM, batteria, APK release delta e comportamento 16 KB (ELF + ZIP alignment + dispositivo), oltre alle condizioni di licenza. Il precedente delta ARM64 CPU-only **+3.592.554 B** misurato su shell TAI-013 è un riferimento di build, **non** evidenza E4 su telefono né stima valida per ogni runtime.

**E4** solo per scope fisico eseguito; **E5** solo con adozione consumer indipendente e diritti commerciali riesaminati per **l'esatto pack SHA-256**, mantenendo `commercial_rights` e l'obbligo di revisione esplicito. Questa roadmap non autorizza modifica di app o commercializzazione.

## 4. Contratto unico per ogni modello (fail-closed)

Il worker produce un report strutturato, anche quando rimane HOLD, con:
- `id, wave, lane, base_sha, source_url, exact_source_commit_or_publisher_hash`;
- `pack_assets[]` con path, byte, SHA-256, **full_pack_bytes**, indicazione di tokenizer/dizionario e runtime escluso;
- `source_licenses` e stato diritti separato da qualità;
- `fixture[]` positivo/negativo, provenienza/licenza, hash, ground truth, preprocessing, seed quando applicabile;
- `runtime/platform/version, invocation, outputs, metrics, thresholds, failure_cases`;
- `evidence_level_before, proposed_level, scope, limitations, executed_ci_run_url, source_head_sha`;
- `decision`: `PASS_SCOPE_E3`, `PASS_E1_E2`, `HOLD` o `FAIL` e motivo.

**Promozione E3:** download di sorgente/pack *immutabile*, integrità hash, dimensione ammessa, test di inferenza reale su dato pertinente e controllo negativo, assertions esplicite, CI PASS sull'esatto codice di test. Non richiedere universalmente accuratezza >95%; fissare soglie motivate per task e riportare qualità osservata senza gonfiarla. **E2** non equivale a qualità su dati reali. Nessun verde per omissione di test.

**Matrice di incompatibilità:** INT8 vs float32 I/O; classificatore vs embedder; familia vs variante; detector vs riconoscitore vs pipeline OCR; TFLM MicroInterpreter vs `tflite-runtime` standard; licenza del repository vs diritti effettivi dei pesi/fixture.

## 5. Modalità accelerata, PR unica e CI incrementale

1. **Freeze:** leggere UNA volta `main` e la Factory baseline; sottrarre evidenze identiche già accettate, ordinare ID unici della wave. Nessun retest di modelli invariati.
2. **Parallel:** fino a quattro job con runner disponibili, ognuno su script e report **disgiunti**; batch di più ID nella stessa corsia dove riutilizzano setup e runtime. Limiti di CPU, memoria, rate limit, trasferimenti e timeout impediscono job senza controllo.
3. **Checkpoint:** salvare per ID `status+SHA+output`; fonti uguali => cache riutilizzata. Un modello bloccato non blocca gli altri. Materiali terzi non committati; fixture piccole soltanto se diritti chiariti, altrimenti download ufficiale e SHA fail-closed.
4. **Consolidamento:** una **PR cumulativa per coorte/certificazione** nel repo TinyAI, un solo writer per `MODELS.json`; rigenerare `docs/CATALOG.md`, test policy/immutabilità, report e README. Evitare micro-PR per ogni modello o job su un array condiviso.
5. **CI:** audit sempre; test alterati solo tramite `scripts/ci_impact.py`, PR exact-head. Eccezioni: modifiche a runtime/pack shared => rieseguire tutti i job dipendenti; `workflow_dispatch` per regressione completa quando davvero richiesta.
6. **Merge:** solo dopo verifica che CI source-specifica e audit PASS al commit finale. Dopo merge, verificare `main` e CI post-merge; nessuna promessa di lavori in background se non esiste effettiva automazione autorizzata.
7. **Discrepanze:** se il registro indica E2 ma non `pack_verified_bytes` (es. TAI-027) non inventare dimensione: riconciliare fonti e asset già misurati e i campi canonici, senza alterare la cronologia certificata.

### KPI, senza inventare esiti

| KPI | Misura | Target di processo |
|---|---|---|
| Copertura roadmap | ID con owner esclusivo / 37 | **37/37** |
| Parallelismo | job indipendenti in esecuzione | **2–4** solo quando runner e risorse lo consentono |
| Riutilizzo certificazioni | job invariati saltati / job invariati | **100%** salvo dipendenze comuni cambiate o regressione manuale |
| Nuova evidenza | E2→E3 per coorte con URL CI, scope e fixture hash | Contare solo i PASS reali; **nessun numero di promozioni garantito** |
| Manutenzione | PR per coorte omogenea | **1 cumulativa** salvo isolamento del rischio |
| Sicurezza licenze e dimensioni | record adottati senza diritti/full-pack proof | **0** |
| Dati fisici | E4 senza test reale su hardware | **0** |

## 6. Primo avvio concreto

**Iniziare dalla Wave 1**: predisporre runner/test harness indipendenti per TAI-036, TAI-029–032 e TAI-027, in parallelo alla verifica sorgenti TinyStories TAI-016/017. Non generare nuove voci per identità già presenti. Nel medesimo ciclo raccogliere i report, promuovere selettivamente soltanto i record realmente validati e concludere con la PR cumulativa verificata.

**Questa commit di roadmap** registra solo il piano e l'inventario iniziale: **0 nuove inferenze, 0 certificazioni e 0 integrazioni consumer** attribuibili alla sola pianificazione.
