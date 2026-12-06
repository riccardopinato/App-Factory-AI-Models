# TinyAI — roadmap Fast Track E3 ad alta produttività
Data: 2026-12-06. Stato: PROPOSED; non attiva automazioni aggiuntive.

## Baseline verificata

- Factory `riccardopinato/App-Factory-Core@814302aedbe1c2de8b7890b7a901ecb7211ef47e`, `CURRENT.yaml`: Master v27, Golden Index v31, Registry v2.
- TinyAI `riccardopinato/App-Factory-AI-Models@dc6fdce4049d852ab1ab2a2485399cfc2f57c0ff`.
- `registry/MODELS.json`: 52 entry, **40 E3**, **1 E2**, **11 E0**, zero E4/E5.
- PR #91 ha integrato FastTrack 6.9: selezione incrementale per TAI-007 / TAI-020. E3 pregresso vale solo per ambiti sperimentali documentati, non per Android né per commercializzazione.
- Fonte limiti e prove recenti: `docs/FASTTRACK68_TAI020_TAI007_RESULTS.md`; TAI-020 nuovi modelli INT8 F1 0.823024/0.843188 e recall 0.702978/0.736026, gate FAIL; TAI-007 originale community INT8 cat-vs-controls margin -0.1875, gate FAIL.

## Obiettivi e confini

**Scopo principale:** massimizzare il numero di checkpoint **distinti** che soddisfano davvero il gate E3 nello stesso ambito di test esplicitamente registrato. NON ottimizzare il mero numero di record.

Target di piano: **45 / 50 / 55 E3** (= +5/+10/+15 rispetto alla baseline), tre scenari e NON previsioni certificate. Più di 52 E3 richiede registrazione append-only di nuovi ID con checkpoint distinti, niente riclassificazione surrettizia di famiglie o duplicazione di varianti alias.

Contemporaneamente: misurare quanti modelli E3 sono realmente riusabili nelle app (licenza, pre/postprocessing, runtime/APK, benchmark Android ARM64, prova fisica E4 separata).

## Wave 0 — filtro ad alta velocità e selezione delle sorgenti

Prima di qualsiasi training/runtimes pesanti, acquisire fino a **20 proposte di checkpoint specifici** (esistenti o nuovi) su 5 corsie indipendenti (audio, testo, immagini, OCR, sensori); usare 4 candidati per corsia come limite iniziale di esplorazione, con massimo **5 job CPU costosi concorrenti** al gate successivo. Sorgenti e URL sono da verificare individualmente, non assunti validi dalla famiglia.

Per ciascuna proposta:
- identità esatta del modello/checkpoint e differenza crittografica/funzionale da tutti gli E3;
- commit/tag/revisione immutabile e SHA-256 di ogni asset obbligatorio;
- licenza pesi/dataset e obblighi, senza inferire permesso commerciale da licenza del repository;
- pack modello+vocab+dict+config+frontend obbligatorio **strettamente sotto 10.000.000 byte**, runtime misurato a parte;
- task e dataset di prova etichettato, con positivi/negativi e holdout genuino;
- scelta rapida `ELIGIBLE_SOURCE`, `HOLD_MISSING_PACK`, `HOLD_RIGHTS`, `HOLD_DUPLICATE`, `HOLD_SIZE`, `HOLD_NO_DATA`.

**Stop immediato** su duplicato, pack fuori limite, checkpoint non verificato, assenza di dati seri per safety-critical. Nessuna certificazione dall'inventario.

## Wave 1 — ripescaggio selettivo dei 12 attuali

| ID | Decisione | Lavoro ammesso senza sprechi |
|---|---|---|
| TAI-007 YAMNet INT8 E0 | P1 *solo con nuovo checkpoint* | Cercare quantizzazione publisher-traceable distinta da `chayuto` fallito; frontend originale, class-map, audio reale indipendente; conservare gate qualità |
| TAI-030 microWakeWord VAD E2 | P2 solo corpus migliore | Originale 4/9 errori su 9 condizioni correlate vs Silero 0/9; no ritocchi soglie su test già visto |
| TAI-020 autoencoder INT8 E0 | P3 BLOCK finché mancano dati indipendenti | Sospendere la ricerca casuale di nuove architetture sul medesimo heldout; ridefinire anomalie e acquisire dataset pertinente |
| TAI-009 OCR end-to-end E0 | P2 architettura diversa | Somma detector+recognizer 12.750.158 B >10 MB prima del resto; solo nuovi pack completi sotto limite |
| TAI-028 OCR recognizer E0 | P3 | Chinese 10.966.951 B senza dizionario; non duplicare TAI-037 English E3 |
| TAI-011 TinyStories family E0 | P3 | TAI-016 e TAI-017 già E3; richiede vero checkpoint nuovo, non nuovo alias |
| TAI-042 Piper TTS E0 | P2 source discovery | Prova pack voce+fonemizzatore+config <10 MB e intellegibilità, altrimenti HOLD |
| TAI-024 Neural translation E0 | P3 | SentencePiece da solo non traduce; solo modello encoder-decoder completo sotto cap e valutazione linguistica |
| TAI-049 MobileFaceNet INT8 E0 | P3 privacy/rights | Checkpoint e consenso/dataset di face-pairs indipendenti; evitare automazione consumer biometrica |
| TAI-050 Lyra E0 | P3 | Encoder+decoder e pack verificato, qualità/bitrate end-to-end |
| TAI-051 EnCodec E0 | P3 | Idem, non presumere una variante ultralight <10 MB |
| TAI-022 fall detector E0 | P3 safety HOLD | Mancano dataset positivi e falsi negativi indipendenti; non certificare da synthetic-only |

## Wave 2 — acquisizione nuova coorte, 5 corsie parallele

Cercare **checkpoint concreti**, non assumere che queste famiglie abbiano già un modello ammissibile:

1. **Audio**: VAD/wakeword/audio event classifiers compatti, originali e con etichette; evitare doppioni di Silero/YAMNet e dataset solo sintetici.
2. **Testo**: piccoli classificatori intent/sentiment/spam, embeddings multilingue originali con vocabolario incluso, modelli addestrati su corpus indipendenti; non attribuire generalità a dataset mono-task.
3. **Visione**: classificazione/detection/segmentation/pose reali; pack totale e annotazioni per accuracy, precision-recall, IoU, con postprocessing ufficiale.
4. **OCR**: detector/recognizer **distinti** e, se end-to-end, somma obbligatoria di detector, recognizer, dictionary e asset; prova su foto reali e negative.
5. **Sensori/tabular**: anomaly/activity/lightweight predictors con originali subject/time-disjoint; evitare domini inventati e dataset di laboratorio riutilizzati come test nascosti.

Per lotto: fino a 20 source-screening **in parallelo** (leggeri), poi fino a **5** inferenze/train+holdout CPU indipendenti per volta; `fail-fast: false`, timeout isolati, artifact JSON per candidato. Un fallimento non blocca le altre corsie. Non usare servizi IA a pagamento.

## Wave 3 — E3 gate automatico fail-closed + revisione

Un candidato può essere proposto E3 solo se supera **TUTTI**:
1. checkpoint **specifico** con URI originale, commit/revisione e SHA-256 dei file;
2. full non-runtime pack <10.000.000 byte e asset obbligatori elencati;
3. runtime originale/adattatore con inferenza CPU reale dopo caricamento checkpoint, non grafo zero-input soltanto;
4. pipeline preprocessing, postprocessing e label map replicabili;
5. dataset/test positivo e negativo con holdout indipendente, metriche appropriate (F1/recall/FPR, mAP/IoU, error rate, PSNR/SSIM, ecc.); soglie dichiarate **prima** del test e mantenute;
6. rispetto della semantica del modello, dataset rights e licenze espressamente *verificati* oppure `review_required` senza dichiarare idoneità commerciale;
7. report JSON, log CI, artifact SHA, scope/limiti di validità nel registry; revisione umana finale della corrispondenza delle evidenze;
8. una PR cumulativa per campagna con CI sulla **SHA finale** e immutabilità record; nessun merge su FAIL.

Rifiutare `E3` su nome famiglia, stesso checkpoint già E3, sola compile, solo synthetic-zero inference, CI verde ma qualità FAIL, tuning sul test oppure metriche di altro task.

**E4/E5 separati**: Android ARM64 fisico, runtime delta/16 KB/p50-p95/RAM/batteria, privacy, licenze e integrazione app richiedono un'altra pipeline.

## Wave 4 — infrastruttura Fast Track 10x progressiva

Implementare in PR **indipendenti e verificabili**, evitando un grande cambio iniziale:
- **G1**: generalizzare `scripts/fasttrack69_select_lanes.py` a un manifest esplicito model→sources→tests→job; `git diff base.sha→head.sha`, sconosciuti→retest conservativo;
- **G2**: cache controllata per dipendenze/asset pubblici verificati SHA, nessun cache-hit come prova di inferenza;
- **G3**: unica matrice fino a 5 job costosi simultanei, con isolamenti per modello e `fail-fast:false`;
- **G4**: `--discovery` rapido (file/rights/size/dup) prima di `--validate` pesante; scarto con motivo obbligatorio;
- **G5**: PR cumulativa, gates `source/quality/release`, difese no-E3-auto e zero re-training per edit solo documentale;
- **G6**: dashboard di rendicontazione numerica verificabile: source-screened, inferences run, quality pass, E3 admitted, CPU job minutes, duplicate/size/rights HOLD, percentuale job saltati, nessuna stima “10x” senza misurazione.

Nessuna automazione continua/monitoraggio simulato: le CI sono esecuzioni GitHub per commit/dispatch reali.

## Piano di ondate e criteri di avanzamento

| Sequenza | Output verificabile | Condizione per procedere |
|---|---|---|
| A. Inventario | 12 esistenti + fino a 20 nuovi source-card con ID canonici o HOLD | validazione duplicati, SHA e totale pack |
| B. Qualifica rapida | shortlist massimo 10 checkpoint ammissibili alla CPU | sorgenti disponibili, licenza classificata, dataset adeguato |
| C. Esperimenti | lotti di massimo 5 job indipendenti, report e dataset fissati | nessun drift fonti, test anti-leakage |
| D. Certificazione | PR cumulativa dei soli PASS + evidenze per ID | all final-head CI PASS, E3 scope stretto |
| E. Ripetizione | nuova wave solo per checkpoint nuovi/correzioni fondate | evitare ripetizioni identiche già bocciate |

**Target indicativi di capacità, non promesse di esito**: mantenere 20 source-card per ondata, shortlist 10, fino a 5 benchmark paralleli. Milestone: 45 E3 (+5), poi 50 (+10), poi 55 (+15) **solo se** la ricerca trova veri modelli distinti. Se nessuno passa, conservare 40 E3 e chiudere ogni HOLD con causa dimostrata.

## Sicurezza e governance

Repo source-only, nessun peso di terzi committato, nessun E3 per “numero obiettivo”, nessuna modifica automatica di Core o app, nessun API OpenAI pagata. Evitare tracciamento di persone o dati biometrici sensibili nei test. Il numero di “AI” certificati include modelli specializzati in compiti ristretti: non equivale a modelli conversazionali generici o funzionalità consumer pronte.
