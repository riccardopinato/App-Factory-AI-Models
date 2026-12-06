# FastTrack 7.0 — Esecuzione Wave 0–4 / lotto A (6 dicembre 2026)

Factory Core pinned `814302aedbe1c2de8b7890b7a901ecb7211ef47e` Master v27, Index v31, Registry v2. TinyAI parent main `c6113d229c86d565759785c915d740f814aec5c6` after roadmap PR #92.

## Wave 0: fonte reale e screening di 20 checkpoint
- `research/fasttrack70_coral_candidates.json` contains **20 file originali DISTINTI** identificati nella directory GitHub `google-coral/test_data@104342d2d3480b3e66203073dac24f4e2dbb4c41`, con dimensione esatta e hash Git blob SHA-1 registrati dalla directory API.
- Tutti i 20 **appartengono alla categoria VISIONE**: NON dichiarare 20 modelli acquisiti distribuiti fra 5 categorie. Audio, testo, OCR e sensori rimangono corsie da acquisire con fonti specifiche. Alcuni file sono diverse architetture per il medesimo task: nessun E3 per alias o checkpoint duplicato.
- Source preflight CI: una singola richiesta GET GitHub directory al commit immutabile con confronto 20 path/byte/blob. `SOURCE_LISTING_PASS` significa solo metadata check: non verifica modello binario con SHA-256 né licenza pesi.
- Non aggiungere 20 ID a `registry/MODELS.json` prima di fissare SHA256 dei pesi reali, diritti, label map, dataset e verifica anti-duplicato.

## Wave 1: scarto e shortlist CPU
- Selezionati **cinque** file originali di classificazione immagini, tutti con pesi dichiarati <10 MB; gli altri 15 sono `DISCOVERY_ONLY`, non respinti come semanticamente inadatti senza prove.
- `scripts/fasttrack70_coral_cpu.py` scarica pesi dal commit immutabile, ricontrolla SHA1 git-blob e dimensione binaria, calcola SHA256, verifica class map e tre fotografie originali (`cat.bmp`, `bird.bmp`, `hot_dog.jpg`) e registra le logits classificate.
- La preparazione input diagnostica segue una euristica su quantization scale: NON equivale alla documentazione ufficiale del preprocessing di ciascun modello. Output non qualificabile E3.

## Wave 2: fino a cinque CPU jobs indipendenti in parallelo
`fasttrack70-coral-five-wave.yml` usa matrice 5/5, `max-parallel:5`, `fail-fast:false`. Il job `discovery` è precondizione; i job inferenza scaricano esattamente il singolo proprio checkpoint e fixtures immutabili, senza scrivere pesi nel repo. Un report JSON separato per ciascun modello dichiara chiamata CPU reale, SHA256 pesi, logits, dimensione pack pesi+etichette, HOLD diagnostici.

## Wave 3: gate E3 severo
`no-e3-promotion` obbligatorio per la campagna: fails if preparatory jobs fail. `quality_gate_pass=false`, `e3_promoted=false` per tutti, perché manca ancora benchmark con immagini numerose/indipendenti, mapping certo delle classi, preprocessing ufficiale e rights clearance. Un run verde è `SOURCE_AND_RUNTIME_DIAGNOSTIC`, **non certificazione**. Non modificare la coorte 52 ID / 40 E3.

## Wave 4: riuso e ripetizione selettiva
Questa prima wave esegue un screening 20:5 senza retraining, script a input source pinned e cinque lane indipendenti. Per passare da questo lotto alla promozione occorre integrare dataset ImageNet/altro dataset distribuito legalmente e annotato, pipeline ufficiale model-specific, misura accuracies separate su holdout, licenza verificata, confronto SHA con E3 preesistenti (evitare donor TAI-008/altre varianti uguali), poi PR E3 separata e final-head CI. Successive intake devono coprire AUDIO/TEXT/OCR/SENSOR e cercare nuove identità realmente utili, non 5 versioni della stessa architettura.

Nessuna GPU/servizio IA a pagamento, nessuna app consumer, nessun accesso a dati personali, nessun Android E4/E5. Limite pack originali non-runtime <10.000.000 byte; runtime/APK aggiuntivo da misurare per Android in una fase diversa.

## KPI da verificare nei log dopo esecuzione
- 20/20 source metadata verificati, 5/5 binari source SHA1+SHA256 verificati, tentativi di invocazione CPU per ciascuno, 5 JSON CPU, errori operativi/semantic failures segnalati senza nasconderli, E3 added=0.
- Tempo/job CI, picco concorrente = massimo 5. Nessun speedup x10 dichiarato senza confronto wall-clock e runner minutes baselines.
