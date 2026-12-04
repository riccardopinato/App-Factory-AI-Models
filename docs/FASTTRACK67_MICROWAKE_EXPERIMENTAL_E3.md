# FastTrack 6.7 — TAI-006 microWakeWord V2 experimental Choo Choo Homie, E3 Linux circoscritto

**Data:** 2026-12-04. **Decisione:** E0→E3 tecnico SOLO su una nuova versione originale *distinta* dagli altri quattro checkpoint microWakeWord E3/E2. Il vecchio nome «microWakeWord» è conservato negli alias e la voce identifica ora «microWakeWord V2 experimental — Choo Choo Homie».

## Integrità e licenza sorgente

Origine [ESPHome micro-wake-word-models](https://github.com/esphome/micro-wake-word-models), commit immutabile `40ff33f57f8fc6ad71a75ef085abbf742495b225`, directory `models/v2/experiments/`. La licenza del repository è Apache-2.0 e il README afferma esplicitamente che si applica ai pesi e manifest. **Questo NON copre eventuali marchi/nomi terzi, né le prestazioni del prodotto**.

| Asset originale | Byte | SHA256 |
|---|---:|---|
| `choo_choo_homie.tflite` | 62.112 | `02dcdc62eea8293071975c718661b7e36131a77cbfd1eb57b8e01059ae7a302b` |
| `choo_choo_homie.json` | 450 | `4080f426e7c531f62d171312d6cabc9888a2d4cb5e06d48109c3004bb691681a` |
| **Totale pesi + manifest** | **62.562** | SHA-256 combinato `18806d0361b6dfefebc20d07e82adb767190948804776de2bf42ba658c874cbb` |

Digest del pack calcolato su `b"MICROWAKE_EXPERIMENT_V1|" + original_binary + original_manifest`. Non comprende runtime TFLite, MicroFrontend, eseguibile o APK.

## Prova reale CPU a quattro modelli in parallelo

[GitHub Actions — quattro job originali PASS, run #47349188778](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47349188778), codice exact HEAD `d62328cea654e698fb0079c12d9042542a9c510a`. [Script riproducibile](../scripts/fasttrack67_microwake_original_experiments.py), [workflow](../.github/workflows/fasttrack67-microwake-experimental.yml).

- Frontend: `pymicro-features==2.0.2`, libreria C originale, mono 16kHz, 40 bande; i file espeak-ng 22,05kHz vengono convertiti con risampling polifase e lo stesso codice C dell'audio.
- Inferenza: vero `tflite-runtime==2.14.0` su Linux CPU, interprete ricorrente persistente fra i gruppi di 3 frame da 40, quantizzazione del producer, soglia 0,97 e media mobile su 5 output dal JSON publisher.
- Positivi: tre registrazioni **sintetizzate** con `espeak-ng` dello stesso wake word, a velocità 130/165/195 (voci en-US/en-GB/en-US); **2/3 trigger**. Il campione en-GB 165 non supera la soglia e rimane nel report.
- Negativi: tre file WAV originali TensorFlow Lite Micro firmati SHA256 `yes/no/silence`, due espeak-ng `Okay Nabu` e `Hey Jarvis`; **0/5 falsi trigger**.

Risultato simultaneo dei quattro checkpoint originali indipendenti:

| Checkpoint experimental | Soglia laboratorio (≥2/3 positivi e 0/5 falsi) | E3 assegnato? |
|---|---|---|
| **Choo Choo Homie** | PASS | **Sì, un solo ID TAI-006** |
| Hey Peppa Pig | PASS | No, per evitare duplicazione ID/famiglia e implicazioni del nome |
| Hey Home Assistant | HOLD | No |
| Okay Computer | HOLD | No |

**Limiti:** l'autore originale segnala espressamente *minimally trained and tested; not supported in any way*. Nessun campione positivo pronunciato da persone reali, nessuna validazione ore di rumore / false accept or false reject per speaker, nessuna misura telefono Android, latenza/energia o consumer usability. Per questo la certificazione E3 è **puramente tecnica/sperimentale**, mentre `catalog_status=hold` blocca l'adozione automatica nelle app. E4/E5 restano zero. Il solo risultato su tre frasi artificiali NON significa riconoscimento vocale affidabile in uso normale.

Il catalogo rimane una coorte fissa di 52 ID: **40 E3 (inclusi i tecnici in HOLD), 11 E0, 1 E2 HOLD, 0 E4/E5**.
