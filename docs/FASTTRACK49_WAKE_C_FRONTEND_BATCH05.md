# Fast Track IA 4.9 — Wakeword C frontend / streaming / labelled audio, batch 05

**Data:** 2026-12-03. Catalogo congelato: 52 ID. **Provenienza E3:** [CI con modello originale e dataset versionati](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47135878528), fonte commit `624b207b5f7ab59af9ef1d07cb973a9e030ae3cd`.

## Metodo riproducibile, non simulazione

- Pesi originali ESPHome `esphome/micro-wake-word-models@40ff33f57f8fc6ad71a75ef085abbf742495b225`, checksum SHA-256 per modello e JSON manifest; nessuna modifica o sostituzione dei checkpoint.
- Frontend audio **originale C** da `pymicro-features==2.0.2`, non più l'approssimazione SciPy STFT. Audio PCM mono 16 kHz, finestre 30 ms, passo 10 ms, vettori di 40 feature.
- Quantizzazione INT8 dell'input esattamente secondo l'inferenza Python originale del publisher: divisione per scala, aggiunta dello zero-point e **cast con troncamento**, senza sostituire arbitrariamente arrotondamento o clipping. Anche questa revisione è stata rieseguita su tutte e quattro le corsie.\n- Esecuzione `tflite-runtime==2.14.0` CPU Linux, **stesso interprete mantenuto fra successive invocazioni** con 3 frame da 40 feature, stato delle variabili TFLite interno. Media mobile di 5 probabilità con cutoff del manifest per ogni checkpoint.
- Tre positivi per parola, generati tramite TTS da dataset pubblici TigreGotico (CC BY 4.0), versioni e SHA-256 dei singoli file registrati nello script [`fasttrack49_wake_original_frontend.py`](../scripts/fasttrack49_wake_original_frontend.py). Sono etichettati come **sintetici**: NON voci umane registrate, NON una valutazione statistica di parlanti indipendenti. Tre negativi originali da TFLM yes/no/silence con SHA-256 bloccati, per ciascuna parola.
- VAD: audio positivo originale umano `yes_1000ms.wav` e `no_1000ms.wav`; negativo `silence_1000ms.wav`. Questa è un'osservazione funzionale precisa su tre campioni, non una benchmark di accuratezza generale.

## Misure reali

| ID | Modello | Positivi con trigger | Negativi senza trigger | Massima probabilità media dei 5 frame positivi | Esito |
|---|---|---:|---:|---|---|
| TAI-029 | Okay Nabu | **3/3** | **3/3** | 0.994531–0.996094 | **E2 → E3**, ambito limitato |
| TAI-031 | Hey Jarvis | **2/3** | **3/3** | 0.892969–0.996094 | **E2 → E3**, 1 falso negativo nel piccolo campione |
| TAI-032 | Hey Mycroft | **3/3** | **3/3** | 0.996094 | **E2 → E3**, ambito limitato |
| TAI-030 | VAD | **1/2** | **0/1** | voce *yes* 0.996094; voce *no* 0.013281 | **Resta E2 HOLD** |

**VAD — fallimento da non occultare:** sul negativo etichettato `silence_1000ms.wav` si osserva media mobile massima **0.633594**, sopra cutoff originale **0.5**: falsa attivazione. Il campione vocale `no_1000ms.wav` non attiva VAD (0.014063). Non sono stati ridotti cutoff/sensibilità o selezionati solo i campioni favorevoli. Senza una correzione tecnica verificata o modello sostitutivo con nuova provenienza, non è giustificata una promozione.

**Hey Jarvis — limite da conservare:** il campione positivo `en-PH-JamesNeural_+25%_-10Hz_0.wav` non attiva (media 0.914844 contro cutoff 0.97). Le altre due voci attivano; quindi E3 indica solo che la pipeline funziona nei campioni specificati, **non** che la parola venga riconosciuta affidabilmente.

## SHA e commit dei tre dataset sintetici

- TAI-029: `TigreGotico/synthetic-wakeword-ok_nabu@ccec0206849aa67808fe644b288ad7317f26cf84`
- TAI-031: `TigreGotico/synthetic-wakeword-hey_jarvis@5783361de5358a19a79395babd7639e83612a136`
- TAI-032: `TigreGotico/synthetic-wakeword-hey_mycroft@026ecd10bb1d7b471b82b56ddf43083a24bf4765`

Per ciascuno, **tre file WAV esatti** e relativi SHA-256 sono pin nel test. L'originale modello ESPHome continua a essere l'unica fonte dei pesi di produzione. Non sono presenti file dei dataset/pesi nel repository.

## Limiti E3 e priorità successive

Le prove non stabiliscono tasso di false accettazioni/ora su audio ambientale, false rifiuti su campione statisticamente valido, parità perfetta bit per bit con un firmware ESP32, consumo RAM/CPU di un'APK ARM64, dimensioni del runtime completo o diritti di redistribuzione commerciale dei dataset/audio. E4 ed E5 rimangono zero.

**Catalogo dopo lotti:** 52 totali = **32 E0, 0 E1, 1 E2 (VAD), 19 E3**. La pipeline C frontend + streaming è stata implementata e testata. La quarta promozione non è stata falsamente dichiarata: il VAD mostra ancora errori semantici da correggere.
