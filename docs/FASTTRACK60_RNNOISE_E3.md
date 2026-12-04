# FastTrack 6.0 — TAI-038 RNNoise, E3 Linux circoscritto (04/12/2026)

**Decisione:** E0 → E3 per il comportamento direttamente dimostrato, **non** E4, E5, certificazione commerciale, esperienza microfono Android o qualità in tutti i contesti.

## Esecuzione reale, identificata

- Workflow e prove eseguite su commit **`710a673e32dda143f9e08f148804a9ff90948328`**: [run 47327305192 PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47327305192).
- Codice originale **`xiph/rnnoise@70f1d256acd4b34a572f999a05c87bf00b67730d`**, checkout esatto e build C Autotools Linux; non un modello sostituito.
- Archivio originale pesi verificato sul checksum pubblicato in `model_version`: **`0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37`**.
- Pesi originali esportati: **3.544.320 B**, SHA-256 **`1ad07b428be34c74d9678d05b3c387b73ccf0e6203a1a5f9ce58689b30b303c8`**.
- Pacchetto Linux misurato conservativamente: **7.339.208 B**, includendo libreria nativa compilata `.so`, binario originale CLI e pesi esportati **anche se il codice linka i pesi di default nella libreria**. SHA-256 del *manifest di queste tre risorse*, non hash di un singolo binario: **`da37ae05b70cf8842b0449cea06d7595e1d77b1d21f52f50d17fb824b25579cc`**.
- Corpus reale diverso da quello di addestramento e verificato sul publisher: **Google Mini Speech Commands**, SHA-256 ZIP **`49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0`**.
- **8 speaker indipendenti**, 2 condizioni di rumore sintetico aggiunto (white e a basse frequenze) per ciascuna registrazione, **16 confronti**, miglioramento SI-SDR positivo **15/16**, mediana **+12,4445 dB** rispetto al parlato original-clean di riferimento.
- L'elaborazione invoca il programma nativo originale `examples/rnnoise_demo`; corregge il warmup di 480 sample e ammette compensazione di latenza fino a ±15 ms per scoring allineato al parlato pulito.
- Test di regressione del calcolo SI-SDR e dell'allineamento; audit generale di catalogo e CI indipendente devono restare PASS.

## Limiti precisi

La voce è una registrazione genuina, ma i **rumori sono aggiunti artificialmente**. La certificazione **non dimostra** il comportamento su registrazioni naturalmente rumorose, italiano, rumori non gaussiani, riverbero, conversazioni, microfoni reali, latenza/energia su dispositivi Android, ARM64, utenti finali o qualità percettiva MOS. La selezione delle clip è deterministica ma limitata a 8 persone e al corpus Google.

La procedura valuta il modello Linux con pesi originali **incorporati nella libreria compilata**; il `weights_blob.bin` è creato dallo stesso sorgente verificato, e contato nel totale per essere conservativi, ma **non** è stato dimostrato un caricamento indipendente del blob a runtime. Il modello immagazzinato nell'archivio sorgente compresso pesa più del limite dell'intake: il limite <10 MB si riferisce qui al **pacchetto selezionato e generato per runtime Linux**, non all'archivio di addestramento/publisher.

La licenza del codice di origine non autorizza automaticamente il riuso commerciale dei pesi e delle registrazioni. La voce resta **candidate** per il riuso: `license_status: unreviewed`; non adottata nelle app. Una revisione dei diritti, un pacchetto Android/ABI e prove fisiche sono gate E4/E5 separati.

## Tracciabilità

- [Codice original source Xiph](https://github.com/xiph/rnnoise/tree/70f1d256acd4b34a572f999a05c87bf00b67730d)
- [Sorgente della prova audio originale](../scripts/rnnoise_real_speech_quality.py)
- [Workflow reale](../.github/workflows/tinyai-rnnoise-real-speech.yml)
- [Run diagnostico iniziale](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47326965541)
- [Run definitivo CI con dimensione pack e misure](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47327305192)

**Conteggio immediatamente dopo questo singolo E3: 19 E0, 0 E1, 1 E2, 32 E3.** Il successivo E3 TAI-003 porta il conteggio corrente a **18 E0, 1 E2, 33 E3**. Nessun altro modello è stato promosso dalla sola presenza del workflow.
