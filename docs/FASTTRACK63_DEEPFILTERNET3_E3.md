# FastTrack 6.3 — TAI-040 DeepFilterNet3: E3 Linux circoscritto, 4 dicembre 2026

**Decisione:** E0→E3 esclusivamente come donor tecnico Linux CPU, per originale full native DSP e un piccolo esperimento clean-reference. NON E4/E5, NON certificazione rumore reale, NON distribuzione commerciale.

## Provenienza e integrità del modello completo

- Upstream [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet/tree/d375b2d8309e0935d165700c91da9de862a99c31), commit `d375b2d8309e0935d165700c91da9de862a99c31`.
- Archivio originale `models/DeepFilterNet3.zip`: **7.986.207B**, SHA256 `49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2`.
- Elementi nativi EFFETTIVAMENTE caricati dal framework originale:

| Risorsa | Byte | SHA-256 |
|---|---:|---|
| `checkpoints/model_120.ckpt.best` | 8.714.073 | `23b92884f63ccf54bb026014604625ab231657b6480df65db4095c4c171e6003` |
| `config.ini` | 2.067 | `415eb925d44990d938fb739f514aa3662c1ec0ea836cff044fa1291b82cb4290` |

**Totale completo originale pesi+config: 8.716.140B** inferiore a 10.000.000. Hash manifest SHA256 del nome, lunghezza e hash di ogni risorsa, con prefisso `DEEPFILTERNET3_PACK_V1|`: `30e797b66034facaa1b2ae771d8a636d20e534ca9605f99c381caa4cf7678251`.

**Librerie originali utilizzate:** `deepfilternet==0.5.6`, `torch==2.4.1`, `torchaudio==2.4.1`, `deepfilterlib==0.5.6`. CPU Linux, 48kHz SR, vero `init_df(model_base_dir=...)` e `enhance(model,df_state,audio)`. La libreria DSP non è inclusa nei byte dei pesi del modello.

## Test funzionale clean-reference

- Due WAV vocali originali Google `yes_1000ms.wav` e `no_1000ms.wav`, SHA256 di fonte confermati; audio 16kHz resampled deterministicamente 48kHz; 3 rumori gaussiani aggiunti con seed fisso (std 0,02 / 0,04 / 0,08).
- I punteggi usano `SI-SDR` con riferimento vocale originale e intervallo temporale fissato, senza adattamento all'output del modello.

| Clip | Rumore aggiunto | SI-SDR: miglioramento |
|---|---:|---:|
| YES | 0,02 | +7,38157 dB |
| YES | 0,04 | +9,85450 dB |
| YES | 0,08 | +12,28266 dB |
| NO | 0,02 | +12,51143 dB |
| NO | 0,04 | +16,05778 dB |
| NO | 0,08 | +19,64827 dB |

**6/6 casi positivi, soglia >=5/6 e nessun caso sotto -1dB.** [CI originale PASS run #47342910382](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47342910382), head esatto `59c0975026366936f61682b1446ef4fc2316d7c1`. Evidenze JSON allegate al workflow. [Script originale](../scripts/fasttrack63_deepfilternet3_original_audio.py), [workflow](../.github/workflows/fasttrack63-deepfilternet3-original-audio.yml).

## Confini rigorosi

Sono solo **due persone/registrazioni di una parola** e sei condizioni artificiali: non validano qualità su rumori naturali, parlato lungo, diverse lingue, microfoni, eco/reverbero, maggiore numero di speaker, latenza/consumi nel telefono, MOS, né qualità costante. Il publisher repository ospita codice sotto licenze open source, ma l'adozione commerciale concreta dei pesi e delle registrazioni deve essere separatamente verificata; `license_status: unreviewed`. I **8.716.140B** rappresentano il pack del modello e delle sue configurazioni: non bastano a dimostrare un pacchetto Android/ABI completo entro 10MB. E4 ed E5 rimangono a zero.

**Conteggio originale 52 record:** 15 E0, 0 E1, 1 E2 HOLD, **36 E3**, 0 E4/E5. Non promuovere in automatico altri ID.
