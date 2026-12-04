# FastTrack 6.2 — TAI-039 DTLN E3 Linux circoscritto (2026-12-04)

## Certificazione originale e vincoli

**E0 → E3 limitato**, non rilascio prodotto. Codice sorgente originale [breizhn/DTLN](https://github.com/breizhn/DTLN) commit `1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc`, due pesi TFLite quantizzati originali:

| File stage | Byte | SHA-256 |
|---|---:|---|
| `model_quant_1.tflite` | 377776 | `5008c2121dbbf3fedd2a475985dac261a10a1fffc97fbacce6a6da1dc8c7ebf6` |
| `model_quant_2.tflite` | 649456 | `a8a18eebb642d589ae006c554d2d1c09ac1c300e45caf1f19c766d3391b762b4` |

**Totale pesi originale completo** 1.027.232 byte, inferiore a 10.000.000. SHA256 dell'unione binaria ordinata con prefisso `DTLN_2STAGE_PACK_V1|`: `e9cbb98d621dea24ecb7d5927b6464656e09438ed708f034e2a22709f5384fe1`.

**Evidenza:** [run #47339029076 PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47339029076), codice sorgente della prova su head `8168171d3309a8857422d4afb28d0ad7cc20322c`. Esegue il vero grafo TFLite quantized-weight a due stadi, con stati RNN propagati su streaming CPU. Finestra 512, hop 128, il ritardo 384 è determinato *a priori* dal DSP del produttore: nessuna ricerca sul ground truth del test. I segnali sono due registrazioni originali e SHA-pinned `yes_1000ms.wav` e `no_1000ms.wav`, rumori gaussiani aggiunti con tre intensità fissate per ciascuna.

| Condizione | Guadagno SI-SDR dB |
|---|---:|
| YES, rumore 0,02 | +4,36210 |
| YES, rumore 0,04 | +6,36253 |
| YES, rumore 0,08 | +9,07894 |
| NO, rumore 0,02 | +11,76394 |
| NO, rumore 0,04 | +14,22934 |
| NO, rumore 0,08 | +16,84833 |

**6/6 miglioramenti reali sulla voce registrata rispetto alla miscela originale**; gate predefinito almeno 5/6 positivi, perdita massima inferiore a 1dB. Il precedente test 5.4 2/6 aveva un difetto di allineamento DSP, ora corretto senza adattarsi al set di test.

**Limiti:** due clip vocali brevi, solo inglese e 6 condizioni sintetiche: non certifica qualità su corpus indipendenti di più speaker, rumore ambientale reale, MOS, memoria/consumo live, Android o ARM64. Pesi integrali misurati; runtime nativo separato. Diritti di distribuzione commerciale non valutati, nessuna autorizzazione di E4/E5 o adozione nelle app. Non dichiarare input/output full INT8: il DSP originale usa interfacce floating.

[Codice originale di scoring](../scripts/fasttrack62_dtln_384_original.py) · [Workflow riproducibile](../.github/workflows/fasttrack62-dtln-original-latency.yml).
