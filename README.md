# App Factory AI Models — personal TinyAI library

Catalogo permanente di modelli IA locali ultraleggeri, con limite di **meno di 10.000.000 byte per modello e asset obbligatori**. Runtime nativo e peso aggiuntivo dell'APK sono misurati separatamente.

## Stato verificato al 3 dicembre 2026

**33 voci senza cancellazioni:** 24 E0 (famiglie o modelli da individuare), **1 E1 HOLD** (TFLM Person Detection, autentico ma non compatibile con il runtime Linux provato), **6 E2** (test di sorgente/pack e grafi o funzioni circoscritte) e **2 E3**, certificati esclusivamente per i test Linux CPU documentati. **E4/E5: zero**.

- [Catalogo navigabile completo](docs/CATALOG.md) e [registro verificabile JSON](registry/MODELS.json).
- [Fast Track 4.3 batch #1](docs/FASTTRACK43_BATCH01.md): Silero VAD e Model2Vec, E3 Linux CPU limitato.
- [Batch #2](docs/FASTTRACK43_BATCH02.md): microWakeWord Okay Nabu e VAD, E2.
- [Batch #3](docs/FASTTRACK43_BATCH03.md): microWakeWord Hey Jarvis/Hey Mycroft, E2; Person detector E1 HOLD.
- [Regole permanenti per aggiungere nuovi modelli](docs/CATALOG_POLICY.md).
- [Roadmap e limiti hardware](docs/ROADMAP.md).

I pesi non vengono distribuiti nel repository. Le pipeline GitHub Actions scaricano solo sorgenti e versioni immutabili, verificano Git blob, byte totali e checksum SHA-256, e testano le capacità realmente supportate. Un grafico TFLite aperto su input sintetico **non certifica** accuratezza audio né Android.

Il runtime Flutter sperimentale precedentemente misurato aggiungeva circa 43,56 MB a un APK *debug* senza pesi, perciò è in HOLD (issue #4). Occorre un adapter CPU-only più piccolo, test reale ARM64 release, licenze delle dipendenze, qualità in italiano e verifica su dispositivo fisico prima di riutilizzare i modelli in app.

**Factory baseline**: App-Factory-Core `44bdca48b0c27ee4692780ff666102dac2221b2b`.

**Fast Track incrementale:** nuove verifiche indipendenti solo sui modelli modificati. [Metodologia e tre nuovi candidati](docs/FASTTRACK43_INCREMENTAL.md). I checksum e i test di modelli invariati non si ripetono automaticamente.
