# App Factory AI Models — personal TinyAI library

Repository centrale per **modelli IA locali ultraleggeri**: source/model pack < **10.000.000 byte**, includendo tokenizer, class labels e risorse obbligatorie. I runtime nativi e il delta APK sono misurati separatamente.

## Catalogo al 3 dicembre 2026

**30 voci, nessuna cancellata**: 24 famiglie/varianti in E0, 2 nuovi candidati E1 microWakeWord, **2 E2** (fastText LID-176, TensorFlow Micro Speech) e **2 E3 circoscritti a Linux CPU** (Silero VAD ONNX e Model2Vec potion-base-2M). E3 non significa pronto per Android, Flutter, iOS o Play Store.

- [Catalogo personale navigabile](docs/CATALOG.md)
- [Registro canonico, dimensioni e SHA-256](registry/MODELS.json)
- [Fast Track IA 4.3 — risultati ed evidenze](docs/FASTTRACK43_BATCH01.md)
- [Silero VAD, pack verificato](models/TAI-002.md)
- [Model2Vec, pack a 7 file verificato](models/TAI-004.md)
- [Proposte nuove e storico immutabile](docs/CATALOG_POLICY.md)
- [Roadmap e gate ancora aperti](docs/ROADMAP.md)

## Comandi di verifica

```bash
python3 scripts/validate_registry.py
python3 -m scripts.generate_catalog --check
python3 -m unittest discover -s tests -v
python3 -m scripts.fetch_source_pack --model-id TAI-002 --output-dir build/silero
python3 scripts/pack_store.py verify --manifest build/silero/pack.json --source-dir build/silero
```

Per Model2Vec il download del pacchetto completo da Hugging Face è eseguito da `scripts/model2vec_probe.py` con `--expected-pack-sha256` e una versione del modello bloccata. La prova richiede installazione esplicita di dipendenze nel test Linux e produce `pack.json`; **non** scarica modelli o modifica app in background.

Non commit di pesi di terzi; verifica del modello tramite checksum prima di attivare i pack, con provenienza e licenze da rispettare. I test reali non attestano qualità generalizzata o hardware Android. Il runtime Flutter LiteRT sperimentale ha incrementato di 43,564,882 byte un APK debug multisistema; è in HOLD, tracciato nell'issue #4.

**Factory baseline**: [App-Factory-Core@44bdca48](https://github.com/riccardopinato/App-Factory-Core/commit/44bdca48b0c27ee4692780ff666102dac2221b2b). Per nuove lavorazioni rileggere il `CURRENT.yaml` centrale secondo le policy della Factory.

**MicroWakeWord V2:** [TAI-029](models/TAI-029.md) 60,650 B, [TAI-030](models/TAI-030.md) 34,701 B. Both E2 source/graph-verified, **not** speech recognition/Android certified.
