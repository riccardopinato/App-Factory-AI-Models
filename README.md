# App Factory AI Models — TinyAI Library

Repository centrale per **modelli IA locali ultraleggeri**, mantenuto separato dalle app consumer. Il repository ha un limite di **meno di 10.000.000 byte per modello + asset necessari all'inferenza**. Il runtime e il delta APK sono misurati separatamente.

## Stato attuale

- 26 voci candidate E0 + due riferimenti E2: TensorFlow Micro Speech e fastText LID-176 (upstream tests individuati, non eseguiti).
- Nessun modello ancora certificato E3, testato su dispositivo (E4) o integrato nelle app (E5).
- Il codice implementa un **verificatore/installatore locale per pacchetti**; non un motore di inferenza.
- Un controllo CI scarica soltanto i due piccoli asset TensorFlow ufficiali da un commit immutabile e ne verifica SHA Git e SHA-256. Non pubblica i binari.
- Nessuna API IA a pagamento, nessun invio di dati utente, nessuna modifica alle app.

## Esplora la libreria

- [Catalogo navigabile di tutti i modelli](docs/CATALOG.md)
- [Registro modelli (JSON)](registry/MODELS.json)
- [Compatibilità con le app](registry/APP_COMPATIBILITY.json)
- [Roadmap reale](docs/ROADMAP.md)
- [Certificazione E0–E5](docs/CERTIFICATION.md)
- [Provenienza e limiti](docs/PROVENANCE.md)
- [Contratto integrazione e download](docs/INTEGRATION.md)

## Comandi di verifica

```bash
python3 scripts/validate_registry.py
python3 -m unittest discover -s tests -v
python3 -m scripts.fetch_source_pack --model-id TAI-013 --output-dir build/source-tai013
python3 scripts/pack_store.py verify --manifest build/source-tai013/pack.json --source-dir build/source-tai013
```

L'ultimo comando di download è facoltativo e usa Internet soltanto per recuperare asset **già individuati nel registro e bloccati a un commit**. Il controllo standard del catalogo e i test sintetici non richiedono rete. Non incorporare i pesi in app commerciali senza esame della licenza del modello, dei dati di addestramento e delle dipendenze.

**App Factory baseline:** [App-Factory-Core@44bdca48](https://github.com/riccardopinato/App-Factory-Core/commit/44bdca48b0c27ee4692780ff666102dac2221b2b) (Master v27, Golden Index v31). Le regole correnti si risolvono sempre da `CURRENT.yaml` nei nuovi incarichi.

**Catalogo personale:** 28 voci attualmente registrate, nuove proposte append-only con [guida](docs/CATALOG_POLICY.md), [issue template](.github/ISSUE_TEMPLATE/proponi-modello.yml) e [CLI](scripts/register_candidate.py). Le 15 nuove famiglie sono E0, da verificare.\n\n**Adapter Flutter (laboratorio):** [guida e limiti](docs/FLUTTER_ADAPTER.md) — verifica locale SHA-256 prima del caricamento, dipendenza nativa flutter_litert 3.8.0. Android build e delta APK soggetti a CI, non equivalgono a prova su smartphone.\n\n**Pilot fastText:** 938.013 byte reali, 4/4 frasi di controllo riconosciute in CI Linux; download vincolato a SHA-256 e nessuna autorizzazione alla redistribuzione commerciale implicita. [Scheda](models/TAI-001.md).
