# App Factory AI Models — TinyAI Library

Catalogo centrale per modelli di intelligenza artificiale ultraleggeri e offline, riutilizzabili nelle app di App Factory.

**Ambito:** un pacchetto modello ammissibile deve richiedere **meno di 10.000.000 byte**, contando pesi, tokenizer, etichette e ogni asset necessario all'inferenza; runtime e impatto APK sono contabilizzati separatamente. La soglia non dimostra da sola la compatibilità Android, iOS o Flutter.

**Policy:** nessun modello si considera certificato senza artefatto identificato, licenza e test riproducibili. Modelli di terze parti non vengono caricati automaticamente nel repository. Dati personali non vanno inviati a servizi esterni dai benchmark.

**Baseline App Factory:** [App-Factory-Core](https://github.com/riccardopinato/App-Factory-Core), commit `44bdca48b0c27ee4692780ff666102dac2221b2b` (Master v27, Golden Index v31). Seguire sempre `CURRENT.yaml` nei lavori successivi.

Questo README inizializza il repository; catalogo, manifest, controlli e roadmap sono sviluppati in branch e revisionati tramite pull request.
