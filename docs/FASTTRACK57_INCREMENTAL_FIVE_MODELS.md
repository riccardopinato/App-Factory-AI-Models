# FastTrack IA 5.7 — pianificazione incrementale dei cinque modelli, senza nuove PR per ID

**Contratto:** stessa PR per lotto, fino a 5 job indipendenti in parallelo (`fail-fast: false`). Nessuna modifica ai gate di qualità, ai dataset UCI/Google o al registro E3: il planner sceglie solo quali job costosi servano.

- **Modifica XGBoost** `scripts/fasttrack56_tabular_real.py`: solo TAI-012 e TAI-018 (2 job, non 5)
- **Modifica TensorFlow HAR** `scripts/fasttrack56_har_int8.py`: solo TAI-020 e TAI-023 (2 job)
- **Modifica riconoscimento audio** `scripts/fasttrack56_keyword_int8.py`: solo TAI-021 (1 job)
- **Solo documenti/test/catalogo/report**: nessun modello riaddestrato, il controllo centrale del registro resta richiesto (0 job di training)
- **Modifica del workflow o del planner, path sconosciuto**: tutti e 5 (fail-safe sulla correttezza, non sulla qualità)
- **Esecuzione manuale**: `all` oppure nomi separati da virgola, es. `TAI-021,TAI-023`.

Il planner controlla il vero `git diff base.sha → head.sha` e pubblica una matrice GitHub Actions dinamica. `count=0` è un no-op verificato, NON una certificazione. `batch-gate` accetta skip solamente se il planner ha validato che nessuna sorgente di modello è cambiata. Per ogni job selezionato serve PASS reale. In caso di push consecutivi alla stessa PR, `concurrency.cancel-in-progress` cancella la precedente esecuzione superata: la nuova SHA resta l'unica valida.

**Riutilizzo delle prove**: l'assenza di modifiche al codice di un modello consente di non ricompilare/ripetere addestramento. L'eventuale grado E3 precedente rimane fondato esclusivamente sul suo run attestato, sull'hash del checkpoint, dell'asset e della sorgente, sulla validità delle prove e sui limiti registrati. Nessun recupero automatico di un artifact temporaneo autorizza una nuova promozione. Se cambiano fonte, tokenizzazione, configurazione, preprocessor, dataset, pesi o metriche, ri-eseguire e sostituire prova prima di modificare il grado.

**Misure deterministiche previste sui cinque**: source tabular → 2/5 job, source HAR → 2/5 job, source voice → 1/5 job, catalog-only → 0/5 job; sui cinque modelli lo scheduling risparmia rispettivamente 60%, 60%, 80% o 100% delle esecuzioni costose, a parità di modello/modifica. Sono **risparmi nel numero di job**, non tempi wall-clock misurati; per i cinque job realmente concorrenti il tempo totale può dipendere dal più lento.

Questo è il modello operativo da riusare nei futuri lotti indipendenti. L'interfaccia del planner è `scripts/fasttrack57_select_models.py`; test deterministici: `tests/test_fasttrack57_incremental_selector.py`.
