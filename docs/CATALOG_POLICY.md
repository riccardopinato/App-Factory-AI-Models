# Catalogo personale App Factory — regole permanenti

**Fonte di verità:** `registry/MODELS.json`, controllato con CI e pubblicato su `main`.

## Regola fondamentale: nessun modello proposto viene perso
1. Ogni modello o famiglia suggerito dall'utente, anche con **solo un URL e una descrizione**, entra come candidato `E0`, dopo deduplica della denominazione. Il catalogo non viene ripulito eliminando modelli scomodi.
2. Dimensione superiore a 10 MB, mancanza di checkpoint reale, licenze incompatibili, qualità insufficiente o obsolescenza sono **stati**, non cancellazioni. Utilizzare `catalog_status`: `candidate`, `hold`, `rejected`, `adopted`, `superseded`. Annotare motivazioni, data, sostituto ed eventuali nuove evidenze senza sovrascrivere la storia.
3. Per ogni nuova proposta si registra ID stabile `TAI-xxx`, nome, origine/link, data, categoria, apps potenzialmente interessate e confini di quanto non verificato.
4. Distinguere il modello preciso dalla *famiglia* (es. XGBoost è un framework, non un file addestrato). Le varianti con artefatti diversi avranno voci distinte, con `parent_id` e `aliases` quando utili.
5. Il modello non viene **importato come binario** soltanto perché registrato. Download, licenza, hash, packaging e prove di inferenza sono gate separati.
6. Gli aggiornamenti passano per branch + PR, senza sovrascrivere gli altri ID. I futuri modelli segnalati in chat sono registrati nel repository durante una successiva lavorazione autorizzata; la chat da sola non esegue salvataggi su GitHub in modo autonomo.
7. I livelli E0–E5 sono quelli della Golden `single_donor_capability_admission`. `catalog_status` riguarda una *decisione di prodotto*, `evidence_level` riguarda *prove tecniche*. Non confonderli.

## Aggiunta rapida

```bash
python3 -m scripts.register_candidate \
  --name "Nuovo modello" \
  --source-url "https://github.com/proprietario/repository" \
  --category text-classification \
  --app "Notes-Ecosistema" \
  --notes "Proposta utente, da verificare"
python3 -m scripts.generate_catalog
python3 scripts/validate_registry.py
python3 -m unittest discover -s tests -v
```

La CI impedisce eliminazioni o riscritture silenziose di ID, checksum e livelli di evidenza. Un modello rifiutato resta registrato tramite `catalog_status: rejected` e motivazione.\n\nL'utility assegna automaticamente il prossimo ID, rifiuta denominazioni duplicate, non riduce alcun livello di certificazione esistente e aggiunge il candidato come E0. Committare il JSON e presentare PR; non usare `--dry-run` per simulare una registrazione completata.

## Censimento iniziale, 3 dicembre 2026

La selezione di 13 voci è stata estesa a **28** separando famiglie prima accorpate: YOLOv8n, MediaPipe Hand Landmarker, TinyStories 1M/3M, XGBoost, LightGBM, autoencoder, modelli per sensori/gesti/cadute, NMT ultrasottile, fastText sentiment/spam e due componenti distinti di PP-OCRv4. **Tutti i 15 ingressi nuovi sono E0**, non binari prelevati o certificati.

## Gate di redistribuzione commerciale — Fast Track IA 4.6

La presenza di test E3 non equivale al diritto di includere pesi di terzi in app monetizzate. **Una voce passa a `adopted` o `consumer_integrated:true` soltanto con un record `commercial_rights` esplicito, vincolato al pacchetto completo (SHA-256), dopo revisione reale degli obblighi sui pesi e sugli asset necessari.** Il controllo non rende automaticamente legale l'uso del modello: verifica l'esistenza e la coerenza del record, non il suo contenuto giuridico.

Record ammesso:
```json
{
  "commercial_rights": {
    "review_status": "approved_for_recorded_scope",
    "approved_pack_sha256": "<sha256 verified pack>",
    "license_evidence_url": "https://publisher.example/weights-license",
    "use_scope": "Specific proprietary Android consumer distribution and related asset conditions",
    "reviewed_at": "2026-12-03",
    "reviewer_note": "Document who performed the review, what was checked, restrictions, and how third-party attribution is fulfilled"
  }
}
```

Per gli E0–E3 in ricerca, E4 device di laboratorio e voci HOLD il record non è obbligatorio. Un modello senza chiarimento licenza resta catalogato e testabile in laboratorio (se l'utilizzo per test è consentito), ma **non** promosso come pronto per la distribuzione commerciale. Il report di review non è certificazione legale automatica e non autorizza API IA a pagamento.
