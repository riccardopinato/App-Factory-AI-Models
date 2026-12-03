# FastTrack IA 5.5 — una PR cumulativa, cinque AI in parallelo

Baseline Factory fissata: `riccardopinato/App-Factory-Core@a4f737391aea6addbc30a6da413d6685c9e37bc0` (CURRENT.yaml → Master v27, Golden Index v31).

Questa è la prima coorte applicata con **una sola PR, cinque job GitHub Actions concorrenti** (max-parallel: 5, fail-fast: false), risultati separati per ID e audit centrale sullo stesso ramo.

| ID | Sorgente | Evidenza da controllare |
|---|---|---|
| TAI-009 | PaddleOCR ufficiale, commit `5cf92330404ea5860077b488557bdce2268e980e` | pacchetto completo detector + recognizer + dizionario; non confondere con il recognizer E3 TAI-037 |
| TAI-016 | Hugging Face `roneneldan/TinyStories-1M` | modello quantizzato GGUF originale, tokenizer, runtime, inferenza |
| TAI-017 | Hugging Face `roneneldan/TinyStories-3M` | modello quantizzato GGUF originale, tokenizer, runtime, inferenza |
| TAI-050 | Google Lyra, commit `47698dadf0010abff6a848e02642f55f806d4842` | checkpoint + encoder/decoder e qualità del codec |
| TAI-051 | Meta EnCodec, commit `0e2d0aed29362c8e8f52494baf3e6f99056b214f` | checkpoint encoder/decoder, dimensioni e qualità |

**Vincoli:** un job PASS significa solo che la raccolta delle prove è riuscita; NON è automaticamente un E3. I modelli mantengono E0 fino a prove di checkpoint completo originale, pacchetto sotto 10.000.000 byte, inferenza vera, qualità pertinenti e riconciliazione centralizzata del catalogo. Non autorizza Android E4, integrazione commerciale o E5. Un eventuale errore di un modello non interrompe la raccolta degli altri quattro: il batch finale non può diventare verde se un job è fallito.

Procedura dei lotti successivi: riutilizzare **questo stesso ramo/PR** durante la coorte autorizzata, con cinque corsie disgiunte alla volta, aggiornando i report; un unico merge solo dopo audit e CI exact-head PASS. Non creare micro-PR per ogni modello.
