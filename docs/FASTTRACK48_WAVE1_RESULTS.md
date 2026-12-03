# Fast Track IA 4.8 — Wave 1, risultati ed esclusioni

**Data:** 2026-12-03. Factory baseline: `44bdca48b0c27ee4692780ff666102dac2221b2b`. [Piano e corsie](FASTTRACK48_PARALLEL_CERTIFICATION_ROADMAP.md). [Record automatici di source audit](../reports/FASTTRACK48_WAVE1_SOURCE_AUDIT.json).

Questa è la **prima esecuzione reale** della roadmap: il catalogo resta append-only e nessun dato di test o binario proprietario è distribuito.

## A · Visione: TAI-036, E2 → E3 limitato

- **Originale:** MediaPipe MobileNetV3-Small float32 embedder 1024-D, pack completo **4.117.670 byte** e SHA256 `bbbb4c51a55a53905af1daec995ca1aae355046f8839bb8c9f5ce9271394bc40`.
- **Immagini positive originali:** Google MediaPipe portrait.jpg SHA256 `a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e`; Google woman_hands.jpg SHA256 `70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12`.
- **Prova effettiva:** `scripts/mobilenetv3_real_image_probe.py`; CPU Linux MediaPipe Tasks v0.10.21; tre trasformazioni deterministiche per ciascuna immagine (scalatura, luminosità, crop), confronto con altra originale non correlata e blank.
- **Risultato 6/6:** cosine dei positivi tra **0,833697 e 0,998784**, cosine fra i due originali **0,070793**, margine minimo superiore a 0,02. Una sola coppia negativa realmente indipendente: **non** è un dataset di qualità generale, né misura Art Drift.
- **CI eseguita:** https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47112387734 su sorgente `7bce790e6cdf18ca9fe7cddd15c1201ce0c2b44b`; ulteriori rerun incrementali passati sulle modifiche subsequenti. **Scope E3 limitato alle fixture**; diritti su pesi/immagini non chiariti e nessun dispositivo E4.

## C · OCR: TAI-027, E2 → E3 limitato su demo originale

- Modello ufficiale PP-OCRv4 mobile detector Paddle3 da **4.923.617 byte** (unpacked); TAR originale SHA256 `d212d7a9684e33696f3c817ff1dd8ff23a942c5d4449e6f19c8f3e8259a266ab`.
- Primo test di scoperta su `general_ocr_002.png` pubblicata da PaddleX/PaddleOCR: 128.713 byte, immagine **896×528**, SHA256 `4425af33dd163cf73bdff502bd35ee527e9bdd5725501db1da78bfdae9f538f4`.
- **CPU Paddle3 originale, matrice DB e contorni:** 32 regioni candidate sull'esempio del produttore e **0** sull'immagine bianca. **Discovery CI PASS** https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47112850372.
- **Rerun pinned CI PASS** https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47113203270, source job HEAD `96edf683d7cf0c8a87b0ecee6b76ed4ac83fa439`. Hash immagine originale fissato, assert 20 o più regioni del positivo e nessuna sul bianco. Hash SHA256 del **pack completo decompressso** `a035328269f61cefddbf2c7cea3adee046a6133b612d08d8ae75b4f20f27023d` (4.923.617 byte) registrato in modo separato dal TAR sorgente.
- **Non è stata misurata la precisione con ground truth** dei box, non c'è riconoscimento del testo, né OCR end-to-end con TAI-037 (pack cumulativo >10 MB), né Android. La prova giustifica **E3 limitato al confronto demo/blank**, non a precisione/recall, rilevamento universale o trascrizione. La promozione resta soggetta ai controlli CI conclusivi del branch.

## B · Audio: quattro microWakeWord, E2 invariato

| ID | Variante | Soglia originale | Tensor arena (B) | Stato |
|---|---|---:|---:|---|
| TAI-029 | Okay Nabu | 0,97 | 26.080 | E2, HOLD |
| TAI-030 | VAD | 0,50 | 16.772 | E2, HOLD |
| TAI-031 | Hey Jarvis | 0,97 | 22.860 | E2, HOLD |
| TAI-032 | Hey Mycroft | 0,95 | 23.628 | E2, HOLD |

Tutti i manifest sono letti all'esatto commit ESPHome `40ff33f57f8fc6ad71a75ef085abbf742495b225`, con SHA256 dei JSON già verificati. L'originale microWakeWord richiede audio mono 16 kHz, preprocessore `micro_speech` con **40 feature spettrali / 10 ms** (finestra 30 ms), streaming a tre frame. **Nessun nuovo test audio reale corretto è stato eseguito:** mancano campioni parlati leciti, frontend Micro specifico e valutazione false accept / false reject. Le vecchie prove TFLite su tensor zero restano E2. L'audit delle condizioni è registrato nel JSON; le quattro voci non sono né cancellate né promosse.

## D · TinyStories: TAI-016 e TAI-017, E0/HOLD

- Originale [TinyStories 1M](https://huggingface.co/roneneldan/TinyStories-1M/tree/main): peso PyTorch pubblicato **48,6 MB**, SHA256 dichiarato da Hugging Face `07f9609ea882b8163ff3b23d40e2b82cb715d409631beb15c84b164f3877dae7`.
- Originale [TinyStories 3M](https://huggingface.co/roneneldan/TinyStories-3M/tree/main): peso PyTorch pubblicato **66,7 MB**, SHA256 dichiarato `0e4f93a86407a3f685520e48481a236c7b5e3a4f8e4fc8d1e58f3a748d97a37c`.
- Queste sono informazioni **pubblicate dal provider, non un download e hashing indipendente**; non sono pesi quantizzati e superano il tetto di 10 MB già da soli. Serve un checkpoint realmente quantizzato, completo di tokenizer e metadati, effettivamente inferibile, SHA256 e diritti verificati. **Nessun E1/E3**; entrambe le voci conservate E0/HOLD.

## Gate trasversali e stato

- Nessun modello importato in un'app, nessun accesso a dati personali, nessuna API IA a pagamento.
- Nessun peso di terze parti committato. Source/fixture URLs esplicitamente ammessi e SHA verificati per i test.
- I testi di licenza del codice non sostituiscono il diritto alla ridistribuzione dei pesi/immagini: `commercial_rights` **non approvati**.
- **E4/E5 restano a zero**. Niente promessa di accuratezza generale da fixture limitate.

## Sintesi quantitativa Wave 1

**37 ID invariati, 21 E0 / 1 E1 / 5 E2 / 10 E3**. Due nuove prove E3 limitate (TAI-036 e TAI-027), quattro microWakeWord E2 mantengono HOLD per frontend/voce vera, TAI-016 e TAI-017 E0/HOLD per checkpoint quantizzato non identificato. E4/E5 **zero**; nessuna integrazione Android o redistribuzione.
