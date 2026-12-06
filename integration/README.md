# TinyAI — modelli E3 ESISTENTI, pronti da acquisire per una app

Questo è un **catalogo operativo di sorgenti verificabili**, non un altro esperimento di ricerca. Usa esclusivamente modelli già E3 nel registro, senza cambiare la certificazione.

## Un comando per recuperare un modello

Dal repository `App-Factory-AI-Models`:

```bash
python3 -m scripts.prepare_e3_app_pack --list
python3 -m scripts.prepare_e3_app_pack --model-id TAI-035 --output-dir build/e3-app-packs
```

Per esempio `build/e3-app-packs/TAI-035/` contiene:
- `model.tflite`: file originale, dimensione e SHA256 verificati;
- `app-pack.json`: ID, task, runtime, nome e SHA modello, stato licenza, blocchi Android.

Il comando **scarica davvero il peso originale** dal publisher, verifica l'hash del registro e prepara un output atomico. In caso di hash errato non produce un pacchetto valido. Una seconda esecuzione verifica il file esistente invece di riscaricare. Nessuna API IA a pagamento e nessun login.

## Scelta immediata per le app

| ID | Funzione già tecnicamente E3 | Stack nativo da usare | Limite da rispettare |
|---|---|---|---|
| TAI-001 | Identificazione lingua 176 codici (fastText) | binding fastText nativo | Non è traduzione; licenza dei pesi da verificare |
| TAI-005 | Volti a distanza, BlazeFace full-range | MediaPipe Face Detection **Solutions** full-range; non il task wrapper incompatibile | Solo detection, non identità, runtime Android da validare |
| TAI-015 | 21 landmark per mano con task MediaPipe | MediaPipe Tasks Vision Hand Landmarker | 7,82 MB solo asset; rights review |
| TAI-034 | 521 categorie audio YAMNet | MediaPipe Tasks AudioClassifier, ingresso waveform float | **Non** TAI-007 INT8 (fallito) |
| TAI-035 | Rilevamento volto a corto raggio | MediaPipe Tasks Vision Face Detector | Non biometria, rights review |
| TAI-036 | Embedding immagine MobileNetV3 | MediaPipe Tasks Vision Image Embedder | Embedding non riconoscimento oggetti |
| TAI-043 | Segmentazione persona selfie | MediaPipe Tasks Vision Image Segmenter | Maschere, non editing generativo |
| TAI-048 | Pose Landmarker Lite | MediaPipe Tasks Vision Pose Landmarker | Asset 5,78 MB + runtime, 33 landmark per posa |

`integration/E3_QUICKSTART_PACKS.json` è il manifest machine-readable; le app scelgono un ID senza dover cercare sorgenti online.

## Integrazione Flutter / Android (per modello)

1. Preparare il pacchetto con il comando sopra in una directory locale o CI di build.
2. **Prima di incorporare il peso in APK/AAB distribuito**, verificare la licenza del checkpoint/dataset e i relativi obblighi. L'E3 tecnico non concede diritti commerciali o di redistribuzione.
3. Per un'app Flutter, predisporre un adapter Android nativo (Platform Channel) che inizializza il runtime della colonna precedente, carica **il file verificato** e riceve input/output della funzione specifica. Non forzare l'intero pacchetto Python/TensorFlow nella app.
4. Per MediaPipe Tasks usare il task API corrispondente; `TAI-005` è una **eccezione** e richiede il vecchio decoder/anchors full-range corretti come da evidenza E3.
5. Validare il modello su **dispositivo reale Android ARM64**, risorse RAM/p50/p95, delta APK, supporto 16 KB, privacy e limiti OS prima di chiamarlo E4. I task e le librerie non sono inclusi nei byte del solo file.
6. Integrare in un'app soltanto dopo autorizzazione della modifica a quel repository (il catalogo non modifica automaticamente altre app).

## Regola tecnica

`SOURCE_BYTES_SHA256_PASS` significa **modello originale disponibile localmente**, non `ANDROID_INTEGRATED` o `READY_FOR_COMMERCIAL_RELEASE`. Le 8 identità sono E3 **già esistenti**; non sono 8 nuovi E3. Le prove Linux originali sono nel registro `registry/MODELS.json`; `.github/workflows/e3-app-pack-quickstart.yml` controlla realmente tutti gli 8 download in parallelo.

Quando si lavora su una app specifica, partire dal task funzionale e dall'ID, usare immediatamente il pack pronto e realizzare solo l'adapter/QA mancante, anziché riaprire un'indagine su modelli alternativi.
