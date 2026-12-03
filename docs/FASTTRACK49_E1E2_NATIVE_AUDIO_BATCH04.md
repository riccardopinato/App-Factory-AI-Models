# Fast Track IA 4.9 — sei modelli E1/E2, lotto native/audio

Factory baseline: `b2ccbf651e27dcd27055e1bde00853df1e972a10`. Catalogo iniziale: 52 modelli, congelati. Obiettivo: sei corsie indipendenti e *prove reali* senza promozioni non supportate.

## Quattro microWakeWord — osservazioni PCM reali, E2 HOLD

Esecuzione [CI WAV source-locked](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47130047457): i modelli TAI-029 Okay Nabu, TAI-030 VAD, TAI-031 Hey Jarvis, TAI-032 Hey Mycroft sono stati scaricati dalla versione upstream immutabile e verificati per SHA256 e dimensione.

Input: tre file WAV upstream 16kHz mono da TensorFlow Lite Micro alla revisione `4952ab5ce4a291ec56a8e427b45756590601d4d0`: `yes_1000ms.wav`, `no_1000ms.wav`, `silence_1000ms.wav`. SHA256 rispettivi: `b40e137a9d25bbdf135e03fa0f6bff4696d0bfc203aef8bc73b27c9428ba5a92`, `21e2b640385e4a751d480a87ae5a1633a6ff00e838b0e2ad48b22f8034e946d8`, `b2149db40d58f46ac63a510bd293bb7a9bf9e379429a79e7c5e3a8d66d55e7f0`.

**IMPORTANTE: NON è un test certificativo di riconoscimento**. Le feature 40 canali sono derivate da uno STFT SciPy *proxy*, **non** dal frontend originale micro_speech/TFLM con FFT, filtraggio, soppressione del rumore e gain control; l'implementazione dello stato streaming non è provata equivalente a ESPHome; mancano audio reali contenenti esattamente ogni wake word, etichette e contesti negativi diversificati. Le uscite sono valori raw senza calibrazione e non sono una probabilità confrontabile con la soglia del manifest. Pertanto **tutti e quattro E2 HOLD**, senza accuracy, false accepts o false rejects inventati. La prova verifica soltanto che input WAV originali siano leggibili e che i grafi possano ricevere sequenze di feature surrogate in CI.

## TAI-013 Micro Speech e TAI-033 Person Detection — percorso runtime nativo

Prove [CI native originali](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47130047457): build della revisione pin `tensorflow/tflite-micro@4952ab5ce4a291ec56a8e427b45756590601d4d0` con i suoi obiettivi unitari ufficiali:
- `make -f tensorflow/lite/micro/tools/make/Makefile test_micro_speech_test`: preprocessor integrato originale, parole yes/no/silenzio/rumore upstream, successivo riconoscitore; **non il wrapper Python TFLite standard**.
- `make -f tensorflow/lite/micro/tools/make/Makefile test_person_detection_test`: MicroInterpreter + immagini person/no-person upstream.

La prima prova di build ha fallito per **Pillow mancante nello script upstream `generate_cc_arrays.py`**, non per una dimostrazione di errore del modello. Il requisito è stato aggiunto alla CI. Per dichiarare certificazione E3 occorre vedere `~~~ALL TESTS PASSED~~~` nella build originale, oltre a ricondurre i pesi eseguiti ai binari SHA256 del catalogo. Non confondere un test del repository TensorFlow con test Android o un benchmark multicampione. I livelli resteranno E2 (Micro Speech) ed E1 (Person Detection) se mancano tali prove.

## Successiva chiusura E3

- Micro Speech: SHA dei due checkpoint originali + prova riproducibile con frontend nativo e WAV yes/no/rumore/silenzio, output atteso, nessuna dipendenza runtime esclusa arbitrariamente dal pack.
- Person Detection: esecuzione nativa del singolo grafo 300568B, originali 96×96 person/no-person, output e binario esatto. Benchmark di accuracy più ampio prima di adozione.
- microWakeWord: originale DSP `micro_speech` con 16kHz 30ms/10ms e comportamento streaming/state conformi a ESPHome; registrazioni genuine con keyword positiva autorizzate, negativi e statistiche di falsi positivi.
- E4 su ARM64 fisico ed E5 sull'app consumer: **nessuna** prova prodotta in questa wave.

Nessun nuovo modello aggiunto. Le certificazioni E3 pregresse e i blocchi di produzione restano intatti.

## Esito effettivo dopo la verifica dei byte C++ compilati

La [CI 47130886984](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47130886984) su commit di sorgente `f23f2f5d941bf1622f8b804c051cae01cc89b406` è **PASS nelle sei corsie**, compresi entrambi i target nativi C++.

- **TAI-013: E2 → E3 limitato a Linux C++ TFLM**. `test_micro_speech_test` ufficiale ha completato le prove con audio originali e pipeline reali; il codice C++ generato dal Makefile contiene *esattamente* i 18.800 byte del riconoscitore SHA `09e5e2a9dfb2d8ed78802bf18ce297bff54281a66ca18e0c23d69ca14f822a83` e gli 8.772 byte del preprocessore SHA `278949d197166fb8b580c0bdc94e902fb709fec0569dcf5766816b28285440e5`. Totale pesi **27.572 B** (non comprensivo di librerie runtime), SHA composito del manifesto `3b71bc2afb1d2e82af5220627f1af0fea8efdd2239b6387f57a879767e2e025e`.
- **TAI-033: E1 → E3 limitato a Linux C++ TFLM**. `test_person_detection_test` ufficiale ha superato la prova su persona/non-persona; il codice C++ generato contiene *esattamente* i **300.568 B** del modello SHA `808cfdfc0cf3a6fa6f6fa26bfa379ea97c16d5db7334637766e39c3408502e9d`. Il precedente errore `quantized_dimension` permane nel runtime standard tflite-runtime Python: non equipararlo al runtime originale MicroInterpreter.
- **TAI-029/030/031/032: E2 invariato**, l'audio originale con frontend approssimato è solo diagnostico e mancano keyword positive e stato streaming equivalente.

**Distribuzione dopo questa wave:** E0 32, E1 0, E2 4, E3 16, E4/E5 0, totale 52. **Non significa** che TAI-013 o TAI-033 funzionino automaticamente in un'app Android: il codice nativo originale è stato compilato e testato su runner Linux x86_64, non su telefono ARM64.

La prima compilazione aveva trovato solo l'assenza del prerequisito Python Pillow: la correzione è stata introdotta prima dei test finali, e tutti i risultati sono fail-closed con verifica di provenienza e asset.
