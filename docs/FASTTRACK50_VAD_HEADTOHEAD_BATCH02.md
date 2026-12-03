# Fast Track IA 5.0 — VAD comparativo Batch 02

Esperimento tecnico su due modelli già catalogati, **non** nuova certificazione.
Branch basato su `3d9fbc62db66a6303a9df2821968979fd25d64c2`. La coorte è invariata: 52 ID.

## Cosa esegue

- TAI-002: ONNX originale Silero VAD (2.204.103 byte, SHA256 fisso), `onnxruntime==1.20.1`, stato ricorrente azzerato fra clip.
- TAI-030: ESPHome microWakeWord VAD originale (SHA256 registrato), C MicroFrontend originale `pymicro-features==2.0.2`, stato streaming TFLite mantenuto *dentro* ogni clip e azzerato fra clip.
- Tre WAV originali TFLite Micro `yes/no/silence` al commit fissato e hash SHA256 verificato. Per ciascuno tre guadagni 1, 0.5 e 0.25: nove condizioni **correlate**, non nove speaker indipendenti.
- Confronto sulla **stessa forma d'onda PCM16** per i due modelli; Silero riceve PCM normalizzato float32 e microWakeWord riceve il PCM16 passato al suo DSP originale.
- Misura peak e decisione Silero con soglia diagnostica 0.5; decisione microWakeWord usa cutoff e finestra del JSON publisher. Le finestre temporali e le decisioni non sono equivalenti.
- JSON con risultati per clip/gain, errori individuali e condizioni, origine, runtime e limitations. Nessuna copia binaria committata.

## Cosa non prova

Non misura generalizzazione, parlanti indipendenti, rumori ambientali, tasso reale di falsi positivi, qualità di wake words, consumo energetico, uso Android o diritti commerciali. Non promuove TAI-030 da E2, né TAI-002 oltre il suo E3 originale. Nessun E4/E5 è autorizzato.

## Riproduzione

```bash
python3 -m pip install 'numpy<2' onnxruntime==1.20.1 tflite-runtime==2.14.0 pymicro-features==2.0.2
python3 -m scripts.fetch_source_pack --model-id TAI-002 --output-dir build/silero-compare
python3 -m scripts.fasttrack50_vad_headtohead --silero-model build/silero-compare/assets/silero_vad.onnx
python3 -m unittest tests.test_fasttrack50_vad_headtohead -v
```

Risultati **da registrare soltanto dopo esecuzione CI**: `build/fasttrack50-vad-headtohead.json`. Un eventuale errore del runner deve rimanere visibile; non dichiarare benchmark PASS prima dell'artefatto.

## Successivo gate di qualità

Per una promozione del VAD è necessario uno studio su clip indipendenti con annotazioni per parlato, non parlato, silenzio, musica e rumore, con confidenza e false accept/false reject rate, usando pipeline esattamente riproducibili. Successivamente, test reali Android ARM64, RAM, p50/p95, delta APK, ELF/16 KB dove applicabile, licenze peso/runtime e solo poi integrazione consumer.


## Risultato verificato — esecuzione CI sul commit `4df01de50d82b43156a13d5ea190fb79341cd3be`

- [Workflow completo #47150350043](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47150350043): **PASS**, job comparatore originale PASS, audit/registry e gate 52-ID PASS.
- [Artefatto JSON numerico (ID 15748813486)](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47150350043/artifacts/15748813486), archivio SHA-256 `e7d650c05ca400bce9638dc1164e7d49a4e28226fccdd639121816a53121b976`; log dello stesso job riproducono l'aggregato.
- Silero **0 errori / 9 condizioni**; microWakeWord **4 errori / 9 condizioni**.
- MicroWakeWord: **falsi negativi** su `no_1000ms.wav` a gain **1.0, 0.5, 0.25**; **falso positivo** su `silence_1000ms.wav` a gain **1.0**. Gli altri cinque casi, compresi i tre `yes`, risultano classificati correttamente.
- Le soglie sono applicate secondo i due runtime originali previsti: Silero peak ≥ 0.5, microWakeWord cutoff e finestra da config del publisher. **Non** confondere l'uguaglianza dell'input audio con l'equivalenza dei modelli, delle finestre e del costo computazionale.
- Risultato campionario descrittivo: Silero 9/9, microWakeWord 5/9. I tre gain di ogni clip sono misure **correlate**, quindi 9/9 non è prova di accuratezza 100% in produzione e 5/9 non è una stima affidabile della qualità generale.

### Decisione di certificazione

**TAI-030 rimane E2 HOLD**: i fallimenti su parlato reale `no` e silenzio impediscono di attestare E3 sullo scope di questo corpus. L'inferenza tecnica è funzionante, ma non il comportamento richiesto. **TAI-002 resta E3 soltanto sul suo scope Linux CPU**. **Nessun E4/E5, nessuna modifica al registro dei 52 ID**.

Per un eventuale reintegro E3 di TAI-030 servono nuovi campioni naturali indipendenti (più parlanti, silenzio, musica, rumore, parlato in italiano/inglese) con etichette verificabili; riportare false-positive/false-negative rate per soglia e stabilità streaming. Solo dopo un benchmark convincente valutare risorse Android, licenze e integrazione. Non sostituire automaticamente Silero con microWakeWord per il peso minore.
