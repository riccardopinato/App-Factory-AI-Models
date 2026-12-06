## FastText E3 — SMS spam TAI-026

Lo stesso plugin Rust/JNI già integrato per TAI-001 può ora caricare anche il checkpoint E3 `TAI-026` per distinguere **SMS inglesi spam/ham**. Il file originale pesa 705.637 byte e viene controllato con SHA-256 prima dell'inferenza. Non dichiarare qualità su email, italiano o messaggi moderni.

`TAI-025` (sentiment di recensioni inglesi) resta **HOLD**: il test di inferenza reale sul motore Rust ha restituito una probabilità fuori dall'intervallo valido. Il suo checkpoint E3 è conservato, ma NON è abilitato nell'adapter Android.

L'asset originale TAI-026 è custodito in un artifact GitHub Actions con retention finita. Per recuperarlo con `gh` (autenticazione GitHub Actions):

```bash
gh run download 47215485333 --repo riccardopinato/App-Factory-AI-Models --name fasttrack51-e0-spam-pinned-source-experiment --dir build/original-ftz-artifact
python3 -m scripts.prepare_e3_fasttext_task_packs --model-id TAI-026 --output-dir build/e3-ftz --artifact-dir build/original-ftz-artifact
```

Dopo aver verificato la licenza prima di includere il modello nell'APK:

```dart
final ai = TinyAiFastText();
await ai.openE3(modelId: 'TAI-026', modelBytes: smsSpamModelBytes);
final report = await ai.identify('Congratulations you won a free prize');
// report['label'] è "spam" o "ham"; report['confidence'] è lo score
await ai.close();
```

La compatibilità del motore nativo e il test Rust Linux non equivalgono a E4 Android o ad autorizzazione di ridistribuzione.


---

# TinyAI fastText E3 — riconoscimento 176 lingue offline

Plugin Flutter/Android **indipendente** per TAI-001. Il motore è [fasttext-pure-rs](https://github.com/silvermine/fasttext-pure-rs) MIT, versione sorgente fissata a commit `0c51999f44f6dacec8a0ea9793967efb728201fc`; accetta l'esatto file compresso originale Facebook `lid.176.ftz`.

## Modello originale (non committato)
```bash
python3 -m scripts.prepare_e3_app_pack --model-id TAI-001 --output-dir build/e3-app-packs
```
Il file `build/e3-app-packs/TAI-001/lid.176.ftz` è 938.013 byte e SHA256 `8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83`.

## Dipendenza Android e primo build
L'app richiede **Rust stable, target `aarch64-linux-android` e `cargo-ndk`** per produrre `libtinyai_fasttext.so`. Il plugin Gradle lancia automaticamente `cargo ndk` quando genera le JNI libraries ARM64; su una macchina senza Rust il build fallisce in modo esplicito, non simula un adapter pronto.

```bash
rustup target add aarch64-linux-android
cargo install cargo-ndk --locked
```

Dopo aver verificato i diritti del checkpoint, includere il modello originale nella cartella `assets/tinyai/` dell'app.

```yaml
dependencies:
  tinyai_fasttext:
    path: ../tinyai_fasttext
flutter:
  assets:
    - assets/tinyai/lid.176.ftz
```

```dart
import 'package:flutter/services.dart';
import 'package:tinyai_fasttext/tinyai_fasttext.dart';

const ai = TinyAiFastText();
final asset = await rootBundle.load('assets/tinyai/lid.176.ftz');
await ai.openOriginal(asset.buffer.asUint8List(asset.offsetInBytes, asset.lengthInBytes));
final result = await ai.identify('Buongiorno, come stai?');
// {'modelId':'TAI-001','language':'it','confidence':...}
await ai.close();
```

Nessuna connessione rete nell'app, nessuna trasmissione testi, niente traduzione. Restano separati verifica licenza del checkpoint (registry `review_required`), inferenza reale sul telefono, compatibilità 16KB ELF, dimensione APK e certificazione E4. I modelli sentiment/spam TAI-025/026 non sono automaticamente collegati a questa API: i loro artifact originali richiedono un pack stabile prima dell'integrazione.
