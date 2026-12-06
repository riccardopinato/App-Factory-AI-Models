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
