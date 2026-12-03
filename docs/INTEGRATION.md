# TinyAI integration contract

## Storage and provenance
Consumer has one `pack.json` manifest defining assets with relative paths, exact bytes and SHA-256. Never trust a filename/extension alone. A trusted catalog may supply a manifest, but it does not automatically grant network download or installation.

## Lifecycle
`NOT_INSTALLED -> STAGED -> VERIFYING -> READY`; failures terminate without changing `active.json`. Updates store separate immutable versions before atomically updating the active pointer. Preserve user notes, events, photos, and all user-owned data when removing a model.

`scripts/pack_store.py` is a standard-library, offline-only reference for staging and activating **locally supplied** files. It implements no Android SDK lifecycle, Flutter plugin or model inference; never mislabel it as a tested on-device adapter. For devices, wrap a native runtime after separate device-specific validation.

## Data flow
User consent if input has sensitive data -> preprocess locally -> verified loaded model -> infer locally -> postprocess -> user confirmation for destructive or content-writing actions.

Sample commands:
```bash
python3 scripts/validate_registry.py
python3 -m unittest discover -s tests -v
python3 scripts/pack_store.py verify --manifest /path/pack.json --source-dir /path/pack-files
python3 scripts/pack_store.py install --manifest /path/pack.json --source-dir /path/pack-files --store-dir /path/user-model-store
```
Only local paths are accepted; no network requests or paid APIs.
