# Fast Track IA 4.3 — TinyAI batch 2

Source: [ESPHome micro-wake-word-models](https://github.com/esphome/micro-wake-word-models/tree/40ff33f57f8fc6ad71a75ef085abbf742495b225) (Apache-2.0; project README explicitly covers `.tflite` weights, JSON manifests and NOTICE).

Two separately pinned model variants of the existing family **TAI-006**:
- TAI-029 microWakeWord v2 Okay Nabu: weights 60,264 B + manifest 386 B = **60,650 bytes**.
- TAI-030 microWakeWord v2 VAD: weights 34,328 B + manifest 373 B = **34,701 bytes**.

Both variants are trained for English and have separate model-specific thresholds and tensor arena requirements. The CI test downloads exact Git-blob verified assets and opens the TFLite graph with zero-feature input; it tests file integrity and runtime compatibility **not** wake-word/VAD accuracy. The native TFLite Micro runtime, audio frontend, permissions, integration in Flutter/Android and physical testing remain unresolved.

An E1 candidate is never called certified; promote to E2 only after source SHA-256, full-pack size and executed graph evidence. An E3 claim requires meaningful real audio examples and version-pinned runtime evidence. No model binary is committed to this catalog.

## Discovery output — real source checks

CI discovery: https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47084654442. Both matrix jobs succeeded with exact Git blob identity, SHA-256 per asset and actual CPU TFLite invocation on synthetic input.

| ID | Full pack B | .tflite SHA-256 | Composite pack digest |
|---|---:|---|---|
| TAI-029 | 60,650 | `0689abe1912a95a3318a0d8cb2e67bad0cbcfe3e24dd6e050c75debddfb6f891` | `eabd6198a7a44d4ee89d6455bbf1ae9e9af30247aa6e698e4aac42962a813292` |
| TAI-030 | 34,701 | `7aa4db6d5fb7c5358609f6931e7847d303c16a43d178638bc14104f50d7eff5f` | `55d30538e908f64b6846fc41a329c20ca45b1c147f4fd568039e1da98120d828` |

Input tensor int8 `[1,3,40]`, output uint8 `[1,1]`, valid numerical outputs. This does **not** establish keyword recognition or VAD accuracy and is intentionally graded **E2**, not E3. The next CI repeats inference pinned to the measured hashes. The model family TAI-006 remains its own E0 entry.
