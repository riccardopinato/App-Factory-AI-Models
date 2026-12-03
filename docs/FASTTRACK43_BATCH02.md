# Fast Track IA 4.3 — TinyAI batch 2

Source: [ESPHome micro-wake-word-models](https://github.com/esphome/micro-wake-word-models/tree/40ff33f57f8fc6ad71a75ef085abbf742495b225) (Apache-2.0; project README explicitly covers `.tflite` weights, JSON manifests and NOTICE).

Two separately pinned model variants of the existing family **TAI-006**:
- TAI-029 microWakeWord v2 Okay Nabu: weights 60,264 B + manifest 386 B = **60,650 bytes**.
- TAI-030 microWakeWord v2 VAD: weights 34,328 B + manifest 373 B = **34,701 bytes**.

Both variants are trained for English and have separate model-specific thresholds and tensor arena requirements. The CI test downloads exact Git-blob verified assets and opens the TFLite graph with zero-feature input; it tests file integrity and runtime compatibility **not** wake-word/VAD accuracy. The native TFLite Micro runtime, audio frontend, permissions, integration in Flutter/Android and physical testing remain unresolved.

An E1 candidate is never called certified; promote to E2 only after source SHA-256, full-pack size and executed graph evidence. An E3 claim requires meaningful real audio examples and version-pinned runtime evidence. No model binary is committed to this catalog.
