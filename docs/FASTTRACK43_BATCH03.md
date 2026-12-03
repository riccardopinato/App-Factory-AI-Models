# Fast Track IA 4.3 / batch 3 — source intake and parallel verifications

Source HEAD pinned, no weights committed and **three independent jobs**. New entries append-only:

- TAI-031: Hey Jarvis V2, `hey_jarvis.tflite` 52,272 bytes + manifest 388 bytes, total **52,660**; source ESPHome `40ff33f57f8fc6ad71a75ef085abbf742495b225`. English wakeword.
- TAI-032: Hey Mycroft V2, `hey_mycroft.tflite` 57,248 bytes + manifest 390 bytes, total **57,638**; source ESPHome `40ff33f57f8fc6ad71a75ef085abbf742495b225`. English wakeword.
- TAI-033: TensorFlow Lite Micro Person Detection, model `person_detect.tflite` **300,568 bytes**, 96×96 INT8 grayscale input; source `4952ab5ce4a291ec56a8e427b45756590601d4d0`. Model targets **person / not person**, not generic 1000-class MobileNet or face identity detection.

All three listed as **E1** until exact source download, full SHA-256 and relevant executed tests are observed. Source Git blob sizes do NOT substitute for runtime proof. TAI-033 uses two original source BMP fixtures and tests whether each prediction favors its proper binary class, rather than only invoking synthetic image tensors.

License: both upstream repositories are Apache-2.0; ESPHome explicitly covers all weights and manifests. Android runtime, audio frontend, voice false-positive rates, model visual generalization and app integration remain unverified.

Source provenance: https://github.com/esphome/micro-wake-word-models/tree/40ff33f57f8fc6ad71a75ef085abbf742495b225/models/v2 and https://github.com/tensorflow/tflite-micro/tree/4952ab5ce4a291ec56a8e427b45756590601d4d0/tensorflow/lite/micro/examples/person_detection .

## Verification discovered on source PR (2026-12-03)

Real CI [discovery run](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47085893856) performed direct pinned-source downloads and Git SHA-1 + SHA-256 checks.

| ID | Verified pack / binary | Model SHA-256 | Executed scope |
|---|---:|---|---|
| TAI-031 | 52,660 B | `21a7976add39ee24ec96c63d96b7aaa18e24d1d9824b963e451da8feb4b78b77` | Linux TFLite graph invoke on zero-feature synthetic input; E2, audio recognition NOT verified |
| TAI-032 | 57,638 B | `c2a9b6ed51182db72e014781d5a4ece1929dc232a40b5b4be384f0295f0e1571` | Linux TFLite graph invoke on zero-feature synthetic input; E2, audio recognition NOT verified |
| TAI-033 | 300,568 B | `808cfdfc0cf3a6fa6f6fa26bfa379ea97c16d5db7334637766e39c3408502e9d` | **HOLD** — model authentic, standard Linux TFLite runtime 2.14.0 raises `quantized_dimension must be in range`, so no actual person classification established |

Next pinned CI runs per-file hash gates for TAI-031/032 and **explicitly detects/documented HOLD** for TAI-033. This is not a test pass for person classification. Preserve TAI-033 as a sourced E1 blocked candidate for native MicroInterpreter validation. Do not copy model into apps.

Additional regression boundary: binary model is SHA-verified, but TFLite interpreter initialization fails before any official BMP images can be evaluated. Original fixture download/integrity remains separately unverified; no claimed image classification. This CI job checks for the exact known incompatibility and records HOLD, not a successful detector.
