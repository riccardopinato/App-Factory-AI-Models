# Fast Track IA 4.3 / batch 3 — source intake and parallel verifications

Source HEAD pinned, no weights committed and **three independent jobs**. New entries append-only:

- TAI-031: Hey Jarvis V2, `hey_jarvis.tflite` 52,272 bytes + manifest 388 bytes, total **52,660**; source ESPHome `40ff33f57f8fc6ad71a75ef085abbf742495b225`. English wakeword.
- TAI-032: Hey Mycroft V2, `hey_mycroft.tflite` 57,248 bytes + manifest 390 bytes, total **57,638**; source ESPHome `40ff33f57f8fc6ad71a75ef085abbf742495b225`. English wakeword.
- TAI-033: TensorFlow Lite Micro Person Detection, model `person_detect.tflite` **300,568 bytes**, 96×96 INT8 grayscale input; source `4952ab5ce4a291ec56a8e427b45756590601d4d0`. Model targets **person / not person**, not generic 1000-class MobileNet or face identity detection.

All three listed as **E1** until exact source download, full SHA-256 and relevant executed tests are observed. Source Git blob sizes do NOT substitute for runtime proof. TAI-033 uses two original source BMP fixtures and tests whether each prediction favors its proper binary class, rather than only invoking synthetic image tensors.

License: both upstream repositories are Apache-2.0; ESPHome explicitly covers all weights and manifests. Android runtime, audio frontend, voice false-positive rates, model visual generalization and app integration remain unverified.

Source provenance: https://github.com/esphome/micro-wake-word-models/tree/40ff33f57f8fc6ad71a75ef085abbf742495b225/models/v2 and https://github.com/tensorflow/tflite-micro/tree/4952ab5ce4a291ec56a8e427b45756590601d4d0/tensorflow/lite/micro/examples/person_detection .
