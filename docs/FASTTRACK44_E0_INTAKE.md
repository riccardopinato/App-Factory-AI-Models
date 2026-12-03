# Fast Track IA 4.4 — E0 inventory and current model reuse

**Baseline:** App-Factory-Core `44bdca48b0c27ee4692780ff666102dac2221b2b`, App-Factory-AI-Models `7c866c6e968368d7f6c6c4d819f1a66818b4e870`, 3 December 2026.

All **23 E0** original model/family candidates are reviewed without deleting IDs and without confusing a parent family with child models already verified. See machine-readable [23-ID triage](../reports/FASTTRACK44_E0_23_TRIAGE.json).

### Reuse, don't recertify

- TAI-006 generic microWakeWord family: concrete independent TAI-029–032 E2; no need to redo four existing SHA/inference jobs.
- TAI-005 Face Detection: raw BlazeFace model TAI-035 E2; not equivalent to postprocessed full face detector.
- TAI-007 YAMNet INT8: TAI-034 float32-I/O YAMNet E2; **not** evidence for an INT8-I/O model.
- TAI-003 MobileNetV3 INT8: TAI-036 float32 image embedder E2; **not** an INT8 classifier.
- TAI-011 TinyStories combined, TAI-012 combined XGBoost/LightGBM, TAI-009 combined OCR: check separately tracked variants rather than duplicating tests.

### Hard limits and realistic HOLD

- TAI-010 YOLO11n, TAI-014 YOLOv8n: Ultralytics AGPL/Enterprise licensing demands separate approval for proprietary commercial apps.
- TAI-018–023 and TAI-025–026: training/validation artifacts do not exist; XGBoost/LightGBM/fastText alone are frameworks, not trained donor weights. TAI-022 fall detector is safety-critical and needs strong measured false-negative evidence.
- TAI-024: SentencePiece is a tokenizer, **not** a multilingual neural translator.
- TAI-027: PaddleOCR documentation lists detector around 4.7 MB, candidate pending verified exact package/rights.
- TAI-028: PP-OCRv4 general mobile recognizer listed at 10.5 MB (over our hard limit); English-specific variant listed at 7.5 MB, language scope and required dictionary must be verified. TAI-009 det+rec combined is not automatically under 10 MB.
- TinyStories 1M/3M candidate checkpoints need tokenizer, representative quality and valid mobile inference, not general purpose generative certification.

### Pilot: TAI-015 MediaPipe Hand Landmarker

Official v1 FP16 [task bundle](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task). CI measures **complete .task file** including embedded assets and records immutable SHA-256, archive structure and direct MediaPipe Python Task inference on a featureless white image. This tests that the *task runtime* can load and execute, **not** actual hand detection accuracy, gesture inference, Android integration or commercial distribution rights.

### Gates next

Source integrity and manifest under 10MB → exact PIN hash → repeat only TAI-015 model job → grade E1/E2 only with evidence. Independently pursue CPU-only release ARM64 runtime size instead of re-running old Flutter debug +43.56MB experiment.

## TAI-015 real source discovery and publisher SHA-256 lock

[GitHub Actions discovery run](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47089868437) succeeded on the official Google FP16 task file, **7,819,105 bytes** (strictly under 10,000,000 B), SHA-256 `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`. The bundled ZIP contains two TFLite models: 2,339,878 B palm/hand detector and 5,478,949 B hand landmarks detector. Python MediaPipe Tasks loaded and actually evaluated a 256×256 blank white RGB image with zero hands detected. This is a useful **E2 technical compatibility/source test**, NOT E3 recognition accuracy on actual hands, NOT Android runtime proof, and NOT pretrained model redistribution rights. Rerun only the affected TAI-015 job against its immutable SHA-256.
