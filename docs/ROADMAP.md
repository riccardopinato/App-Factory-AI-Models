# TinyAI roadmap — 2026-12-03

> **Roadmap operativa attuale:** [Fast Track IA 4.8 — certificazione massiva parallela in quattro corsie](FASTTRACK48_PARALLEL_CERTIFICATION_ROADMAP.md), con [coda JSON 37/37 ID](../reports/FASTTRACK48_PARALLEL_QUEUE.json). Questo documento conserva lo storico delle fasi precedenti, anche quando i vecchi checklist non sono stati aggiornati dopo evidenze successive. Lo stato canonico dei modelli resta `registry/MODELS.json`; il piano 4.8 non modifica i livelli E0–E5.

- [x] P0 / Phase 1 — Initialize GitHub repo, source-controlled catalog, provenance policy and test infrastructure.
- [x] P0 / Phase 2 (catalog) — Record 12 proposed families plus TFLM Micro Speech pinned-source E2 pilot, including license and missing-weight caveats.
- [x] P0 / Phase 2 (first source fetcher) — Implement explicit allowlisted-by-schema, immutable-source download with Git SHA-1, byte count and SHA-256 checks; CI verifies official Micro Speech source assets. **This is not model inference or commercial distribution rights.**
- [ ] P0 / Phase 2 (complete model intake) — Select model files for all candidates, confirm licenses including training data, generate SHA-256 and full pack size for each permitted asset.
- [ ] P1 / Phase 3 — Real on-device Flutter/Android adapters with native runtime and actual inference. Offline-only staging/activation contract exists; runtime integration remains pending.
- [ ] P1 / Phase 4 — Task-specific quality, power, latency, RAM and APK delta benchmarks.
- [ ] P1 / Phase 5 — E3 donor certification with exact-source executed tests; E4 real phone as applicable.
- [ ] P2 / Phase 6 — Independently test Notes, Omni Cleaner and Art Drift integrations; separate app PRs.
- [ ] P2 / Phase 7 — Incremental version update scans, deprecation and capability catalog link.

## Hard gates
- Do not claim runtime tests passed from downloaded model files or a successful Git SHA-1/256 check.
- No third-party model redistribution or consumer build unless model/data/runtime license obligations are assessed.
- No new cloud infrastructure, paid inference service or app repo edit is authorized by this catalog.
- Keep source commit, verified binary, native runtime and actual consumer evidence separately in every record.

- [x] P0 / Phase 2 (fastText exploratory pilot) — Actually download `lid.176.ftz`, measure 938,013 B, record SHA-256 and execute English/Italian/French/Spanish sample inference in Linux CI; pin digest in later CI. Still **not** an Android or Flutter implementation.

- [x] P0 / Personal library — Imported 15 previously proposed or split families (28 total); append-only intake and immutable evidence gates; human-readable generated index.

- [x] Fast Track IA 4.3 2026-12-03 — 28/28 IDs assessed, two independent model-source inference lanes on exact immutable versions, complete pack manifests+hashes; TAI-002 and TAI-004 E3 **Linux-only scoped**, exact CI https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47083961679. No Android/iOS/Italian semantic or E4/E5 claims.
- [ ] P1 Mobile — select CPU-only native adapter and measure optimized ARM64 release APK delta; old Flutter LiteRT debug adapter measured +43.56MB and is HOLD (issue #4).

- [ ] Fast Track IA 4.3 batch 2 — Two separate ESPHome microWakeWord V2 model versions (TAI-029 and TAI-030) source-pinned to Git commit 40ff33f57f8fc6ad71a75ef085abbf742495b225. two Linux TFLite graph CI runs passed with source SHA-256, E2 only (no audio accuracy or Android).

- [x] Fast Track IA 4.3 batch 3: Wakeword V2 Hey Jarvis (52,660 B) and Hey Mycroft (57,638 B) E2 synthetic TFLite execution with pinned commit+digests; actual voice accuracy still pending.
- [ ] TFLM person detector (TAI-033) source-verified 300,568 B — HOLD: standard Linux tflite-runtime 2.14.0 cannot import model (per-channel quantization dimension); native TFLM MicroInterpreter proof and mobile release size needed. No E2/E3 inference promotion.

- [ ] Fast Track IA 4.3 incremental: new impact-gated CI preserves prior verified model evidence; only altered model inputs or dependent code run model jobs. Source verified and synthetic Linux TFLite graph executed for TAI-034 YAMNet 4,126,810 B, TAI-035 BlazeFace 229,746 B and TAI-036 MobileNetV3 image embedder 4,117,670 B. E2 ONLY; licenses, representative accuracy and Android runtime still pending.

- [x] Fast Track IA 4.3 Google Coral MobileNetV2 INT8: 3,605,643 B model+labels, SHA-256 per asset, source revision 5020de9386ff370dcc1f63291a2d0f98eeb98adb, real labeled `cat.bmp` predicted top-1 class 286 in Linux CPU, E2 until pinned CI and E3 scoped admission.

- [x] MobileNetV2 INT8 TAI-008 E3 scoped Linux CPU: SHA256-locked model+labels and real official cat.bmp classification expected class 286 top-1; [CI PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47088363556). General ImageNet quality, model weights rights and Android adapter still pending.

- [x] Fast Track IA 4.4 E0 triage: all 23 outstanding candidates mapped to exact checkpoint vs training vs license vs family reuse; no duplicate model certification, no deletions. TAI-015 official Hand Landmarker FP16 task model measured at 7,819,105 B, source SHA256 locked and real Tasks blank-image CPU runtime smoke observed in CI; E2 limited, not E3 hand landmark accuracy. Exact pinned rerun pending.

- [ ] Hand Landmarker positive input — verify original Google sample woman_hands.jpg and at least one 21-landmark hand with pinned v1 FP16 bundle; no claim of general accuracy, physical device, model redistribution or production suitability.

- [x] Hand Landmarker TAI-015 real positive image: official 640x960 woman_hands.jpg produced 2 hands with 21 landmarks each, blank negative 0; pinned model SHA256 and fixture SHA256, scoped E3 Linux MediaPipe Tasks only; device/rights pending.

- [x] Fast Track IA 4.4 P1 runtime build-size laboratory: Flutter ARM64 release baseline 15,045,239 B vs CPU-only TensorFlow Lite 2.17 + pinned 18,800 B TAI-013 18,637,793 B, **+3,592,554 B**. Verified real release APK compilation and JNI member (3,549,376 B); actual Android device inference, 16KB page alignment and rights remain pending. [Exact measured run](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47090148741). Heavy benchmark only via workflow_dispatch, not re-run for unrelated model catalog edits.

- [ ] Fast Track IA 4.4 OCR intake: PP-OCRv4 TAI-027 detector and TAI-037 distinct English recognizer full inference TAR and dictionary measured in two CI lanes; E0 until exact archive SHA-256, complete pack and rights evidence. Generic recognizer TAI-028 and combined TAI-009 remain separate. No OCR inference implied.

- [x] Fast Track IA 4.4 OCR source: official PaddleOCR TAI-027 detector 4,923,617 B complete and English TAI-037 recognizer 7,826,541 B incl. dictionary, publisher digests pinned; individual E1, NO OCR inference. Combined TAI-009 minimum 12,750,158 B >10MB HOLD.

- [x] Fast Track IA 4.5: compact fastText LID 938,013 B, 34/34 hand-authored app phrases correct on six languages IT EN ES FR DE PT, E3 strictly Linux suite, [CI PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47097660366); CC-BY-SA rights and mobile remain unresolved.

- [x] Fast Track IA 4.5: original Google PaddleOCR PP-OCRv4 TAI-027 and TAI-037 sources downloaded and Python Paddle3 CPU PIR model graph executed on generated real text pixels. Finite tensors [1,1,640,640] detector and [1,40,97] recognition. E2 scoped Linux inference only, no decoded text or real document accuracy. [CI proof](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47098290458).

- [x] Fast Track IA 4.5: actual Google Maven AAR behind `org.tensorflow:tensorflow-lite:2.17.0` is relocated `com.google.ai.edge.litert:litert:1.0.1`; 6,487,444 B original AAR SHA256 pinned and ARM64 JNI has three 16KB-aligned ELF PT_LOAD segments. [source test](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47098400271). APK zipalign and physical inference remain unverified.

- [ ] Fast Track IA 4.6: source-pinned TAI-037 English CTC decode of 12 generated text images, actual [12/12 normalized matches](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47099727773), with 4 phrases and 3 font renderings. Strict packet+dictionary SHA/size check and CI gate must pass before scoped E3; Android/real photos remain unverified.

- [x] Fast Track IA 4.6: source SHA256 locked TAI-037 English PP-OCRv4 CTC actual text predictions: 12/12 generated text images matched **after normalized case/punctuation/space**, full source archive+English dictionary composite digest verified and fail-closed CI PASS [https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47100283914](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47100283914). E3 limited to this Linux Paddle3 original runtime fixture; real photos, combined over10MB, commercial weights rights and Android remain open.

- [x] Fast Track IA 4.7 — real official Google AudioSet `miaow_16k.wav` vs silence on TAI-034; real official Google MediaPipe portrait vs white blank on TAI-035. Both exact model+fixture SHA256 locked and executed with Linux MediaPipe Tasks CPU 0.10.21; source HEAD `e702881ad127d5110174ee02db8a3b8936ecb33e`, exact functional CI https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47108286585 PASS. Promoted two existing IDs to **E3 narrow fixture-specific only**. All other model inference jobs skipped; total 37: 21 E0 / 1 E1 / 7 E2 / 8 E3, E4/E5 zero; rights and physical mobile in HOLD. Full report [FASTTRACK47_REAL_FUNCTIONAL.md](FASTTRACK47_REAL_FUNCTIONAL.md).

- [x] Fast Track IA 4.8 / Wave 1 vision: **TAI-036 E3 strictly fixture-scoped**; original Google portrait+hand photos SHA-verified, 6/6 deterministic same-image transform rankings above unrelated original photo, Linux MediaPipe Tasks CPU 0.10.21. [Exact executable CI PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47112387734); Art Drift-scale semantic retrieval, Android device and rights unverified. Full [Wave 1 result](FASTTRACK48_WAVE1_RESULTS.md).

- [x] Fast Track IA 4.8 / Wave 1 OCR: **TAI-027 E3 solo su mappa DB/contorni** da immagine demo ufficiale PaddleOCR SHA256 originale (32 regioni candidate) vs blank 0. Unpacked pack completo 4,923,617B con SHA256 composito. [CI pinned PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47113203270). **Nessun ground truth box, OCR end-to-end, Android o diritti commerciali**. [Report Wave 1](FASTTRACK48_WAVE1_RESULTS.md).
