# Fast Track IA 5.9 — 20 E0, due blocchi da 10

Factory baseline: `riccardopinato/App-Factory-Core@814302aedbe1c2de8b7890b7a901ecb7211ef47e`.
TinyAI starting HEAD: `35a3d55b83d5602caaa8899fdeb7d9d2f3db0a4c`.
Canonical source: `registry/MODELS.json`; frozen campaign: 20 existing IDs, no new models.
All prior E3 source and evidence must remain intact.

## Batch 1 / 10

| ID | Distinct real E3 experiment required | Current gate |
|---|---|---|
| TAI-003 | Find publisher-authentic INT8 MobileNetV3 classifier; labeled positives/negatives | Wrong/missing INT8 checkpoint |
| TAI-005 | Specify independent full Face Detection wrapper+postprocess+image ground truth | Existing TAI-035 BlazeFace is not interchangeable |
| TAI-006 | Select new specific wake-word binary with original frontend and heldout voice | Family duplicates TAI-029–032 |
| TAI-007 | Pin genuine YAMNet INT8; audio corpus and classification | Float32 TAI-034 does not prove INT8 |
| TAI-009 | Real detector+recognizer+dictionary end-to-end OCR <=10 MB | Known 12,750,158 B combined candidate exceeds cap |
| TAI-010 | Pinned YOLO11n INT8 + labeled detection/mAP and rights audit | Exact checkpoint and AGPL obligations unverified |
| TAI-011 | Identify independent TinyStories checkpoint rather than duplicate children | TAI-016 and TAI-017 already E3 scoped |
| TAI-014 | Pinned YOLOv8n INT8 and labeled detection quality with rights | Model/AGPL and mAP missing |
| TAI-020 | Independently retest sensor anomalies without test-set threshold tuning | Prior heldout recall 0.833129 below 0.85 gate |
| TAI-022 | Representative consented positive/negative falls on real target sensors | Safety-critical false-negative evidence unavailable |

## Batch 2 / 10

| ID | Distinct real E3 experiment required | Current gate |
|---|---|---|
| TAI-024 | Complete neural translation pack, not standalone tokenizer | Missing original <10MB multilingual NMT |
| TAI-028 | Distinct OCR recognizer and real text transcription corpus | TAI-037 English E3 is not a generic OCR proof |
| TAI-038 | Original RNNoise C engine + model assets + clean/noisy speech | Source inventory alone not inference |
| TAI-039 | Reconstruct exact DTLN DSP / independent speech pairs | Prior SI-SDR positive only 2/6 |
| TAI-040 | Pin lite DeepFilterNet checkpoint and native DSP pack | Pack size and runtime unconfirmed |
| TAI-042 | Original Piper x_low ONNX, config and phonemizer | Complete under-cap pack not verified |
| TAI-044 | DeepLabV3 MobileNetV2 INT8 + annotated segmentation IoU | Publisher endpoint 403, INT8 variant missing |
| TAI-049 | Exact INT8 MobileFaceNet and disjoint labeled face pairs | Archive is not a pinned checkpoint |
| TAI-050 | Full Lyra encoder/decoder and clean speech round-trip | Whole pack/quality unknown |
| TAI-051 | Full lightweight EnCodec and real speech round-trip | Whole pack/quality unknown |

## Execution, evidence and promotion protocol

`scripts/e0_campaign_batches.py --batch {1,2}` produces a 10-entry
machine-readable status ledger. GitHub Actions runs two separate jobs
(`tinyai-e0-two-batches.yml`, max-parallel 2, fail-fast false), retaining
their output as independent artifacts.

**Important:** these are *evidence qualification jobs*, not 20 functional
test jobs. They run offline against canonical recorded evidence and explicitly
do not promote E0 to E3. A green report means only that catalog integrity
and batch scope passed.

For any later E3 promotion in this same cumulative effort:
1. Identify exact model/publisher commit and each complete asset SHA-256.
2. Prove total packaged model assets strictly less than 10,000,000 bytes.
3. Execute exact-source model+pre/post-processing runtime, representative
   positive and negative original/heldout fixtures and scoped quality gates.
4. Save the original test script, fixtures provenance, metrics, exact commit
   and complete successful GitHub Actions run URL.
5. Update only the corresponding registry record and generated reports using
   existing validation and immutability tests, never replace history.
6. For mobile E4 and commercial integration E5, require independent physical
   device/provider/licensing checks. Never infer these from Linux E3.
7. Keep unresolved records in E0/HOLD with the exact next gate; do not make
   near-identical family entries appear independently certified.

Sources: [FastTrack 5.8 E0 review](FASTTRACK58_ALL21_E0_RESULTS.md)
and [Golden Single-Donor Capability Admission](https://github.com/riccardopinato/App-Factory-Core/blob/814302aedbe1c2de8b7890b7a901ecb7211ef47e/golden/governance/GOLDEN_SINGLE_DONOR_CAPABILITY_ADMISSION_v1.txt).

**Actual promotions from this branch at creation: 0.**

## Wave 5.9b — TAI-038 original native RNNoise inference experiment

The batch-2 candidate TAI-038 now has an independent *functional*
GitHub Actions lane `rnnoise-original-native-inference`:

- clone original `xiph/rnnoise` at fixed
  `70f1d256acd4b34a572f999a05c87bf00b67730d`;
- `autogen.sh` fetches publisher model archive whose SHA-256 must equal
  `0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37`;
- native Autotools C compilation, emit independently readable
  `weights_blob.bin`, record its actual byte length and digest;
- **execute** upstream `examples/rnnoise_demo` on reproducible 48-kHz
  PCM16 samples with mixed harmonic/noise signal and a noise-only negative,
  assert exact output length and non-identical output, capture RMS/peak/hash;
- retain CI result `tai-038-native-inference-diagnostic` as JSON artifact.

The scripted input is SYNTHETIC. This can demonstrate original native
graph/DSP execution, *if and only if the workflow actually passes*; it
cannot establish enhancement on human speech, perceptual fidelity, enough
independent positive/negative data, the full runtime package size, commercial
redistribution or Android behavior. Accordingly TAI-038 remains E0/HOLD
until evidence for all required E3 gates exists.

Technical sources:
- [Xiph original README](https://github.com/xiph/rnnoise/blob/70f1d256acd4b34a572f999a05c87bf00b67730d/README)
- [Pinned model_version](https://github.com/xiph/rnnoise/blob/70f1d256acd4b34a572f999a05c87bf00b67730d/model_version)
- [Original loadable weights writer](https://github.com/xiph/rnnoise/blob/70f1d256acd4b34a572f999a05c87bf00b67730d/src/write_weights.c)

