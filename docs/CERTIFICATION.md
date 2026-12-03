# Evidence and certification contract

This library extends **existing** App Factory E0–E5 evidence grades. It does not create a second Golden Registry.

| Level | Claim allowed | Required evidence |
|---|---|---|
| E0 | Candidate identified | URL, hypothesis, open gaps |
| E1 | Pinned-source candidate | Full source revision, exact file paths, source identity, stated rights and restrictions |
| E2 | Source-verified candidate | Relevant tests present; not proof they ran |
| E3 | Scoped certified donor | Exact-source test execution, actual inference quality, successful CI/runtime evidence, full pack integrity |
| E4 | Physical/device scoped | Real phone/platform runs, measured latency, RAM, thermal/battery and binary/package delta |
| E5 | Independent consumer | Successfully tested adaptation in a separate app with exact source evidence |

**Never** promote E2 based on a test script alone; E3 based on installation of bytes alone; E4 based on an emulator; E5 based on a PR without successful consumer tests.

## Threshold
Admission condition: total model pack assets (weights + required tokenizer, class labels, dictionaries and non-runtime files) < 10,000,000 bytes. Runtime/native library and APK/AAB size deltas are also recorded, without hiding them in the pack threshold. A single weight file under 10 MB is insufficient.

## Individual model record
- Canonical ID, upstream, 40-character source revision and original file URLs.
- Source assets, SHA-256 per downloaded artifact, declared/verified binary size and total pack bytes.
- Source/model/dataset/runtime licenses with distribution obligations and known conflicts.
- Input shape/sampling/resampling/tokenization and output semantics.
- False positives/negatives, latency, RAM, CPU, power and battery on named hardware.
- Exact run URLs, test fixtures, provenance and consumer delta.
- Privacy (local-only proof), failure modes, rollback and supported device scope.
- Status E0–E5. Statuses are **not** predictions of model quality.

No external content, model, translator or generated classification is certified solely by green CI for the catalog. No model is deployed to a user app without separate scope approval and consumer tests.

Source of process: App-Factory-Core `golden/governance/GOLDEN_SINGLE_DONOR_CAPABILITY_ADMISSION_v1.txt`; source baseline `44bdca48b0c27ee4692780ff666102dac2221b2b`.
