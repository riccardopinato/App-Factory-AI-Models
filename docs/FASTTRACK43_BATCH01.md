# Fast Track IA 4.3 — TinyAI candidate triage, 28 IDs

Real workflow: 2 independent source model pipelines (TAI-002 Silero ONNX; TAI-004 Model2Vec), plus deterministic read-only triage of all 28 entries and existing E2 source checks. Output from this PR is a source/model pack admission effort, **not automatic app integration or certification**.

Gate criteria: (1) immutable source ref and SHA-256; (2) complete pack <10,000,000 bytes; (3) model/source/runtime license review; (4) actual relevant inference with evidence; (5) Android/Flutter inference, APK delta, and physical-device validation separately.

Existing TAI-001/TAI-013 are preserved. No new binaries are committed into GitHub history. Each model uses a separate CI lane; failures become per-ID HOLD without removing the catalog record.

CI outputs record actual verified sizes, SHA-256, runtime and test results. Promote to E2/E3 only on evidence, recording the exact head run; never assume a green inventory scan certifies accuracy.

## Real verification (initial unpinned-digest discovery, then SHA-256 locked re-test)

Discovery GitHub Actions: https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47083705515 — two independent Linux CPU inference jobs both passed.

| Canonical ID | Full model pack | SHA-256 | Executed evidence |
|---|---:|---|---|
| TAI-002 Silero ONNX | 2,204,103 B | `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31` | Upstream pinned speech fixture (800 × 512 sample windows): speech peak 0.99999; 1-second silence peak 0.03904. |
| TAI-004 Model2Vec potion-base-2M | 8,464,655 B (seven required files) | composite `117a39060380268a7d75713f6ba07b0c4a3b423359c26a5902d89de873ca25de` | 64-dimensional embeddings; English paraphrase cosine 0.7536 vs unrelated -0.0059. |

Model2Vec composite digest is calculated by concatenating, in the `REQUIRED` order, each UTF-8 path + NUL + decimal byte size + NUL + raw 32-byte SHA-256 of the file, then SHA256 of that stream. Individual hashes are stored in the canonical model registry.

An initial sample PASS is not a robust benchmark. Current statuses remain E2 pending exact-head pinned rerun and scoped donor validation. No Android/iOS device execution, multilingual accuracy, physical memory/battery, distribution or consumer release is claimed.


## E3 scoped admission — two donors, not app-ready

Exact-head pinned digest CI [run](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47083961679) against source head `a6b32520a0aa7495fef7607f4d6509398b2b9a7f`: all five jobs passed, including Silero and Model2Vec inference, checksum validation, catalog checks, fastText and MicroSpeech existing regressions.

Promoted TAI-002 and TAI-004 to **E3 only for the exact Linux CPU regression tasks** described in `registry/MODELS.json.certification_scope`. This is not a license to claim Android quality, Italian retrieval precision, store readiness or lightweight mobile runtime. No model binaries committed; SHA-256 and source revision are immutable.

New model2vec CI additionally materializes `pack.json` compatible with the offline model store and revalidates every asset before inference. No device proof E4 nor consumer proof E5.
