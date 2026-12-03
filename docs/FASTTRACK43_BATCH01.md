# Fast Track IA 4.3 — TinyAI candidate triage, 28 IDs

Real workflow: 2 independent source model pipelines (TAI-002 Silero ONNX; TAI-004 Model2Vec), plus deterministic read-only triage of all 28 entries and existing E2 source checks. Output from this PR is a source/model pack admission effort, **not automatic app integration or certification**.

Gate criteria: (1) immutable source ref and SHA-256; (2) complete pack <10,000,000 bytes; (3) model/source/runtime license review; (4) actual relevant inference with evidence; (5) Android/Flutter inference, APK delta, and physical-device validation separately.

Existing TAI-001/TAI-013 are preserved. No new binaries are committed into GitHub history. Each model uses a separate CI lane; failures become per-ID HOLD without removing the catalog record.

CI outputs record actual verified sizes, SHA-256, runtime and test results. Promote to E2/E3 only on evidence, recording the exact head run; never assume a green inventory scan certifies accuracy.
