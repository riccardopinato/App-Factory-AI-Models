# TinyAI roadmap — 2026-12-03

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

- [x] P0 / Personal library — Imported 15 previously mentioned/split families, **28 total**, without claiming binary licenses or accuracy. Added append-only `register_candidate` CLI and user-facing GitHub Issue template.
- [ ] P1 / Flutter adapter — Experimental `packages/tinyai_flutter` source written with SHA-256 verified-byte loading, fake backend unit tests and an Android CI APK build/delta job. **Needs exact-head green results before checked off.**
- [ ] P1 / TFLM graph inference — Python tflite-runtime probe on pinned English Micro Speech classifier synthetic spectrogram. Needs successful CI. This does not constitute spoken-audio recognition.
