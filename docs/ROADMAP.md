# TinyAI roadmap — 2026-12-03

- [x] P0 / Phase 1 — Initialize GitHub repo, source-controlled catalog, README, provenance policy and test infrastructure.
- [x] P0 / Phase 2 (catalog admission) — Record 12 proposed families plus TFLM Micro Speech as a pinned-source pilot, including unresolved license/weight checks. **This is cataloging, not importing 13 pretrained binaries.**
- [ ] P0 / Phase 2 (binary ingestion) — Obtain immutable distribution artifacts, SHA-256, full bytes, model and dataset license checks; stage only licensed models.
- [ ] P1 / Phase 3 — Implement real Flutter/Android adapters with appropriate runtime; demonstrate inference with a licensed reference pack. Current installer supports local verified packs only.
- [ ] P1 / Phase 4 — Task-specific quality, power, latency, RAM and APK delta benchmarks.
- [ ] P1 / Phase 5 — E3 donor certification with exact-source executed tests; E4 real phone as applicable.
- [ ] P2 / Phase 6 — Independently test Notes, Omni Cleaner and Art Drift integrations; separate app PRs.
- [ ] P2 / Phase 7 — Incremental version update scans, deprecation and capability catalog link.

## Gates / blockers
1. The repository cannot claim loaded or usable model bytes until checksum-verified source binaries actually exist.
2. Model/data redistribution licenses and any commercial copyleft requirements must be assessed individually.
3. No vendor API, paid service or online inference is required for catalog CI.
4. App Factory Core and original app repositories are not modified by this initiative.
