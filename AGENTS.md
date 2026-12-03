# Agent instructions — App-Factory-AI-Models

1. Read App-Factory-Core/CURRENT.yaml and the active Master, Golden Index/Registry once per work session; pin baseline SHA. Do not copy stale rules.
2. Repo is a catalog/adapter source: modifying it **does not authorize** changing app repositories, Core Golden, cloud resources, paid APIs or Play publishing.
3. Do not claim a model loaded, benchmarked, certified or installed without exact artifact identity and executed evidence. Preserve E0–E5 boundaries and explicit HOLD reasons.
4. Never commit model weights or third-party licenses by assumption. Check per-asset reuse rights. No secrets, copyrighted training data or personally identifiable app contents.
5. The 10,000,000-byte limit is exclusive and includes required non-runtime assets; record total APK delta separately.
6. Prefer one cumulative PR per cohort; tests must pass on final head before merge. Check upstream changes incrementally.

7. Catalog intake is append-only. Every user-proposed model or family stays registered, including rejected/HOLD/obsolete ones. Use stable IDs, deduplicate names, preserve earlier evidence, and record product decisions independently of E0–E5.
8. Use `python3 -m scripts.register_candidate` for new proposals; never drop candidates just to make the eligible count look higher. Do not equate catalogue entry with certified model or complete asset pack.
9. Flutter adapters must report actual native runtime/APK delta; no production app integration without task-specific licenses and separate consumer tests.
