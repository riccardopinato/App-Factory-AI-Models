# FastTrack 6.8 — risultati reali TAI-020 / TAI-007 (6 dicembre 2026)

**Exact-head original workflow:** https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47699889260, commit `9a80806e971442ac2cfd8f0d85ee43afcb70aa50`, **all three experiments PASS as executions**, all quality gates below are separately evaluated. Catalog/contract CI PASS on the same head. **NO NEW E3**.

## TAI-020 — two newly trained INT8 denoising autoencoders

Source original UCI HAR SHA `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`; train-subject validation for threshold; 9 official heldout subject test never used for fit, threshold or scaler. Full-model+preprocess byte counts include obligatory metadata.

| Architecture | Pack bytes | SHA-256 quantized model | Heldout F1 | Heldout recall anomalies | Heldout false alarm rate | Quality gate |
|---|---:|---|---:|---:|---:|---|
| Denoising 96→24→96 | 140,844 | `7e0e97e00aa45df7f341aaaffe27c154ddf69353343c581d37e53a5bf109c152` | 0.823024 | 0.702978 | 0.026210 | FAIL |
| Sparse denoising 64→12→64 | 101,563 | `d7053fb2876b4427cefa412a678f13afc5cc61a122eadff2101a5959874f5e8e` | 0.843188 | 0.736026 | 0.048387 | FAIL |

Existing gate F1 ≥0.85 AND recall ≥0.85 AND false alarms ≤0.20 AND full pack <10,000,000 bytes. Both packs comply with size but **fail performance**. The second model has slightly higher recall, still worse than the earlier FastTrack 6.5 compact variant (0.744186). There is **no evidence** to claim improvement or publish either as a deployable fall detector. Do not tune the original test results after inspection.

## TAI-007 — community INT8 versus official Google float reference on exactly the same WAV

Original Google frontend `tensorflow/models@bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd`; original Google cat WAV and TFLM yes/no verified SHA; generated silence is synthetic. INT8 model pinned to `chayuto/yamnet-mel-int8-tflm@43178fa4e1adb03a3a108bf5453061e89f8de89c`, SHA256 `d6f508a6a5cb9926f3e5d6fb20d21e2127c3d9eff42c37cf8e8b4c1f5c2b1948`. Reference TAI-034 official Google MediaPipe model `4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf`.

| Exact same input | TAI-007 INT8 Cat score | TAI-007 Cat rank | TAI-034 official FLOAT max Cat score | INT8 input clipping |
|---|---:|---:|---:|---:|
| Original Google cat/meow | 0.531250 | 143 | 0.968750 | 0% |
| Silence | 0.718750 | 9 | 0 | 0% |
| Original TFLM yes speech | 0.609375 | 24 | 0.003906 | 0% |
| Original TFLM no speech | 0.628906 | 4 | 0 | 0% |

INT8 Cat positive margin above hardest negative **−0.187500**, below fixed threshold **+0.100000**; reference +0.964844. INT8 suffers from semantic/calibration inconsistency **not explained by sample input saturation**. A larger independent audio test and a truly new quantized checkpoint would be necessary before any certification. The FLOAT reference is a separate distinct model, **not proof** for TAI-007.

## Next decision

- **TAI-020 E0 HOLD:** do not recycle/test-optimize official heldout data. Acquire genuinely independent validation cohort or revise anomaly definition and make a separately versioned task before any further training.
- **TAI-007 E0 HOLD:** stop rerunning the failing community checkpoint; find distinct publisher-traceable INT8 quantization and compare on an independent labeled audio corpus; analyze exact quantization calibration and input contract.
- All E4/E5 zero. No consumer integration, model redistribution approval, physical-device tests, or paid IA APIs.

CI success describes a successful execution of the experiment, never a successful quality gate. The registry remains unchanged.
