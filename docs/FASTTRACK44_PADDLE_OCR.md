# PaddleOCR PP-OCRv4 under-10MB intake — Fast Track IA 4.4

**Exact upstream docs revision:** [PaddleOCR 5cf92330404ea5860077b488557bdce2268e980e](https://github.com/PaddlePaddle/PaddleOCR/tree/5cf92330404ea5860077b488557bdce2268e980e), Apache-2.0 code LICENSE; pretrained weights/training data rights still under review.

Two **independent** source pack lanes; no previous certified OCR source is rerun:
- **TAI-027**: PP-OCRv4_mobile_det inference archive via official Baidu model storage; doc lists **4.70 MB** indicative.
- **TAI-037** (new exact variant; child of generic TAI-028): **English-specific** en_PP-OCRv4_mobile_rec, official source model storage; doc lists **7.5 MB** indicative. An English dictionary from pinned PaddleOCR commit is included in complete pack accounting. The original generic TAI-028 remains HOLD because languages/checkpoints differ and reported 10.5 MB recognizer variants can exceed our hard limit.
- **TAI-009** detector+recognizer combined remains E0/HOLD pending combined full-pack size. Two independently qualifying models do **not** make their *combined* pack automatically acceptable.

Exact model archive digest is observed by CI (source URL may serve a mutable blob), TAR contents inspected without extraction or path traversal, and **unpacked inference assets** plus mandatory dictionary bytes are summed. If full pack is at least 10,000,000 bytes, CI logs explicit HOLD without raising the evidence level. We do not commit model files.

**Not yet performed:** Paddle inference/test with actual documents, conversion to LiteRT/ONNX for Android, full rights audit, correct English label mapping, physical device, performance or E3 donor certification. Stage E0 until publisher SHA256 is recorded and exact-source CI retest passes.

## Official complete model archives — actual measured source evidence

Source discovery CI: https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47092286729. Both model archives (official Paddle storage) successfully downloaded and inspected without extracting.

| ID | TAR download bytes | Actual unpacked inference files | Archive SHA-256 |
|---|---:|---:|---|
| TAI-027 detector | 4,935,680 | **4,923,617** | `d212d7a9684e33696f3c817ff1dd8ff23a942c5d4449e6f19c8f3e8259a266ab` |
| TAI-037 English recognizer | 7,833,600 | **7,826,541** (including 190B pinned English dictionary) | `42067abe43473ce9d68e3b4bf050765038062acfd810f7e1738af078c3198c8a` |

TAI-037 dictionary SHA-256 `5662df9d2d03f0e8ca0d3b0649d6acbab904b6a14b3d3521463c71c37c668ce3`, pinned to PaddleOCR Git `5cf92330404ea5860077b488557bdce2268e980e`. Both archives contain official inference.pdiparams + inference.json + inference.yml. The combined detector/English recognizer **TAI-009 is HOLD**, since 4,923,617 + 7,826,541 = **12,750,158 B** (over 10MB strict cap).

Both specific component candidates remain **E1 provenance-pinned only** after exact SHA lock. No Paddle inference, real OCR quality, Android runtime, or third-party model redistribution rights have been certified.
