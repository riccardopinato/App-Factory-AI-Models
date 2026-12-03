# PaddleOCR v4 — actual inference experiment in parallel, limited to Linux CPU

Two GitHub Actions matrix lanes run independently on original full source-pinned Paddle v4 detector (TAI-027) and English-only recognizer (TAI-037), each using their own verified under-10MB model pack. This is separate from unchanged archive provenance gates.

- The original Baidu TAR bytes are downloaded and compared to prior recorded SHA256, then safely extracted to a temporary directory.
- Both exact Paddle 3 inference.json + inference.pdiparams model files are passed to paddle.inference.Config + create_predictor with CPU, one thread and no GPU.
- A generated white RGB image with visible black English characters is preprocessed as BGR, HWC→NCHW, /255 then centered normalization. Detection and recognition have distinct input sizes (640x640 and 48x320).
- Each model is invoked through predictor.run and the exact output shapes/stats are recorded. No model weights or image fixture are committed to Git.
- Successful execution will justify **E2 technical inference** for this deterministic synthetic English text illustration, not transcription accuracy, DB postprocessing, CTC decoding, general real-photo text quality, legal distribution or mobile runtime. Actual OCR function is not proven until text string/boxes are decoded and checked with a real independent fixture.
- The combined models still total **12,750,158 B**, so complete detection + recognition remains in strict over-10MB HOLD.

## Actual real-source CPU graph invocation

[GitHub Actions result](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47098290458) on original PR source head `e2fd0313734e78759a604928cb719aac11fc9778`: after removing the legacy `memory_optimize_pass` incompatibility and enabling Paddle3 new IR for PIR JSON, two independent CPU jobs PASS.
- **TAI-027 text detection**: 640×640 generated white image containing `TINYAI OCR 2026`, input float32 [1,3,640,640], output finite float32 **[1,1,640,640]** (probability map). Full original unpacked model: 4,923,617 B.
- **TAI-037 English text recognition**: 48×320 generated image `HELLO 123`, input [1,3,48,320], output finite float32 **[1,40,97]** (CTC timestep/class scores). Complete pack 7,826,541 B including dictionary.

Neither output has yet been DB/CTC-decoded to actual text coordinates or string, and this isn't an accuracy test or mobile E4. Both are now **E2 technical CPU inference** only. The two packs still exceed 10MB if combined.
