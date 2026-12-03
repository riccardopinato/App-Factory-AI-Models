# Fast Track IA 4.8 — Wave 3 completed (real pose and super-resolution)

Date: 2026-12-03. Factory baseline: `44bdca48b0c27ee4692780ff666102dac2221b2b`. TinyAI starting main: `7f0778844232bf2bcc0ca681d94323951c2415d8`. Experimental source-head run: [47119432498](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47119432498). Exact SHA-locked regression run: [47119629239](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47119629239) at source head `4a5baad6c9697e845f2bb19a59b04c088272732d`.

All 3 model-specific lanes passed after lock. Registered **E3 on fixed, source-authenticated Linux CPU tasks only**, NOT generalized performance, native mobile, product implementation or commercial weight clearance.

| Model | Original source fixed | Measured complete model bytes | Strict source SHA256 | Real inference scope |
|---|---|---:|---|---|
| TAI-047 MoveNet Lightning INT8 | Original TF Hub `google/lite-model/movenet/singlepose/lightning/tflite/int8/4` | 2,894,840 | `cd7cc22fa946e5d146a7b98d496853e1923e22828d3972d579973f27f91bb105` | Actual 17-keypoint model on official TensorFlow tutorial Pexels exercise photograph vs mirror and blank |
| TAI-045 FSRCNN x3 TensorFlow frozen graph | `Saafke/FSRCNN_Tensorflow@6a4812c4ef1c4f5947d79beafa32a05a6eb4a94d`, `models/FSRCNN_x3.pb` | 40,093 | `efd38655a815908c6c8954db6052f128e76a735f1de657894c477d0dc0b64481` | OpenCV dnn_superres x3 on real Google portrait center crop /3 vs bicubic |
| TAI-046 ESPCN x3 TensorFlow frozen graph | `fannymonori/TF-ESPCN@5c628eca82028161a53e1265cc3a5b571ab8625f`, `export/ESPCN_x3.pb` | 92,226 | `0e667db7a431d14c32568ed79bf21701a64df8b1d162e48ca1f8800affe2c2b3` | Same real photo /3 and bicubic baseline |

## MoveNet actual original fitness picture, mirrored and blank
- TensorFlow's own tutorial references `https://images.pexels.com/photos/4384679/pexels-photo-4384679.jpeg`, 725,960 B, SHA256 `4dbdf2f342597a2415c96e82052217e083e61d72500c711b2cd0eebaeb8a58c6`, original 3989 × 3268 RGB.
- Linux TFLite interpreter 2.14.0, model [1,192,192,3] uint8 → [1,1,17,3] float32. Actual person 16/17 confidence ≥0.30; 8/17 ≥0.50; white blank negative 0/17 ≥0.50.
- Horizontal mirror: 12 comparable x-coordinate checks; largest error **0.045433** normalized x. Left/right shoulder–hip–ankle vertical ordering held on example. All conditions now fail-closed in CI.
- This is NOT a manual annotated reference with known joint coordinates. It does not measure pose mAP, confidence calibration across populations or camera/video performance. Publisher model card: `https://storage.googleapis.com/movenet/MoveNet.SinglePose%20Model%20Card.pdf`.

## Upscaling image quality experiment (not a general benchmark)
- The same original Google MediaPipe portrait source SHA `a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e`; 384 × 384 central region → 128 × 128 via OpenCV INTER_AREA; x3 back to 384 × 384 using bicubic, pretrained FSRCNN and ESPCN.
- OpenCV `opencv-contrib-python-headless==4.10.0.84` CPU, actual trained TensorFlow .pb graph. SSIM implementation in `scripts/superres_real_image_probe.py`: 11×11 Gaussian, channel-wise, standard 8-bit constants. All image and weight bytes authenticated.
- Bicubic PSNR **26.33267 dB**, SSIM **0.845595**.
- FSRCNN x3 PSNR **26.99747 dB**, SSIM **0.848059**, improvement **+0.6648 dB**, SSIM **+0.00246**.
- ESPCN x3 PSNR **26.98151 dB**, SSIM **0.851778**, improvement **+0.6488 dB**, SSIM **+0.00618**.
- Results prove only the fixed source-photograph task. No multi-image dataset, skin/edge artifact perceptual check, wider-quality ranking, battery/GPU performance, or device testing. These files are **original TensorFlow pretrained frozen graphs, NOT quantized INT8 checkpoints**. Original proposal names preserved as aliases; compatibility with Android requires a separately verified runtime/format and package overhead.

## Source and release gates
- Models not committed; original source data downloaded transiently in isolated CI jobs, SHA256-checked, under exclusive 10,000,000-byte model-pack ceiling.
- Both image SR source repositories include Apache-2.0 LICENSE files, but no production redistribution authorization is inferred for pretrained weights and training datasets.
- No native Android E4 or downstream consumer E5, and no monetized app adoption, before approved exact-pack redistribution rights.

**Next steps:** benchmark ≥3 distinct licensed real pictures and technical/perceptual failure cases, Pixel/Android ARM64 E4 with reproducible FPS, peak RAM and APK delta, and format/licensing review for x3 TensorFlow frozen graphs. Add real human annotated-keypoint dataset to estimate keypoint localization error and false positives.
