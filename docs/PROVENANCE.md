# Source ledger and research distinctions

- **fastText LID-176**: publisher states 176 languages, compressed 917 kB, CC BY-SA 3.0. https://fasttext.cc/docs/en/language-identification.html . No artifact hash measured here.
- **Silero VAD**: MIT is declared upstream, ONNX interface documented. https://github.com/snakers4/silero-vad . Exact ONNX artifact/version and output quality not checked.
- **Model2Vec potion-base-2M**: model card MIT; weights alone are not the complete tokenizer/package. https://huggingface.co/minishlab/potion-base-2M .
- **microWakeWord**: model repositories can have model-specific licenses and wake phrases; review each exact release. https://github.com/esphome/micro-wake-word-models .
- **YOLO11n**: Ultralytics AGPL/Enterprise licensing means no assumed commercial proprietary redistribution. https://docs.ultralytics.com/models/yolo11/ .
- **TFLM Micro Speech**: upstream pinned `4952ab5ce4a291ec56a8e427b45756590601d4d0`. From the GitHub tree API: classifier 18,800 B, preprocessing 8,772 B; source blob hashes are recorded in `registry/MODELS.json`. These are **source-reported file sizes and Git SHA-1 object identifiers, NOT independently downloaded SHA-256 evidence**. Upstream documentation says pretrained English yes/no, also silence/unknown. https://github.com/tensorflow/tflite-micro/tree/4952ab5ce4a291ec56a8e427b45756590601d4d0/tensorflow/lite/micro/examples/micro_speech . Source repo Apache-2.0; training data Speech Commands under CC BY; redistribution review is pending. No runtime tests executed in this repo.

All unverified sizes for other families are intentionally omitted from `pack_verified_bytes`. E0 models are backlog candidates, not evidence that a corresponding quantized checkpoint exists.

## TAI-013 — verified source assets on GitHub Actions

Run: https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47076556342 (exact head `607ffe4e28dc2cb81122e91fa5ab88bbc559896a`)

- Classifier `micro_speech_quantized.tflite`: 18,800 bytes; SHA-256 `09e5e2a9dfb2d8ed78802bf18ce297bff54281a66ca18e0c23d69ca14f822a83`.
- Preprocessor `audio_preprocessor_int8.tflite`: 8,772 bytes; SHA-256 `278949d197166fb8b580c0bdc94e902fb709fec0569dcf5766816b28285440e5`.
- Source tests at `tensorflow/lite/micro/examples/micro_speech/micro_speech_test.cc` are present at pinned commit. **No local TFLM inference test was executed**. E2, not E3.

## TAI-001 — fastText real publisher artifact

Official source: https://fasttext.cc/docs/en/language-identification.html ; download: https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz

GitHub Actions discovery run https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47077460997: downloaded 938,013 bytes, SHA-256 `8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83`, and performed actual Linux Python inference on IT/EN/ES/FR sentences with expected top labels. Next CI will verify exactly the pinned hash (no silent upstream replacement). Model license CC BY-SA 3.0; commercial distribution rights **not cleared**.
