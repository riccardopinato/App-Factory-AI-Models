# LiteRT-LM + Gemma 4 / Flutter — registered source research

Date: 2026-12-03. Factory baseline: `44bdca48b0c27ee4692780ff666102dac2221b2b`.

## Four resources from the user image

1. **Flutter LiteRT-LM package:** Google official [LiteRT-LM Flutter guide](https://developers.google.com/edge/litert-lm/flutter) describes community `flutter_gemma`. Community library evolved into [flutter_edge_ai](https://pub.dev/packages/flutter_edge_ai) + opt-in [flutter_edge_ai_litertlm](https://pub.dev/packages/flutter_edge_ai_litertlm), so validate current package and backend before integration.
2. **Gemma models prepared for LiteRT-LM:** official [Google AI Edge LiteRT-LM overview](https://developers.google.com/edge/litert-lm/overview) and [LiteRT community on HuggingFace](https://huggingface.co/litert-community) show available `.litertlm` model bundles. **Model bytes are not runtime bytes**. Gemma 4 E2B approximately 2.58 GB and E4B approximately 3.65 GB on the referenced benchmark; these are published approximate values, not independently downloaded/rehashed.
3. **Gemma 4 model overview:** [Google Gemma docs](https://ai.google.dev/gemma/docs/get_started) and [Google original E2B model card](https://huggingface.co/google/gemma-4-E2B-it). E2B/E4B are intended for capable mobiles; 12B, 26B A4B and 31B for larger devices. The original Gemma 4 model card lists **Apache 2.0**, unlike some previous Gemma variants. Model license != third-party data or Flutter code license.
4. **Fine-tuning:** [Google Gemma tuning overview](https://ai.google.dev/gemma/docs/get_started) and [LoRA guide](https://ai.google.dev/gemma/docs/core/lora_tuning). This reference is chiefly a Gemma 2 example: **do not claim Gemma 4 LoRA export works in our exact LiteRT-LM Flutter runtime without a pinned adapter compatibility test**. First evaluate prompting/RAG or targeted small classifiers.

The original `g.dev/flutter/...` short URLs in the screenshot could not be resolved directly by the research browser; verified full developer/HF/pub.dev destinations are recorded instead. The four resources are **sources and tooling**, not four distinct model binaries.

## Catalog admission

New immutable proposed IDs:
- TAI-038: Gemma 4 E2B-it, official LiteRT-LM 2.58 GB model — E0/HOLD
- TAI-039: Gemma 4 E4B-it, official LiteRT-LM 3.65 GB model — E0/HOLD
- TAI-040: Gemma 4 12B Unified-it, official source model family — E0/HOLD
- TAI-041: Gemma 4 26B A4B-it, official source model family — E0/HOLD
- TAI-042: Gemma 4 31B-it, official source model family — E0/HOLD

**None meet** source-model + tokenizer/package strict `<10_000_000` byte budget. All are E0, not E1 pinned, E3 executable or commercially approved. Do not copy model weights into source Git, invent SHA-256, assert mobile compatibility, or increase TinyAI cap. For future large-model trials use a **separate opt-in Generative Local AI lane**, signed model source, license/NOTICE audit, device RAM guard, post-install WiFi download, staging+SHA256, rollback and opt-out, measured latency/energy/thermal and actual Android ABI/inference tests. FunctionGemma / Qwen / EmbeddingGemma models are interesting follow-ups but **not automatically included as if the screenshot proposed individual artifacts**.

## App Factory applicability

- **Notes-Ecosistema:** optional offline rewriting/Q&A or document chat only if real-device performance permits, not default lightweight note taking.
- **Anna's Diary:** avoid generative handling of private journal data until app-specific consent, encryption, export/deletion and privacy boundaries have been tested.
- **World Days / Cooking Anime:** use local desktop/offline authoring or QA outside the consumer APK; don't ship multi-GB weights to serve a precomputed catalog.
- **Art Drift:** optional local artwork Q&A only on capable devices, not default infinite-gallery scrolling.
- **Android Omni Cleaner:** smaller classification/deduplication donors fit better than Gemma 4; don't use LLM just for filesystem cleanup.

**Open gates:** independent model licensing obligations, original release revision + SHA256 full model & tokenizer, compatible Flutter engine version, device list, RAM/thermal benchmarks, 16KiB page-sized APK, real Android infer, no paid inference, product UX + user choice. E4/E5 remain zero.
