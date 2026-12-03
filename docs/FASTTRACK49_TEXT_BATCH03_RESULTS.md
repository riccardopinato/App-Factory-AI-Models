# Fast Track IA 4.9 — Text robustness batch 03

**Date:** 2026-12-03. **Evidence:** [GitHub Actions 47126155549](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47126155549). Two independent source-locked Linux CPU jobs. No new models or E4/E5 promotions.

## TAI-001 fastText LID-176

Verified original FTZ: **938,013 bytes**, SHA-256 `8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83`.

24 distinct very short phrases (four per language across Italian, English, Spanish, French, German and Portuguese): **21/24 correct, 87.5%** on this manually curated set. All three errors are single-word greetings: `ciao` IT → EN (confidence 0.1245), `hola` ES → EN (0.1245), `hallo` DE → EN (0.1245). Six mixed-language sentences produced rankings but no unique ground-truth label exists: deliberately exclude them from "accuracy".

**Deployment consequence:** one-word inputs need minimum-length/confidence gates and manual language choice fallback, rather than silently using auto language. A previous 34/34 score on longer curated sentences remains historically correct, **not an overall score**. Not validated on code-switching, misspellings or unbiased population-wide datasets.

## TAI-004 Model2Vec potion-base-2M

Original seven-file pack: **8,464,655 bytes**, digest `117a39060380268a7d75713f6ba07b0c4a3b423359c26a5902d89de873ca25de`, immutable upstream revision `0f8d201755d6bbc9b974d33755226cad733acc35`.

Three English triples (true paraphrase versus unrelated text): **3/3 ordered correctly**. Three Italian triples: **2/3 correctly ordered**. The missed Italian cooking example: relevant paraphrase cosine **0.17094** versus unrelated cosine **0.23302**; margin **−0.06208**. The wider English-centric embedding model does not demonstrate dependable Italian retrieval.

**Deployment consequence:** do not mark as a general Italian-language semantic-search solution without held-out Italian search evaluation and objective performance floors. Test short notes, morphological variants, punctuation and errors.

## Scope of the certification

Both records remain **E3** for their previously verified, narrow Linux inference functionality; these tests add measured limitations, not certification inflation. No phone benchmarks, quality guarantees across domains, commercial licensing approval, or E4/E5 release.

Next parallel lanes: E1/E2 genuine positive+negative streaming probes, audio verification beyond one fixture, and further held-out OCR/image classifiers.
