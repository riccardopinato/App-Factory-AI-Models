# fastText LID-176 — six-language quality benchmark

Immutable exact model: source SHA256 `8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83`, **938,013 bytes**, same previously validated model. The test only runs because the accuracy dataset and prediction code have changed; other donor CI jobs remain skipped.

New fixture: 30 editorial/app-style sentences (five each) in **Italian, English, Spanish, French, German and Portuguese**; each sample has an independent expected locale. The smoke test preserves the four previously validated baseline sentences and checks the new dataset with fixed thresholds of at least **90% overall** and **80% per language**. Logs the six per-language rates and any failures, not just a single pass indicator.

This is a *small curated regression set*, **not** reliable population-level accuracy, short-message detection, code-switching, language-dialect robustness, classification confidence calibration, Flutter/Android native runtime or legal redistribution. fastText weights distributed under CC BY-SA 3.0 require a deliberate commercial usage assessment before app integration. E3 promotion only after pinned-source CI and precisely scoped evidence.

## Actual bounded E3 result

[Model CPU CI](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47097660366) on source commit `322137ea108037598d67b46fb9273fe9e88704ea`: original pinned 938,013-byte compact fastText LID file, **30/30 authored app-style sentences correct**, 5/5 per locale IT EN ES FR DE PT. Previous four original positive sentences also 4/4. **34/34 on this tiny curated set only**, not the general language detection rate.

E3 is scoped to this CPU regression suite. Short texts, code switching, misspellings, commercial CC BY-SA weights rights, native mobile accuracy and CPU/battery are untested.
