# fastText LID-176 — six-language quality benchmark

Immutable exact model: source SHA256 `8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83`, **938,013 bytes**, same previously validated model. The test only runs because the accuracy dataset and prediction code have changed; other donor CI jobs remain skipped.

New fixture: 30 editorial/app-style sentences (five each) in **Italian, English, Spanish, French, German and Portuguese**; each sample has an independent expected locale. The smoke test preserves the four previously validated baseline sentences and checks the new dataset with fixed thresholds of at least **90% overall** and **80% per language**. Logs the six per-language rates and any failures, not just a single pass indicator.

This is a *small curated regression set*, **not** reliable population-level accuracy, short-message detection, code-switching, language-dialect robustness, classification confidence calibration, Flutter/Android native runtime or legal redistribution. fastText weights distributed under CC BY-SA 3.0 require a deliberate commercial usage assessment before app integration. E3 promotion only after pinned-source CI and precisely scoped evidence.
