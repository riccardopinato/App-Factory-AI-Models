# English PP-OCRv4 — actual CTC text decoding pilot

Previously source-pinned TAI-037 English recognizer with full pack 7,826,541 B is reused, not duplicated. Detector TAI-027 and unrelated models are not rerun.

One independent Paddle 3 CPU CI job executes **12 separate generated text images**: four English samples under three font renderings. The script runs original inference JSON + parameters, applies 48×320 BGR/CHW preprocessing, reads actual [1,40,97] CTC scores, removes blank and repeated labels, maps indices to the SHA-256 pinned dictionary, and compares normalized predicted strings with expected strings.

First run reports outputs for diagnosis: no automatic E3 promotion. E3 would require a pinned positive+negative relevant fixture with exact inference assertion and CI. A match on small generated text does not imply real-photo OCR quality, other languages, Android compatibility or commercial rights.

## Actual source discovery: 12/12 normalized text matches

[First live CTC decoding run](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47099727773) source head `f5513d0150c8c0a75ff1829bab7cd2a82d97157e` decoded **12/12 cases** across three typography variants and four text strings. The decoded text sometimes differs in case or trailing spaces (for example `NOtEs `), which is why the suite tests a case/whitespace-insensitive equality predicate; **this is not 12/12 byte-exact string transcription**. The next run adds an unconditional fail-closed 12-case assertion and validates a composite hash for the full source TAR plus dictionary; E3 admission remains pending.
