# Verification — 2026-12-02

## Scope
Static GitHub Pages compatible book hub with guided Chapters 1–3. The user found the original controls and navigation confusing, so the delivered version uses one visible lesson at a time, always-visible Previous lesson / Next lesson buttons, one lesson picker, saved reading position, explicit experiment instructions and collapsed optional technical details.

## Checks run
- `node --test`: 14 / 14 numerical tests passed (textbook attention output, causal masking, stable softmax, QKV, shapes, dropout, Unicode byte round-trip, vocabulary, shifted windows, BPE, embeddings and next-token examples).
- `node --check` for every JavaScript file: passed.
- Python AST parsing of `assets/attention.py`: passed.
- HTML parser checks: unique IDs, valid internal anchors and existing relative assets/links for the hub and all three chapters.
- Browser: next/previous navigation, lesson picker, one-visible-section behavior, saved position after reload, optional details initially closed.
- Browser Chapter 1: training stage selection, next-token generation and keyboard focus retained on the next choice.
- Browser Chapter 2: UTF-8 byte count for multilingual input, fixed-vocabulary unknown handling, first BPE merge, shifted windows and positional vector addition.
- Browser Chapter 3: textbook vector [0.4419, 0.6515, 0.5683], query selection, causal future masking, invalid head dimensions, dropout evaluation behavior, quiz feedback and persisted checklist/quiz state.
- Browser: 390px phone viewport and 1280px desktop viewport had no document horizontal overflow. Fixed next/previous navigation remains visible on phone. Temporary viewport overrides reset after checks.
- Browser console checked after the final guided flow: no errors reported.
- Independent read-only review: original Chapter 3 had no important findings; expanded review identified a keyboard focus loss in Chapter 1 generation. Fixed and browser-verified that choosing a token focuses the next prediction choice.

## Limits
PyTorch is not installed in the available Python environment. The downloadable Python module and embedded snippets were syntax-checked; the module's runtime checks have not been executed here. They are included for local execution with PyTorch.

The source PDF was read for Chapters 1 and 2: printed pages 1–16 and 17–49 (PDF pages 23–38 and 39–71). Chapter 3 uses the user's supplied detailed chapter notes. Original explanations distinguish actual calculations from illustrative demos. No book PDF or full extracted text is included in this repository or package.

Initial creation prepared files for GitHub Pages. Publication configuration is recorded below.

# Completion of Chapters 4–7 — 2026-12-02

## Added coverage
All seven main chapters are now available. New material follows the attached book: Chapter 4 printed pp. 92–127, Chapter 5 pp. 128–168, Chapter 6 pp. 169–203, Chapter 7 pp. 204–249. Every substantive lesson includes a section/page reference; `BOOK-SOURCES.md` distinguishes book data and original teaching simulations. No full PDF or extracted chapter text is included.

## New verification
- `node --test`: 42 / 42 tests passed, including all earlier tests.
- Every JavaScript file passed `node --check`.
- All seven chapter pages and hub passed duplicate-ID, local-link and in-page-anchor checks.
- All 26 displayed Python code snippets parsed successfully. A Chapter 4 normalization snippet also executes in a small regression harness to confirm that a nonzero learned shift is applied.
- Source diagrams inspected for the Chapter 4 pre-norm block (printed p. 114) and Chapter 7 EOS/padding-target process (printed p. 219).
- Independent cross-review found one missing `+ shift` in the LayerNorm Python example; it was fixed in its authoring source and rebuilt. The executed-snippet regression failed before the fix and passed afterward. The other new chapters had no important findings in their cross-reviews.

## New browser checks
- Hub renders seven available chapter links.
- Chapter 4: constant-vector LayerNorm remains finite; GELU numerical result changes; scripted greedy step crops context while appending to the complete sequence.
- Chapter 5: increasing target probability lowers loss; a real toy gradient step lowers loss from 1.0986 to 0.7944; k=1 leaves only forward at 100%; checkpoint configuration switch resolves context and QKV-bias differences.
- Chapter 6: 747-per-class balance and 1045/149/300 splits; padding appends 50256; changing synthetic logits changes class loss/accuracy; quiz feedback works and test answer was reset.
- Chapter 7: empty optional input omitted from prompt; toy batch matches first-EOS/extra-padding masking; response-only mask retains first response target; entered scores 80, 100, abstention produce mean90 and coverage2/3.
- At 390px, each new chapter had document width390 with no horizontal overflow. Chapter7 next/previous controls remained visible. At1280px, Chapter7 remained one visible lesson with document width1280. Viewport overrides were reset after checks.
- Reload restores the chosen lesson, and the consistent lesson picker/Next/Previous flow remains active. Browser console after the final flow reported no errors.

## Remaining limits
No pretrained GPT or PyTorch model was downloaded or run in the browser. Neural-network Python examples have not been runtime-tested with PyTorch here because it is unavailable in the environment; browser experiments perform explicitly labeled small JavaScript calculations. No actual spam classification, model fine-tuning or LLM judging was performed. Recorded training/accuracy/judge results are labeled as book observations. GitHub publication configuration is recorded below.

# GitHub publication — 2026-12-02

Source committed and pushed to https://github.com/ekyawthan/llm-lab. GitHub Pages uses the main branch root, with HTTPS enforced, at https://ekyawthan.github.io/llm-lab/. The user explicitly requested repository creation and publication. Local agent planning notes, the book PDF, temporary chapter extracts and ZIP archives are excluded from the repository.
