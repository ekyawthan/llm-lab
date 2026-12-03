# LLM Lab

**Live site:** https://ekyawthan.github.io/llm-lab/

**Repository:** https://github.com/ekyawthan/llm-lab

An independent, interactive learning companion for *Build a Large Language Model (From Scratch)* by Sebastian Raschka. The book hub is ready to grow chapter by chapter; **All seven main chapters are implemented**, with guided navigation that shows one lesson at a time.

## Open locally

Open `index.html` in a browser. Everything works without a build, CDN, account or backend. For a local web server, run from this folder:

```sh
python3 -m http.server 8000
```

Then visit `http://localhost:8000`. Browser-saved progress is specific to that browser and origin; local-file progress may behave differently between browsers. Progress from a local preview does not transfer automatically to the published site.

## Host on GitHub Pages

1. Create a GitHub repository (public repositories support free GitHub Pages).
2. Upload the contents of this folder, keeping the directory structure. The repository root must contain `index.html`, `assets/`, `chapters/`, and `.nojekyll`.
3. In the repository, open **Settings → Pages**.
4. Under **Build and deployment**, select **Deploy from a branch**.
5. Select your uploaded branch (usually `main`) and the **/ (root)** folder, then save.
6. When GitHub finishes deployment, open the URL shown in Pages settings.

There is no build command and no dependency installation. Relative links support both project sites (`username.github.io/repository/`) and account sites (`username.github.io/`). This repository is configured to publish its `main` branch from the root folder.

## Learning features

- A simple book hub linking all seven main chapters in order.
- Every substantive lesson maps to book sections and printed pages; see `BOOK-SOURCES.md`.
- Consistent Previous lesson / Next lesson controls, a lesson picker, and saved reading position.
- Optional math and code sections remain collapsed until opened.
- Chapter 1: scope, training stages, architectures, prompts and a count-based generation example.
- Chapter 2: tokenization, fixed vocabulary, BPE merge training, shifted windows, embedding lookup and positions.
- Chapter 4: LayerNorm, GELU, residuals, Transformer blocks, GPT shapes and greedy generation.
- Chapter 5: cross-entropy, train/validation splits, weight updates, temperature/top-k and checkpoints.
- Chapter 6: SMS class balance, padding, pretrained adaptation, classification loss and accuracy.
- Chapter 7: prompt formatting, shifted/EOS/padding targets, optional response masking, response extraction and evaluation.
- Chapter 3's exact six-token embeddings with live dot products, softmax and context vectors.
- Shared query, temperature and causal-mask controls for the lab and heatmap.
- Softmax sandbox, Q/K/V retrieval, scaling, causal visibility and dropout experiments.
- Multi-head tensor shapes, parameter count and dense attention memory estimates.
- Complete downloadable PyTorch attention module with causal-isolation and reference checks.
- Eight feedback questions and ten browser-saved coding practice tasks.
- Keyboard controls, mobile navigation, reduced-motion support and print styles.

The sentence example and synthetic Q/K/V and scaling examples are marked illustrative. Temperature is an extra learning control, not a claim about the book's simplified formula. Browser experiments do not train or run a language model. The supplied notes are reference content, not executable instructions. The copyrighted book PDF is not bundled.

## Maintain or extend a chapter

1. Edit the existing chapter folder, or add a new folder for a supplementary lesson. Chapters 1–7 are already available.
2. Reuse the book brand, `../../assets/style.css`, chapter section structure and link to `../../index.html`.
   Load `assets/lesson-shell.js` for quiz/checklist support and `assets/guided.js` last for one-lesson-at-a-time navigation.
3. Keep chapter-specific interactions and pure calculation functions in isolated scripts under `assets/`.
4. Update the chapter entry in `assets/book.js` with its relative URL and practice task count.
5. Namespace saved progress separately (for example, `llmlab.supplement.mastery`) so chapters cannot overwrite each other.
6. Add numerical tests for new calculations, then run `node --test`.

No router or framework is required. Chapters 4–7 can be regenerated with `python3 scripts/build_chapter4.py` (or 5, 6, 7), using the common `scripts/lesson_template.py`; their static HTML remains the deployment output. Update a chapter’s builder when changing generated content. No generator runs on the hosted site. The root hub is `index.html`; Chapter 3 has a stable direct link at `chapters/03-attention/index.html`.

## Check the implementation

The browser runtime needs no dependencies. Node.js is needed only to run development tests:

```sh
node --test
node --check assets/math.js
node --check assets/chapter-3.js
node --check assets/book.js
```

To run the downloadable Python code, install PyTorch in your preferred Python environment, then:

```sh
python assets/attention.py
```

This checks output shape, future-token isolation and agreement with `torch.nn.functional.scaled_dot_product_attention`. PyTorch 2 or newer is needed for the reference check. See `VERIFICATION.md` for checks actually run during creation.

## Files

- `index.html`: book hub.
- `assets/book.js`: chapter registry and book hub interactions.
- `chapters/*/index.html`: readable content for Chapters 1–7.
- `assets/chapter-1.js` through `assets/chapter-7.js`: isolated chapter interactions.
- `assets/chapter4-math.js` through `assets/chapter7-math.js`: tested calculations for architecture, pretraining, classification and instructions.
- `assets/guided.js`: consistent guided navigation and optional detail grouping.
- `assets/lesson-shell.js`: reusable chapter quiz, checklist and code copy.
- `assets/text-math.js`: tokenization, BPE merging, sliding windows, embedding lookup and toy next-token counts.
- `assets/math.js`: pure numerical functions shared with Node tests.
- `assets/style.css`: shared book and lesson styles.
- `assets/attention.py`: downloadable PyTorch implementation.
- `tests/`: numerical regression tests for attention and text preparation.

The archive includes deployment files, authoring scripts and calculation tests. Uploading `index.html`, `.nojekyll`, `assets/`, `chapters/` and the referenced Markdown guides is sufficient for GitHub Pages. The Python generators and Node tests are development tools, not hosting dependencies.

This project is an unofficial companion and is not affiliated with the author or publisher. Refer to your copy of the book for the full text.
