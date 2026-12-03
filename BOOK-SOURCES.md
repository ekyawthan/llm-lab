# How the learning companion follows the book

Source: the user-supplied PDF of Sebastian Raschka's *Build a Large Language Model (From Scratch)*. Printed page numbers are the page numbers shown on the book pages, not the PDF viewer's page counter. In this supplied file, main-text PDF page = printed page + 22.

All seven main chapters are covered. Appendices remain reference material; they are not presented as additional completed chapters.

| Chapter | Printed pages | Lesson coverage |
| --- | --- | --- |
| 1 — Understanding large language models | 1–16 | §§1.1–1.7: scope, applications, training stages, Transformer architectures, data, GPT and building roadmap |
| 2 — Working with text data | 17–49 | §§2.1–2.8: embeddings, tokenization, IDs, special tokens, BPE, sliding windows and positions |
| 3 — Coding attention mechanisms | 50–91 | §§3.1–3.6: context, simplified attention, learned Q/K/V, causal masking, dropout and multiple heads |
| 4 — Implementing a GPT model from scratch to generate text | 92–127 | §§4.1–4.7: architecture, LayerNorm, GELU/feed-forward, shortcuts, Transformer block, GPT assembly and greedy generation |
| 5 — Pretraining on unlabeled data | 128–168 | §§5.1–5.5: loss, train/validation, training loop, temperature/top-k, checkpoints and GPT-2 weights |
| 6 — Fine-tuning for classification | 169–203 | §§6.1–6.8: adaptation types, SMS data, loaders, pretrained GPT, classification head, loss/accuracy, fine-tuning and inference |
| 7 — Fine-tuning to follow instructions | 204–249 | §§7.1–7.9: instruction records, prompt format, custom collation, loaders, pretrained GPT, fine-tuning, response extraction and evaluation |

Every substantive lesson includes a section/page caption. Chapters follow their book ordering and retain the same major learning goals. The prose is an original teaching companion, not a copy of the chapter text.

## Exact chapter examples and recorded book values

- Chapter 2: six-by-three token embedding values (rounded to four decimals).
- Chapter 3: six input embeddings for “Your journey starts with one step”; actual dot products, softmax and context vectors.
- Chapter 4: 124M configuration, feed-forward fourfold expansion, population LayerNorm variance and epsilon, pre-norm block order, tied/untied parameter counts.
- Chapter 5: six target probabilities giving cross-entropy ≈10.7940; nine illustrative logits for decoding; 20,479-character split; selected printed training/validation results; GPT-2 architecture settings.
- Chapter 6: 4,825 ham / 747 spam counts, 747-per-class undersampling, 1,045 / 149 / 300 split, padding ID 50256 and final physical-position pooling; printed accuracy values are explicitly attributed to the book.
- Chapter 7: 1,100 records and the 935 / 110 / 55 train/test/validation split; custom shifted input/target batches, first EOS target retained and additional padding ignored; 355M starting model and recorded evaluation values.

## Additional teaching simulations

The full-sentence pronoun example, small bigram generator, character-level BPE trainer, synthetic Q/K/V examples, temperature extensions in Chapter 3, scalar GELU/residual/LayerNorm examples, scripted greedy logits, three-logit gradient updates, synthetic classification logits, toy token IDs, response-extraction text and entered judge scores are educational demonstrations. They either perform the actual small calculation shown or display clearly labeled schematic/recorded data. They do not train or run a GPT model or make live predictions.

Code excerpts that depend on the book's GPTModel, loaders, tokenizer or optimizer say so. Browser calculations use JavaScript equivalents, not a hidden Python runtime. The complete Chapter 3 attention module remains downloadable; the website does not execute PyTorch.

The book PDF and extracted full text are not included in the deployment package. Read the lessons alongside your own copy for the full derivations, implementation listings and exercises.
