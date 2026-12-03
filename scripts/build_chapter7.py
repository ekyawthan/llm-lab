"""Build Chapter 7 from the verified printed-page source mapping below."""
from lesson_template import section,experiment,code,write_chapter

def field(id,label,value,kind='text'):
    from html import escape
    return f'<label class="field-label" for="{id}">{label}</label><input class="text-input" id="{id}" type="{kind}" value="{escape(str(value),quote=True)}">'
def area(id,label,value):
    from html import escape
    return f'<label class="field-label" for="{id}">{label}</label><textarea id="{id}" spellcheck="false">{escape(value)}</textarea>'
def out(id):return f'<div class="experiment-output" id="{id}" aria-live="polite"></div>'
def detail(title,body):return f'<details class="optional-detail"><summary>{title}</summary>{body}</details>'
def lesson(id,title,text,guide,controls,source,extra=''):
    return section(id,'INSTRUCTION FINE-TUNING',title,f'<p>{text}</p><div class="guide-prompt"><strong>Try this:</strong> {guide}</div>'+experiment('OFFLINE LAB',title,'',controls)+extra+f'<p class="source-reference">Book source: {source}. Printed pages, not PDF viewer page numbers.</p>')
nav=[('overview','Overview'),('format','From task to training text'),('split','Keep a test set aside'),('collate','Build the next-token batch'),('mask','Choose which targets count'),('loaders','Connect data loaders'),('train','Adapt a pretrained GPT'),('responses','Extract and save responses'),('evaluate','Evaluate with care'),('practice','Knowledge checks'),('mastery','Coding practice')]
body=''
body+=lesson('format','Teach a task with examples.','A pretrained model completes text. Supervised instruction fine-tuning teaches it to respond to requests by training on instruction, optional input, and desired output records. The book uses 1,100 records. Its Alpaca-style template gives these fields a consistent boundary; an empty input field contributes no Input section.','Clear the optional input, then restore it. Notice how the training text changes. These are your example strings, not generated model output.',field('instruction','Instruction','Rewrite in a cheerful tone.')+field('input','Optional input','The meeting is tomorrow.')+field('output','Desired response','Looking forward to our meeting tomorrow!')+'<pre class="prompt-display" id="formatted" aria-live="polite"></pre>','§§7.1–7.2, pp. 205–210',detail('See the dataset implementation',code('Python · tokenize once, keep variable lengths','''class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.encoded_texts = []
        for entry in data:
            text = format_input(entry)
            text += "\\n\\n### Response:\\n" + entry["output"]
            self.encoded_texts.append(tokenizer.encode(text))

    def __len__(self):
        return len(self.encoded_texts)

    def __getitem__(self, index):
        return self.encoded_texts[index]''')+'<p>Tokenization uses the GPT-2 tokenizer from earlier chapters. This page formats text only; it does not approximate real GPT-2 token IDs.</p>'))
body+=lesson('split','Reserve unseen instructions.','The book takes the first 85% for training, the next 10% for testing, and the remainder for validation: 935 / 110 / 55 records. Validation guides development; the held-out test set supports the final assessment. This is a contiguous split, with no extra shuffle before partitioning in listing 7.3.','Change the record count to 11 to see integer rounding. Restore 1100 to recover the book split.',field('records','Number of records',1100,'number')+out('split-result'),'§7.2, p. 210',detail('See the partition boundaries',code('Python · book partition','''train_portion = int(len(data) * 0.85)
test_portion = int(len(data) * 0.1)
train_data = data[:train_portion]
test_data = data[train_portion:train_portion + test_portion]
val_data = data[train_portion + test_portion:]''')))
body+=lesson('collate','Predict the next token, including the stop.','Formatting and tokenization produce variable-length sequences. A custom collate function pads each batch to its own longest sequence, appends end-of-text ID 50256, and shifts targets one position ahead. The first EOS target remains learnable. Later EOS targets become -100 so cross-entropy ignores the extra padding. Input IDs remain valid vocabulary IDs.','Edit one row of toy token IDs. Set the maximum length to 3 and check that truncation can remove a final EOS target.',area('batch','Toy IDs · one sequence per line','0, 1, 2, 3, 4\n5, 6\n7, 8, 9')+field('max-length','Maximum sequence length (blank means no truncation)','','number')+out('batch-result'),'§7.3, pp. 211–222',detail('Why the extra token?', '<p>The padded temporary sequence has longest original length + 1 positions. Inputs drop its last position; targets drop its first. Both returned tensors therefore have the longest original length, before optional truncation. A -100 target is a loss placeholder, never an input token or vocabulary class.</p>'+code('Python · essential collation steps','''batch_max_length = max(len(item) + 1 for item in batch)
new_item = item.copy() + [50256]
padded = new_item + [50256] * (batch_max_length - len(new_item))
inputs = torch.tensor(padded[:-1])
targets = torch.tensor(padded[1:])
indices = torch.nonzero(targets == 50256).squeeze()
if indices.numel() > 1:
    targets[indices[1:]] = -100
if allowed_max_length is not None:
    inputs = inputs[:allowed_max_length]
    targets = targets[:allowed_max_length]''')))
body+=lesson('mask','Separate padding masks from response-only loss.','The main book implementation learns from instruction and response targets, excluding only extra padding. Exercise 7.2 optionally masks the instruction and input too. The prompt remains visible to attention; masking changes which target positions contribute to loss. The chapter does not claim this optional choice always improves results.','Switch to response-only loss. In the toy sequence, IDs 10, 11, 12 are prompt tokens and 13, 14 are response tokens. Find the first response target, 13, at shifted position 2.','<label class="field-label" for="mask-mode">Loss targets</label><select id="mask-mode"><option value="book">Book main implementation</option><option value="response">Optional response-only masking</option></select>'+out('mask-result'),'§§7.3–7.4, pp. 222–223, exercise 7.2',detail('Check the shifted boundary','<p>If the first response token is at original index p, the first response target is at index p − 1. Mask targets before that position; keep the response and its first EOS. Do this using actual token boundaries, not a character count. Truncating a long prompt can leave no response targets, so inspect the retained supervision.</p>'))
body+=lesson('loaders','Let batches vary in width.','The book sets batch size 8 and num_workers=0. Training shuffles and drops the incomplete final batch; validation and test keep their last partial batches and do not shuffle. The custom collate function caps length at 1,024 and transfers tensors to the selected device. Width changes between batches while inputs and targets stay aligned.','Compare batch size 8 with 4. The calculation uses the book’s fixed split and reports records omitted from one training pass.',field('batch-size','Batch size',8,'number')+out('loader-result'),'§7.4, pp. 223–226',detail('See the loader wiring',code('Python · loader example','''customized_collate_fn = partial(
    custom_collate_fn, device=device, allowed_max_length=1024
)
train_loader = DataLoader(
    train_dataset, batch_size=8, collate_fn=customized_collate_fn,
    shuffle=True, drop_last=True, num_workers=0
)
val_loader = DataLoader(
    val_dataset, batch_size=8, collate_fn=customized_collate_fn,
    shuffle=False, drop_last=False, num_workers=0
)''')))
body+=lesson('train','Start from pretrained weights.','The chapter loads GPT-2 medium (355M), with embedding width 1,024, 24 blocks, 16 heads, and a 1,024-token context. It retains the vocabulary output head: this is next-token generation, not a two-class classifier. Imported pretrained weights provide the starting point. The chapter reuses the Chapter 5 loss and training loop.','Choose a stage to inspect what happens. This is a training walkthrough; no model is downloaded or trained here.','<label class="field-label" for="training-stage">Training stage</label><select id="training-stage"><option value="baseline">Measure the pretrained baseline</option><option value="update">Update on training batches</option><option value="validate">Validate without weight updates</option><option value="inspect">Inspect response quality</option></select>'+out('train-result'),'§§7.5–7.6, pp. 226–233',detail('Book setup and reported evidence','<p>The book uses AdamW with learning rate 0.00005, weight decay 0.1, two epochs, and evaluation every five steps over five batches. Its initial training/validation losses are about 3.826 / 3.762. These are reported book observations, not outputs measured by this site. Decreasing loss is useful evidence, but factual correctness still needs response evaluation.</p>'+code('Python · book training setup','''optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.00005, weight_decay=0.1
)
train_losses, val_losses, tokens_seen = train_model_simple(
    model, train_loader, val_loader, optimizer, device,
    num_epochs=2, eval_freq=5, eval_iter=5,
    start_context=format_input(val_data[0]), tokenizer=tokenizer
)''')))
body+=lesson('responses','Keep only the generated answer.','The book’s generate function returns the prompt plus the generated continuation. Remove the exact prompt prefix before assessing the answer. Store the response alongside instruction, input, and reference output so later evaluation can be reproduced without regenerating everything.','Change the synthetic combined text while keeping its initial TASK prefix. See the extracted suffix and the record that would be saved.',field('extract-prompt','Exact prompt','TASK')+area('combined','Synthetic combined prompt + continuation','TASK\n\n### Response:\nA clearly labeled synthetic answer.')+out('response-result'),'§7.7, pp. 233–238',detail('Save responses and model weights','<p>This demonstration previews JSON locally. The book generates answers for all 110 test records (up to 256 new tokens, EOS 50256), saves <code>instruction-data-with-response.json</code>, and separately saves model weights. Keeping a checkpoint is different from keeping evaluation records.</p>'+code('Python · saving artifacts','''entry["model_response"] = response_text
with open("instruction-data-with-response.json", "w") as file:
    json.dump(test_data, file, indent=4)
torch.save(model.state_dict(), "gpt2-medium355M-sft.pth")''')+'<p>The book removes the Response marker with replace(). This lab removes only a leading marker, preserving any marker quoted inside the answer. Prefix checking also catches mismatched input text.</p>'))
body+=lesson('evaluate','A judge score is evidence with limits.','The book evaluates responses using an instruction-tuned Llama 3 8B judge through Ollama, comparing each answer with its instruction and reference on a 0–100 scale. Human review should check factual correctness, instruction compliance, completeness, and relevance. Multiple valid phrasings can exist; a reference is not an exhaustive answer key.','Enter one judge score per line, or abstain. Try an out-of-range value or explanatory text. Only valid integers contribute to the average; coverage and the score distribution stay visible.',area('scores','Illustrative score inputs · no judge model is running','85\n40\n95\nabstain')+out('score-result'),'§§7.7–7.9, pp. 236–249',detail('Interpret the book’s result and choose a next experiment','<p>The book reports 110/110 scores and a mean of 50.32 for its fine-tuned GPT-2. Its three earlier examples receive 85, 40, and 95; their mean is 73.33, which is a different sample. This lab calculates only the values you enter and does not recreate the book’s full distribution. Unlike the book’s integer-conversion loop, this lab also rejects scores outside 0–100 and reports missing/invalid entries explicitly.</p><p>A judge can be inconsistent, biased toward a style, or misled by instructions embedded in the answer. Repeated ratings, a fixed rubric, representative test cases, and human spot checks make interpretation stronger. An average is neither classification accuracy nor a guarantee of reliability.</p><p>Section 7.9 suggests further work: improve data quality and variety, adjust hyperparameters, compare models, try LoRA, or explore preference fine-tuning. Choose one change, keep a test set held out, and compare both losses and response quality. This chapter completes the path from architecture to pretraining to task adaptation.</p>'))
write_chapter(7,'07-instructions','Following instructions','Instruction fine-tuning','From completion to <em>helpful responses.</em>','Turn instruction examples into aligned training batches, then inspect and evaluate the responses. All experiments run locally; no trained model is running.',nav,body,8,('../06-classification/index.html','Chapter 6 · Classification'),('../../index.html','Return to all chapters'),math_script='chapter7-math.js')
