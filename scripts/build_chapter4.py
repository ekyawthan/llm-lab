"""Build Chapter 4's original, book-mapped guided lessons."""
from lesson_template import section, experiment, code, write_chapter

def ref(s,p): return f'<p class="source-reference">Book reference: §{s} · printed pp. {p}.</p>'
def prompt(s): return f'<p class="guide-prompt"><strong>Try this:</strong> {s}</p>'
def detail(name,s): return '<details class="optional-detail"><summary>See the implementation idea</summary>'+code(name,s)+'</details>'
def slider(id,label,lo,hi,value,step=1): return f'<label class="range-control" for="{id}">{label}<input id="{id}" type="range" min="{lo}" max="{hi}" value="{value}" step="{step}"></label>'
nav=[('overview','Overview'),('architecture','The GPT backbone'),('normalization','Layer normalization'),('gelu','GELU and feed forward'),('residual','Shortcut connections'),('block','The transformer block'),('model','Assemble GPT'),('generation','Generate one token at a time'),('practice','Knowledge check'),('mastery','Coding practice')]
body=section('architecture','4.1 · THE BIG PICTURE','Build a repeated pattern.', '''<p>A GPT model starts with token and position embeddings, passes those vectors through repeated transformer blocks, then applies a final normalization and a linear vocabulary head. The output contains one next-token score vector per input position. Chapter 3 supplied attention; this chapter supplies the rest of the architecture.</p><p>The book’s GPT-2 small configuration uses a vocabulary of <strong>50,257</strong>, context length <strong>1,024</strong>, embedding width <strong>768</strong>, <strong>12 heads</strong> and <strong>12 blocks</strong>. Its dropout rate is 0.1 and Q/K/V bias is initially disabled. Each head receives 768 ÷ 12 = 64 features. These settings describe the architecture, not learned knowledge.</p><div class="formula">Token IDs → token + position embeddings → embedding dropout → 12 blocks → final LayerNorm → vocabulary logits</div><p>The initial dummy block and dummy normalization simply return their inputs. Replacing them is what turns the placeholder backbone into the complete architecture. Neither version has been trained at this stage.</p>'''+ref('4.1','93–99')+detail('Configuration and backbone sketch', '''cfg = dict(vocab_size=50257, context_length=1024, emb_dim=768,
           n_heads=12, n_layers=12, drop_rate=0.1, qkv_bias=False)
# Backbone sketch: each named module must be implemented first.
def backbone(ids, token_embedding, position_embedding, dropout,
             blocks, final_norm, output_head):
    import torch
    positions = torch.arange(ids.shape[1], device=ids.device)
    x = dropout(token_embedding(ids) + position_embedding(positions))
    return output_head(final_norm(blocks(x)))'''))
body+=section('normalization','4.2 · STABILIZE THE FEATURES','Normalize each token independently.', '''<p>LayerNorm measures the mean and variance across a token’s last dimension: its features. It does not mix tokens or examples in a batch. Centering and rescaling activations helps keep training stable. The implementation divides squared deviations by <em>n</em>, not <em>n − 1</em>, then adds epsilon inside the square root.</p><p>Learned scale and shift act after normalization, so the final result need not retain zero mean or unit variance. Epsilon also makes the normalized variance slightly less than one and keeps a constant vector finite.</p>'''+ref('4.2','99–104')+prompt('Compare the varied vector with the constant vector. Increase epsilon and watch the output variance decrease.')+experiment('REAL CALCULATION','A token with four features','01','''<label for="norm-vector">Feature vector</label><select id="norm-vector"><option value="varied">[1, 2, 3, 4]</option><option value="constant">[3, 3, 3, 3]</option></select><label for="norm-epsilon">Epsilon</label><select id="norm-epsilon"><option value="0.00001">0.00001 (book)</option><option value="0.1">0.1</option><option value="1">1</option></select><div id="norm-result" class="result-line" aria-live="polite"></div>''')+detail('LayerNorm calculation', '''def normalize_features(x, scale, shift, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    variance = x.var(dim=-1, keepdim=True, unbiased=False)
    return scale * (x - mean) / (variance + eps).sqrt() + shift'''))
body+=section('gelu','4.3 · NONLINEAR FEATURES','Expand, activate, project back.', '''<p>A feed-forward network applies the same two learned linear maps at every token position. First it expands the feature width from 768 to 3,072. GELU introduces a smooth nonlinearity, then a second map returns to 768 features. The batch and token axes stay unchanged. Attention mixes information across visible token positions; this network transforms each position separately.</p><p>The book uses GPT-2’s tanh approximation to GELU. Unlike ReLU, it can produce small negative outputs. This calculation shows the activation only; it does not simulate a trained feed-forward network.</p>'''+ref('4.3','105–108')+prompt('Move the input below zero. Compare GELU with ReLU, then try a positive input.')+experiment('REAL CALCULATION','GELU beside ReLU','02',slider('gelu-input','Activation input x',-3,3,-1,.1)+'<div id="gelu-result" class="result-line" aria-live="polite"></div><div class="formula">[B, T, 768] → Linear → [B, T, 3072] → GELU → Linear → [B, T, 768]</div>')+detail('Feed-forward sketch','''import torch
import torch.nn as nn
class ApproxGELU(nn.Module):
    def forward(self, x):
        return 0.5*x*(1 + torch.tanh((2/torch.pi)**0.5*(x + 0.044715*x**3)))
def feed_forward(width):
    return nn.Sequential(nn.Linear(width, 4*width), ApproxGELU(),
                         nn.Linear(4*width, width))'''))
body+=section('residual','4.4 · SHORTCUT CONNECTIONS','Keep a direct path through the block.', '''<p>A residual connection adds a branch’s output back to its input: <code>y = x + F(x)</code>. Matching shapes make elementwise addition possible. When the branch returns zero, the input still passes through unchanged. In backpropagation, this introduces an identity path alongside the branch’s derivative, helping gradients reach earlier layers.</p><p>This toy vector addition illustrates the forward pass. It does not calculate the book’s gradient experiment or guarantee that all gradients remain large.</p>'''+ref('4.4','109–113')+prompt('Set the branch strength to zero, then turn the shortcut off. Which output preserves the original input?')+experiment('ILLUSTRATIVE VECTORS','Add a branch to the input','03',slider('residual-strength','Branch strength',0,2,1,.1)+'''<label><input type="checkbox" id="residual-enabled" checked> Add the shortcut</label><div id="residual-result" class="result-line" aria-live="polite"></div>''')+detail('Shape-safe residual sketch','''def residual_add(x, branch):
    if x.shape != branch.shape:
        raise ValueError("Residual shapes must match")
    return x + branch'''))
body+=section('block','4.5 · ASSEMBLE THE PARTS','Normalize before each branch.', '''<p>A transformer block has two residual branches. The first normalizes its input, runs causal multi-head attention, applies dropout and adds the saved input. The second saves that updated tensor, normalizes it, runs the feed-forward network, applies dropout and adds its saved input. This is <strong>pre-norm</strong>: normalization precedes attention and feed forward.</p><ol><li>Save x → LayerNorm 1 → causal attention → dropout → add saved x.</li><li>Save updated x → LayerNorm 2 → feed forward → dropout → add updated x.</li></ol><p>Both branches preserve [batch, tokens, embedding width]. Causal masking still prevents a position from reading future tokens. The two normalizations have separate trainable scale and shift vectors. Dropout inside attention and dropout on branch outputs are distinct applications; evaluation mode disables dropout.</p>'''+ref('4.5','113–116')+prompt('Trace the first saved input to its addition. Then trace the updated input through the second shortcut.')+detail('Pre-norm block forward sketch','''def transformer_forward(x, norm1, attention, norm2, feed_forward, dropout):
    first_input = x
    x = first_input + dropout(attention(norm1(x)))
    second_input = x
    x = second_input + dropout(feed_forward(norm2(x)))
    return x'''))
body+=section('model','4.6 · THE COMPLETE GPT','Read shapes before allocating tensors.', '''<p>Stack 12 complete blocks, then apply a final LayerNorm and a bias-free linear projection from 768 features to 50,257 vocabulary scores. These scores are <strong>logits</strong>, not probabilities. A batch of two sequences with four tokens produces [2, 4, 50257]. The vocabulary projection changes the last axis; the blocks do not.</p><p>With separate token embedding and output matrices, the book’s implementation contains <strong>163,009,536 parameters</strong>. Sharing those matrices would reduce the distinct count to <strong>124,412,160</strong>, explaining the “124M” name. FP32 parameters alone take about <strong>621.83 MiB</strong> untied; training also needs activations, gradients and optimizer state.</p>'''+ref('4.6','117–122')+prompt('Change the token count. Notice which tensor axes change and why the parameter count stays fixed.')+experiment('SHAPE CALCULATOR','GPT-2 small, without loading weights','04',slider('model-tokens','Tokens per sequence',1,16,4)+'''<div id="model-result" class="result-line" aria-live="polite"></div>''')+detail('Count parameters in a constructed model','''def parameter_summary(model):
    count = sum(p.numel() for p in model.parameters())
    fp32_mib = count * 4 / (1024 ** 2)
    return count, fp32_mib'''))
body+=section('generation','4.7 · AUTOREGRESSIVE DECODING','Crop, predict, choose, append.', '''<p>For each new token, crop the running sequence to its last context-length tokens. Run the model on that crop, take only the last position’s logits, choose the highest-scoring vocabulary ID, then append it to the full running sequence. Repeat for the requested number of new tokens. Cropping limits the model input; it does not erase the recorded output.</p><p>Softmax preserves ranking, so argmax of logits selects the same token as argmax of their probabilities. This is greedy decoding. Use <code>model.eval()</code> to disable dropout and <code>torch.no_grad()</code> to avoid recording gradients. Neither operation trains a model. The book’s randomly initialized model produces incoherent output; pretraining comes next.</p>'''+ref('4.7','122–127')+prompt('Advance a few steps with context size 3, then compare size 5. Watch the model crop and the full sequence separately. Reset to start again.')+experiment('SCRIPTED LOOP SCHEMATIC','Follow greedy decoding mechanics','05','''<p class="caption">Illustrative vocabulary IDs 0–4 and scripted logits. No GPT model runs here; the logits do not depend on the context.</p><label for="generation-context">Context size</label><select id="generation-context"><option value="3">3 tokens</option><option value="5">5 tokens</option></select><div class="lab-controls"><button class="button primary" id="generation-step">Advance one token</button><button class="button secondary" id="generation-reset">Reset</button></div><div id="generation-result" class="result-line" aria-live="polite"></div>''')+detail('Greedy decoding sketch','''import torch
def greedy_decode(model, ids, steps, context_size):
    model.eval()
    for _ in range(steps):
        cropped = ids[:, -context_size:]
        with torch.no_grad():
            last_logits = model(cropped)[:, -1, :]
        chosen = last_logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat((ids, chosen), dim=1)
    return ids'''))
write_chapter(4,'04-gpt','Implementing a GPT model','The GPT architecture','Build the model.<br><em>Understand every part.</em>','Assemble attention, normalization, feed-forward networks and shortcuts into GPT, then follow the mechanics of generating one token at a time.',nav,body,8,('../03-attention/index.html','Chapter 3 · Attention'),('../05-pretraining/index.html','Chapter 5 · Pretraining'),math_script='chapter4-math.js')

# Shared practice shell is chapter-neutral; keep the chapter's source map explicit.
from pathlib import Path
output = Path(__file__).resolve().parents[1] / 'chapters/04-gpt/index.html'
page = output.read_text()
for anchor in ('practice', 'mastery'):
    start = page.index(f'<section class="lesson-section" id="{anchor}">')
    end = page.index('</h2>', start) + len('</h2>')
    page = page[:end] + ref('4.1–4.7', '93–127') + page[end:]
output.write_text(page)
