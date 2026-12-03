'use strict';
const M=window.Chapter4Math;
const questions=[
{q:'Which output shape does GPT produce for two sequences of four tokens?',options:['[2, 4, 768]','[2, 4, 50257]','[2, 50257]','[4, 2]'],answer:1,why:'The vocabulary head emits a logit for every vocabulary item at every input position (§4.1, pp. 98–99; §4.6, p. 120).'},
{q:'Across which axis does the chapter’s LayerNorm compute its statistics?',options:['The batch axis','All tokens jointly','The last, feature axis for each token','The vocabulary IDs'],answer:2,why:'Each token is normalized independently across its embedding features, using population variance (§4.2, pp. 102–104).'},
{q:'What does epsilon do for a constant feature vector?',options:['Adds more tokens','Prevents division by zero','Trains the scale','Removes the final normalization'],answer:1,why:'The positive epsilon is added inside the variance square root; zero-centered constant features remain finite (§4.2, p. 103).'},
{q:'What shape does the first feed-forward linear layer produce from [2, 3, 768]?',options:['[2, 3, 3072]','[2, 12, 768]','[2, 3, 50257]','[2, 3, 192]'],answer:0,why:'The first map expands the feature width fourfold; GELU keeps that shape and the second map projects back (§4.3, pp. 107–108).'},
{q:'What makes a shortcut a residual connection?',options:['It replaces the input with zeros','It concatenates features','It adds a matching-shaped input to the branch output','It always doubles the number of tokens'],answer:2,why:'The addition preserves an identity route for information and gradients (§4.4, pp. 109–113).'},
{q:'Which order matches the first branch of the book’s transformer block?',options:['Attention → addition → normalization','LayerNorm → attention → dropout → residual addition','Dropout → output head → attention','Feed forward → attention → normalization'],answer:1,why:'This is a pre-norm block. A second pre-norm feed-forward branch follows it (§4.5, pp. 114–116).'},
{q:'Why does the book’s “124M” implementation initially count about 163M parameters?',options:['The batch creates new weights','Every token has its own transformer','Token embedding and output weights are separate','The vocabulary is doubled'],answer:2,why:'Weight tying shares the two [50257, 768] matrices, reducing distinct parameters to about 124M (§4.6, pp. 120–122).'},
{q:'What does each greedy generation iteration append?',options:['All input-position predictions','The last position’s highest-scoring vocabulary ID','A new embedding matrix','A randomly chosen training example'],answer:1,why:'Crop the model context, take the last output position, select argmax, then append one ID to the full sequence. Random weights still give incoherent text (§4.7, pp. 124–127).'}
];
const tasks=[
'Build a dummy backbone with token and position embeddings; verify [2, 4, 50257] logits (§4.1, pp. 95–99).',
'Implement last-axis LayerNorm with population variance, epsilon, learned scale and shift; test constant input (§4.2, pp. 102–104).',
'Implement the tanh GELU approximation and a width → 4×width → width feed-forward module (§4.3, pp. 105–108).',
'Add a shape check before a residual addition and compare gradients with shortcuts enabled and disabled (§4.4, pp. 109–113).',
'Assemble two pre-norm residual branches and verify that a transformer block preserves [B, T, D] (§4.5, pp. 114–116).',
'Assemble GPT with 12 blocks and a final vocabulary head; count parameters and FP32 parameter storage (§4.6, pp. 117–122).',
'Write a greedy loop that crops only the model input, uses the last logits, and appends one ID per iteration (§4.7, pp. 124–126).',
'Run an untrained model in evaluation mode and explain why completing the architecture does not produce coherent language (§4.7, pp. 126–127).'
];
const {$}=window.LessonUI.mount({chapter:4,questions,tasks});
const fmt=x=>Number(x).toFixed(4),vec=x=>'['+x.map(fmt).join(', ')+']';
function norm(){const x=$('norm-vector').value==='constant'?[3,3,3,3]:[1,2,3,4],r=M.layerNorm(x,+$('norm-epsilon').value),s=M.stats(r.values);$('norm-result').textContent=`Input mean ${fmt(r.mean)} · population variance ${fmt(r.variance)}. Normalized features ${vec(r.values)}. Output mean ${fmt(s.mean)} · population variance ${fmt(s.variance)} (scale 1, shift 0).`;}
['norm-vector','norm-epsilon'].forEach(id=>$(id).addEventListener('change',norm));norm();
function activation(){const x=+$('gelu-input').value;$('gelu-result').textContent=`x = ${fmt(x)} → GELU ${fmt(M.gelu(x))} · ReLU ${fmt(Math.max(0,x))}`;}
$('gelu-input').addEventListener('input',activation);activation();
function residual(){const x=[1,0,-1],s=+$('residual-strength').value,branch=[.5,1,.25].map(v=>v*s),enabled=$('residual-enabled').checked;$('residual-result').textContent=`Input x = ${vec(x)}. Branch F(x) = ${vec(branch)}. ${enabled?'x + F(x)':'F(x) alone'} = ${vec(enabled?M.residual(x,branch):branch)}.`;}
['residual-strength','residual-enabled'].forEach(id=>$(id).addEventListener('input',residual));residual();
function model(){const T=+$('model-tokens').value,r=M.shapes(2,T);$('model-result').textContent=`Two sequences × ${T} tokens. Hidden states [${r.hidden.join(', ')}] → feed-forward expansion [${r.ffn.join(', ')}] → hidden width 768 → logits [${r.logits.join(', ')}]. Head width: ${r.headDim}. Untied parameters: ${r.parameters.toLocaleString()}; tied: ${r.tiedParameters.toLocaleString()}. FP32 parameters alone: ${(r.bytes/1048576).toFixed(2)} MiB. Shape arithmetic only; no tensors or weights allocated.`;}
$('model-tokens').addEventListener('input',model);model();
let sequence=[0,1,2,3],steps=0;
const scriptedLogits=[[.1,1.2,-.5,2.8,.4],[.4,-.2,3.1,.8,1],[1.1,.3,.2,.4,2.5],[2.2,.2,-.4,1,.7]];
function generation(last){const size=+$('generation-context').value;let message=`Recorded sequence: [${sequence.join(', ')}]. Next model input crop (last ${size}): [${sequence.slice(-size).join(', ')}].`;
if(last)message=`Step ${steps}: model saw [${last.context.join(', ')}]. Scripted last-position logits [${scriptedLogits[(steps-1)%4].join(', ')}] → argmax vocabulary ID ${last.next}. ${message}`;
else message=`${steps} appended tokens. ${message}`;
$('generation-result').textContent=message;$('generation-step').disabled=steps>=12;}
$('generation-step').addEventListener('click',()=>{const s=M.greedyStep(sequence,+$('generation-context').value,scriptedLogits[steps%4]);sequence=s.sequence;steps++;generation(s);});
$('generation-reset').addEventListener('click',()=>{sequence=[0,1,2,3];steps=0;generation();});
$('generation-context').addEventListener('change',()=>generation());generation();
