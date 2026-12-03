(function(){
'use strict';
const M=window.Chapter6Math,$=id=>document.getElementById(id);
const questions=[
{q:'What does this classification head produce?',options:['An unrestricted written answer','Scores for the predefined classes','A new tokenizer vocabulary'],answer:1,why:'Each output position has two scores: ham and spam. The final position supplies the message decision.'},
{q:'After balancing the book dataset, how many messages remain?',options:['5572','1494','747'],answer:1,why:'The procedure keeps 747 ham and all 747 spam messages.'},
{q:'How many test rows remain after the book’s split?',options:['298','299','300'],answer:2,why:'Floor training and validation separately: 1494 − 1045 − 149 = 300.'},
{q:'Which parameters are trainable in the book’s final setup?',options:['Only embeddings','All twelve blocks','New head, last block and final LayerNorm'],answer:2,why:'Earlier blocks and embeddings remain frozen after the head replacement and selective unfreezing.'},
{q:'Which position does [:, -1, :] select in a right-padded batch?',options:['The last physical position, which may be padding','The last non-padding token automatically','An average of the positions'],answer:0,why:'Negative indexing does not search for non-padding tokens. Preprocessing and pooling must agree at inference.'},
{q:'Why optimize cross entropy instead of accuracy?',options:['Accuracy is not differentiable','Cross entropy ignores true labels','Accuracy requires a vocabulary head'],answer:0,why:'Cross entropy gives a gradient from target probabilities; accuracy only counts correct decisions.'},
{q:'What changes at inference?',options:['Use a different tokenizer','Use evaluation mode and no gradient tracking','Restore the vocabulary head'],answer:1,why:'Keep the adapted head and the same tokenization, maximum length, padding and pooling policy.'},
{q:'What does 95.67% test accuracy on the book split establish?',options:['A result on that held-out SMS split','Guaranteed accuracy on new scams','That this browser trained GPT'],answer:0,why:'A test split estimates performance under its data conditions. These controls run calculations, not a spam model.'}
];
window.LessonUI.mount({chapter:6,questions,tasks:[
'Reproduce the 4825/747 class counts, undersample ham, and explain the lost information.',
'Implement the shuffled 70/10/remainder split and verify 1045/149/300 rows.',
'Tokenize messages in Python, pad with 50256, and test truncation at the training maximum.',
'Inspect an [8,120] input batch and its [8] class labels; account for drop_last.',
'Load matching pretrained GPT weights, replace the head, and print every trainable parameter name.',
'Extract the final physical position and calculate cross entropy and example-weighted accuracy.',
'Write the clear-gradients / loss / backward / step training loop and evaluate without gradients.',
'Save and reload the two-class model with its preprocessing settings; examine mistakes on held-out data.'
]});
function balance(){const book=$('balance-case').value==='book',r=M.balanceSplit(book?4825:11,book?747:5);$('balance-result').textContent=`${r.perClass} per class → ${r.total} total; ${r.removed} discarded. Train ${r.train} · validation ${r.validation} · test ${r.test}.`}
function padding(){const n=Number($('padding-length').value);$('padding-value').textContent=n;$('padding-result').textContent=`[${M.pad([31,42,53,64,75],n).join(', ')}] — ${n<5?5-n+' original IDs truncated':n-5+' padding IDs added'}. Final physical position: ${n-1} (zero-based).`}
function metrics(){const z=Number($('spam-logit').value),r=M.evaluate([[0,z],[2,0]],[1,0]);$('logit-value').textContent=z.toFixed(1);$('metric-result').textContent=`A: P(ham) ${r.probabilities[0][0].toFixed(3)}, P(spam) ${r.probabilities[0][1].toFixed(3)} → ${r.predictions[0]===1?'spam':'ham'}. B: [2, 0] → ham. Correct ${Math.round(r.accuracy*2)} / 2; accuracy ${(r.accuracy*100).toFixed(0)}%; mean cross entropy ${r.loss.toFixed(4)}.`}
$('balance-case').addEventListener('change',balance);$('padding-length').addEventListener('input',padding);$('spam-logit').addEventListener('input',metrics);balance();padding();metrics();
})();
