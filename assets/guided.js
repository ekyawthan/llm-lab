/* One consistent navigation system for every chapter. No content is discarded. */
(function(){
'use strict';
const main=document.querySelector('.lesson-main');
if(!main)return;
const sections=[...main.querySelectorAll(':scope > .lesson-section')];
const originalLinks=[...document.querySelectorAll('.sidebar nav a')];
const labels=sections.map(s=>originalLinks.find(a=>a.hash===`#${s.id}`)?.textContent.replace(/^\s*\d+\s*/, '').replace('TRY IT','').trim()||s.querySelector('h2,h1')?.textContent||s.id);
const chapter=Number((document.title.match(/Chapter (\d+)/)||[])[1]||3);
function foldNodes(parent,nodes,title){if(!nodes.length)return;const detail=document.createElement('details');detail.className='optional-detail';const summary=document.createElement('summary');summary.textContent=title;detail.append(summary);parent.insertBefore(detail,nodes[0]);nodes.forEach(n=>detail.append(n));return detail}
// Keep the first experiment straightforward. Mathematical extensions remain nearby.
if(chapter===3){
 const attention=document.getElementById('self-attention');
 const lab=attention.querySelector('.experiment');
 const tail=[...attention.children].slice([...attention.children].indexOf(lab)+1);
 foldNodes(attention,tail,'Optional: understand the calculations, softmax and heatmap');
 const controls=lab.querySelector('.lab-controls');if(controls)foldNodes(lab,[controls],'Extra controls: causal mask, temperature and reset');
 const qkv=document.getElementById('qkv'),equation=qkv.querySelector('.equation-banner');
 if(equation)foldNodes(qkv,[equation],'Optional: see the attention equation');
 const qkvExperiments=qkv.querySelectorAll(':scope > .experiment');
 if(qkvExperiments[1])foldNodes(qkv,[qkvExperiments[1]],'Optional: why divide scores by the square root?');
 const heads=document.getElementById('multihead'),headExperiments=[...heads.querySelectorAll(':scope > .experiment')];
 foldNodes(heads,headExperiments,'Optional: tensor shapes and memory use');
 const causal=document.getElementById('causal'),start=causal.querySelector('.two-col');
 if(start){const rest=[...causal.children].slice([...causal.children].indexOf(start));foldNodes(causal,rest,'Optional: how to implement the mask');}
}
// Code is available on demand, without interrupting a conceptual lesson.
sections.forEach(section=>{if(section.id==='implementation')return;[...section.querySelectorAll(':scope > .code-block')].forEach(block=>foldNodes(section,[block],'Optional: try the Python code'))});
const prompts={
 1:{landscape:'Try this: select a category to see where it fits.',training:'Try this: choose a training stage. The explanation below changes.',architecture:'Try this: select GPT-style decoder and follow its input and output.',prompting:'Try this: switch to Few-shot. Notice the examples added to the prompt.',generation:'Try this: click a suggested next token. Watch it become part of the input.'},
 2:{tokenization:'Try this: edit the sentence. Each colored box is one unit. You can compare other splitting methods afterward.',vocabulary:'Try this: replace “poetry” with “text” in the second input. Watch the unknown token disappear.',bpe:'Try this: press Merge most frequent pair once. Look for the two pieces that become one.',sampling:'Try this: change the context length. Compare the input and target rows: each target is one token ahead.',embeddings:'Try this: pick token ID 3. The highlighted fourth row is the vector you retrieve.',positions:'Try this: change the position index, keeping the token ID fixed. Only the position vector changes.',batching:'Try this: change the batch size. Notice which shapes change and which stay the same.'},
 3:{context:'Try this: switch between Was tired and Was flooded. Which word does “it” refer to?', 'self-attention':'Try this: click a word. Its bars show how much each token contributes to its new vector. Start with just this control.',qkv:'Try this: move Query dimension 1. The keys and values stay fixed; their weights change.',causal:'Try this: move the current token position. Tokens to its right become hidden.',dropout:'Try this: click New random mask. The zeroed connections change. Turn off Training mode to keep them all.',multihead:'The key idea: run several attention calculations in parallel, then combine their outputs. The dimension calculator below is optional.',implementation:'This lesson is optional coding practice. You can copy the module now, or continue to the questions and return later.',practice:'Pick an answer to see why it is right or wrong. Next question moves within this quiz; Next lesson leaves the quiz.'}
};
sections.forEach(s=>{const text=prompts[chapter]?.[s.id];if(text){const prompt=document.createElement('div');prompt.className='guide-prompt';prompt.textContent=text;const intro=s.querySelector(':scope > p');if(intro)intro.after(prompt);else s.querySelector('h2,h1')?.after(prompt)}});
const header=document.createElement('header');header.className='guide-header';header.innerHTML=`<a href="../../index.html" class="guide-book-link">LLM Lab <span>/</span> All chapters</a><span>Chapter ${chapter}</span>`;
document.body.insertBefore(header,document.body.firstChild);
const toolbar=document.createElement('div');toolbar.className='guide-toolbar';toolbar.innerHTML='<div class="guide-status"><span id="guide-step-count"></span><progress id="guide-progress" value="1"></progress></div><label class="guide-lesson-picker"><span>Choose a lesson</span><select id="guide-lesson-select"></select></label>';
main.insertBefore(toolbar,main.firstChild);
const select=document.getElementById('guide-lesson-select');sections.forEach((s,i)=>{const o=document.createElement('option');o.value=s.id;o.textContent=`${i+1}. ${labels[i]}`;select.append(o)});
const footer=document.createElement('nav');footer.className='guide-navigation';footer.setAttribute('aria-label','Lesson navigation');footer.innerHTML='<button id="guide-previous" class="button secondary">Previous lesson</button><span id="guide-next-title"></span><button id="guide-next" class="button primary">Next lesson</button>';
main.append(footer);
const summary=document.createElement('p');summary.className='guide-reassurance';summary.textContent='One idea at a time. The optional sections are there for when you want more detail.';toolbar.after(summary);
let current=0;
function savedStep(){try{return localStorage.getItem(`llmlab.ch${chapter}.lesson`)||'overview'}catch{return 'overview'}}
function resolve(id){const n=sections.findIndex(s=>s.id===id);return n<0?0:n}
function show(index,{focus=false,writeURL=true}={}){
 current=Math.max(0,Math.min(sections.length-1,index));
 sections.forEach((s,i)=>{s.classList.toggle('current-lesson',i===current);s.setAttribute('aria-hidden',String(i!==current))});
 select.value=sections[current].id;
 document.getElementById('guide-step-count').textContent=`Lesson ${current+1} of ${sections.length}`;
 const progress=document.getElementById('guide-progress');progress.max=sections.length;progress.value=current+1;
 document.getElementById('guide-previous').disabled=current===0;
 document.getElementById('guide-next').textContent=current===sections.length-1?'Back to the book':'Next lesson';
 document.getElementById('guide-next-title').textContent=current===sections.length-1?'Chapter complete when you feel ready.':`Up next: ${labels[current+1]}`;
 if(writeURL)history.replaceState(null,'',`#${sections[current].id}`);
 try{localStorage.setItem(`llmlab.ch${chapter}.lesson`,sections[current].id)}catch{}
 window.scrollTo({top:0,behavior:'instant'});
 if(focus){const heading=sections[current].querySelector('h1,h2');heading.setAttribute('tabindex','-1');heading.focus({preventScroll:true})}
}
select.addEventListener('change',()=>show(resolve(select.value),{focus:true}));
document.getElementById('guide-previous').addEventListener('click',()=>show(current-1,{focus:true}));
document.getElementById('guide-next').addEventListener('click',()=>{if(current===sections.length-1)location.href='../../index.html';else show(current+1,{focus:true})});
// A lesson's existing start/jump links use this same navigation, with no competing menus.
main.addEventListener('click',event=>{const link=event.target.closest('a[href^="#"]');if(link&&sections.some(s=>s.id===link.hash.slice(1))){event.preventDefault();show(resolve(link.hash.slice(1)),{focus:true})}});
window.addEventListener('hashchange',()=>{const id=location.hash.slice(1);if(sections.some(s=>s.id===id))show(resolve(id),{focus:true,writeURL:false})});
document.body.classList.add('guided');show(resolve(location.hash.slice(1)||savedStep()),{writeURL:true});
})();
