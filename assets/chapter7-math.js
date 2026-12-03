/* Pure, offline calculations. Toy IDs are not a GPT-2 tokenizer. */
(function(root,factory){if(typeof module==='object'&&module.exports)module.exports=factory();else root.Chapter7Math=factory()})(typeof globalThis!=='undefined'?globalThis:this,function(){
'use strict';
const whole=(n,min=0)=>Number.isSafeInteger(n)&&n>=min;
function formatInput(entry){return 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n'+entry.instruction+(entry.input?'\n\n### Input:\n'+entry.input:'')}
function formatTraining(entry){return formatInput(entry)+'\n\n### Response:\n'+entry.output}
function split(n){if(!whole(n))throw Error('Use a nonnegative integer dataset size.');const train=Math.floor(n*.85),test=Math.floor(n*.1);return {train,test,validation:n-train-test}}
function collate(batch,maxLength=null,responseStarts=null){
 if(!Array.isArray(batch)||!batch.length||batch.some(row=>!Array.isArray(row)||!row.length||row.some(x=>!whole(x)||x>50256)))throw Error('Use nonempty rows of token IDs from 0 to 50256.');
 if(maxLength!==null&&!whole(maxLength,1))throw Error('Maximum length must be a positive integer.');
 if(responseStarts!==null&&(!Array.isArray(responseStarts)||responseStarts.length!==batch.length||responseStarts.some((x,i)=>!whole(x)||x>batch[i].length)))throw Error('Response boundaries must lie within each sequence.');
 const width=Math.max(...batch.map(row=>row.length)),inputs=[],targets=[];
 batch.forEach((row,r)=>{const padded=row.concat(Array(width+1-row.length).fill(50256));const input=padded.slice(0,-1);let seen=false;const target=padded.slice(1).map((x,i)=>{let y=x;if(x===50256){if(seen)y=-100;seen=true}if(responseStarts!==null&&i<responseStarts[r]-1)y=-100;return y});inputs.push(input.slice(0,maxLength===null?width:maxLength));targets.push(target.slice(0,maxLength===null?width:maxLength))});return {inputs,targets};
}
function loader(n,batchSize,dropLast){if(!whole(n)||!whole(batchSize,1))throw Error('Use whole record counts and a positive batch size.');const batches=dropLast?Math.floor(n/batchSize):Math.ceil(n/batchSize),used=dropLast?batches*batchSize:n;return {batches,used,dropped:n-used,last:batches?(dropLast?batchSize:(n%batchSize||batchSize)):0}}
function extract(prompt,combined){if(!combined.startsWith(prompt))throw Error('Combined text must start with the exact prompt.');return combined.slice(prompt.length).trim().replace(/^### Response:\s*/,'').trim()}
function scores(values){const valid=[],bins=[0,0,0,0,0];for(const value of values){const s=String(value).trim();if(!/^\d+$/.test(s))continue;const n=Number(s);if(n<=100){valid.push(n);bins[Math.min(4,Math.floor(n/20))]++}}return {valid,invalid:values.length-valid.length,total:values.length,average:valid.length?valid.reduce((a,b)=>a+b,0)/valid.length:null,bins}}
return {formatInput,formatTraining,split,collate,loader,extract,scores};
});
