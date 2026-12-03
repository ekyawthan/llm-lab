/* Shared by the offline browser lesson and Node's numerical tests. */
(function(root){
'use strict';
const tokens=['Your','journey','starts','with','one','step'];
const X=[[.43,.15,.89],[.55,.87,.66],[.57,.85,.64],[.22,.58,.33],[.77,.25,.10],[.05,.80,.55]];
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
function softmax(scores){const max=Math.max(...scores);const exps=scores.map(v=>Math.exp(v-max));const sum=exps.reduce((a,b)=>a+b,0);return exps.map(v=>v/sum)}
function attention(query=1,causal=false,temperature=1){
 const scores=X.map(x=>dot(X[query],x));
 const weights=softmax(scores.map((s,j)=>causal&&j>query?-Infinity:s/temperature));
 return {scores,weights,context:[0,1,2].map(d=>X.reduce((s,x,j)=>s+weights[j]*x[d],0))};
}
function retrieve(q,scaled=true){const keys=[[1,0],[0,1],[.7,.7]],values=[[1,0],[0,1],[.5,.5]];const scores=keys.map(k=>dot(q,k)/(scaled?Math.sqrt(2):1));const weights=softmax(scores);return {scores,weights,context:[0,1].map(d=>values.reduce((s,v,j)=>s+weights[j]*v[d],0))}}
function shapes(B,T,D,H){if(![B,T,D,H].every(x=>Number.isInteger(x)&&x>0)||D%H)throw new Error('Use positive whole numbers; embedding dimension must be divisible by heads.');return {headDim:D/H,parameters:4*D*D+D,bytes:B*H*T*T*4}}
function dropout(values,p,training=true,random=Math.random){return values.map(v=>training?(random()<p?0:v/(1-p)):v)}
const api={tokens,X,dot,softmax,attention,retrieve,shapes,dropout};
if(typeof module==='object'&&module.exports)module.exports=api;else root.AttentionMath=api;
})(typeof globalThis!=='undefined'?globalThis:this);
