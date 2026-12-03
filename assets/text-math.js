(function(root){'use strict';
function tokenize(text){return text.match(/<\|[^|]*\|>|[\p{L}\p{N}_]+(?:['’][\p{L}\p{N}_]+)*|[^\s]/gu)||[]}
function bytes(text){return Array.from(new TextEncoder().encode(text))}
function vocabulary(text){return ['<|unk|>','<|endoftext|>',...Array.from(new Set(tokenize(text))).filter(t=>!['<|unk|>','<|endoftext|>'].includes(t)).sort()]}
function encode(text,vocab){const ids=new Map(vocab.map((t,i)=>[t,i]));return tokenize(text).map(t=>ids.has(t)?ids.get(t):ids.get('<|unk|>'))}
function windows(ids,length,stride){if(![length,stride].every(n=>Number.isInteger(n)&&n>0))throw new Error('Length and stride must be positive integers');const result=[];for(let i=0;i+length<ids.length;i+=stride)result.push({start:i,input:ids.slice(i,i+length),target:ids.slice(i+1,i+length+1)});return result}
function mergeStep(corpus){const counts=new Map();for(const word of corpus)for(let i=0;i<word.symbols.length-1;i++){const pair=JSON.stringify(word.symbols.slice(i,i+2));counts.set(pair,(counts.get(pair)||0)+word.count)}let best=null,frequency=0;for(const [pair,n]of counts)if(n>frequency){best=pair;frequency=n}if(!best)return {pair:null,frequency:0,corpus:corpus.map(w=>({...w,symbols:[...w.symbols]}))};const pair=JSON.parse(best);return {pair,frequency,corpus:corpus.map(w=>{const symbols=[];for(let i=0;i<w.symbols.length;i++){if(w.symbols[i]===pair[0]&&w.symbols[i+1]===pair[1]){symbols.push(pair.join(''));i++}else symbols.push(w.symbols[i])}return {symbols,count:w.count}})}}
const embeddings=[[.3374,-.1778,-.1690],[.9178,1.5810,1.3010],[1.2753,-.2010,-.1606],[-.4015,.9666,-1.1481],[-1.1589,.3255,-.6315],[-2.8400,-.7849,-1.4096]];
const positions=[[.1,0,-.1],[0,.2,.1],[-.2,.1,.2],[.3,-.1,0]];
function embed(id){if(!Number.isInteger(id)||id<0||id>=embeddings.length)throw new Error('Token ID must be from 0 to 5');return [...embeddings[id]]}
function positioned(id,pos,enabled=true){if(!Number.isInteger(pos)||pos<0||pos>=positions.length)throw new Error('Position must be from 0 to 3');return embed(id).map((v,i)=>v+(enabled?positions[pos][i]:0))}
function trainingPairs(tokens){return tokens.slice(1).map((target,i)=>({context:tokens.slice(0,i+1),target}))}
function nextDistribution(corpus,previous){const words=tokenize(corpus),counts=new Map();for(let i=0;i<words.length-1;i++)if(words[i]===previous)counts.set(words[i+1],(counts.get(words[i+1])||0)+1);const total=[...counts.values()].reduce((s,v)=>s+v,0);return [...counts].map(([token,count])=>({token,count,probability:count/total})).sort((a,b)=>b.count-a.count)}
const api={tokenize,bytes,vocabulary,encode,windows,mergeStep,embeddings,positions,embed,positioned,trainingPairs,nextDistribution};if(typeof module==='object'&&module.exports)module.exports=api;else root.TextMath=api;
})(typeof globalThis!=='undefined'?globalThis:this);
