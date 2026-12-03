(function(root,factory){if(typeof module==='object'&&module.exports)module.exports=factory();else root.Chapter4Math=factory();})(typeof globalThis!=='undefined'?globalThis:this,function(){
'use strict';
const config=Object.freeze({vocab_size:50257,context_length:1024,emb_dim:768,n_heads:12,n_layers:12,drop_rate:.1,qkv_bias:false});
function vector(x){if(!Array.isArray(x)||!x.length||x.some(v=>!Number.isFinite(v)))throw new Error('Use a nonempty vector of finite numbers.');}
function stats(x){vector(x);const mean=x.reduce((a,b)=>a+b,0)/x.length;return{mean,variance:x.reduce((a,b)=>a+(b-mean)**2,0)/x.length};}
function layerNorm(x,eps=1e-5,scale=1,shift=0){if(!(eps>0)||!Number.isFinite(eps)||!Number.isFinite(scale)||!Number.isFinite(shift))throw new Error('Epsilon must be positive; affine values must be finite.');const s=stats(x);return{...s,values:x.map(v=>scale*(v-s.mean)/Math.sqrt(s.variance+eps)+shift)};}
function gelu(x){if(!Number.isFinite(x))throw new Error('Use a finite number.');return .5*x*(1+Math.tanh(Math.sqrt(2/Math.PI)*(x+.044715*x**3)));}
function residual(x,branch){vector(x);vector(branch);if(x.length!==branch.length)throw new Error('Residual shapes must match.');return x.map((v,i)=>v+branch[i]);}
function shapes(B,T,c=config){for(const v of [B,T,c.vocab_size,c.context_length,c.emb_dim,c.n_heads,c.n_layers])if(!Number.isSafeInteger(v)||v<1)throw new Error('Dimensions must be positive whole numbers.');if(T>c.context_length)throw new Error('Sequence exceeds positional embedding context.');if(c.emb_dim%c.n_heads)throw new Error('Embedding width must divide evenly into heads.');const D=c.emb_dim,V=c.vocab_size;const block=12*D*D+10*D+(c.qkv_bias?3*D:0);const parameters=2*V*D+c.context_length*D+c.n_layers*block+2*D;return{hidden:[B,T,D],ffn:[B,T,4*D],logits:[B,T,V],headDim:D/c.n_heads,parameters,tiedParameters:parameters-V*D,bytes:4*parameters};}
function greedyStep(sequence,contextSize,logits){vector(sequence);vector(logits);if(!Number.isSafeInteger(contextSize)||contextSize<1)throw new Error('Context size must be a positive whole number.');let next=0;logits.forEach((v,i)=>{if(v>logits[next])next=i;});return{context:sequence.slice(-contextSize),next,sequence:[...sequence,next]};}
return{config,stats,layerNorm,gelu,residual,shapes,greedyStep};
});
