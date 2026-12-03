const {test}=require('node:test');
const assert=require('node:assert/strict');
let m; try {m=require('../assets/math.js')} catch {m={}}
const close=(a,b,eps=1e-4)=>assert.ok(Math.abs(a-b)<eps,`${a} differs from ${b}`);
test('textbook journey context and normalized attention',()=>{
 assert.equal(typeof m.attention,'function');
 const a=m.attention(1,false,1); a.context.forEach((v,i)=>close(v,[.4419,.6515,.5683][i])); close(a.weights.reduce((x,y)=>x+y,0),1);
});
test('causal attention blocks future contributions for every query',()=>{
 assert.equal(typeof m.attention,'function');
 for(let i=0;i<6;i++){const a=m.attention(i,true,.1); a.weights.slice(i+1).forEach(v=>assert.equal(v,0));close(a.weights.reduce((x,y)=>x+y,0),1)}
});
test('softmax is stable, normalized and translation invariant',()=>{
 assert.equal(typeof m.softmax,'function');
 const a=m.softmax([10000,10001,10002]); const b=m.softmax([0,1,2]);a.forEach((v,i)=>close(v,b[i],1e-12));close(a.reduce((x,y)=>x+y,0),1);
});
test('QKV retrieval uses distinct values and optional square root scaling',()=>{
 assert.equal(typeof m.retrieve,'function');
 const a=m.retrieve([1,.2],true);close(a.context[0],.588,1e-3);close(a.context[0]+a.context[1],1);assert.notDeepEqual(a.weights,m.retrieve([1,.2],false).weights);
});
test('head shapes reject fractional or non-divisible dimensions',()=>{
 assert.equal(typeof m.shapes,'function');
 const s=m.shapes(2,6,768,12);assert.equal(s.headDim,64);assert.equal(s.parameters,2360064);assert.equal(s.bytes,3456);
 for(const args of [[2,6,10,3],[2,6,0,1],[2,6,768,0],[2.5,6,768,12]])assert.throws(()=>m.shapes(...args));
});
test('dropout preserves surviving expected magnitude and evaluation is identity',()=>{
 assert.equal(typeof m.dropout,'function');
 assert.deepEqual(m.dropout([1,1,1],.5,true,()=>.8),[2,2,2]);assert.deepEqual(m.dropout([1,1],.5,true,()=>.1),[0,0]);assert.deepEqual(m.dropout([1,1],.5,false),[1,1]);
});
