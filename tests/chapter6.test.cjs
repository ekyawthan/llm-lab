const test=require('node:test');
const assert=require('node:assert/strict');
let M;try{M=require('../assets/chapter6-math.js')}catch{M={}}
test('book balancing retains 747 per class and splits with floored boundaries',()=>{assert.equal(typeof M.balanceSplit,'function');assert.deepEqual(M.balanceSplit(4825,747),{perClass:747,total:1494,removed:4078,train:1045,validation:149,test:300});});
test('padding truncates before adding EOS IDs without mutating input',()=>{assert.equal(typeof M.pad,'function');const a=[5,6];assert.deepEqual(M.pad(a,4),[5,6,50256,50256]);assert.deepEqual(M.pad([1,2,3],2),[1,2]);assert.deepEqual(a,[5,6]);assert.throws(()=>M.pad(a,0));});
test('last physical position supplies classification logits, including padding',()=>{assert.equal(typeof M.lastPosition,'function');assert.deepEqual(M.lastPosition([[[5,0],[0,3]],[[1,2],[4,0]]]),[[0,3],[4,0]]);});
test('stable softmax, target cross entropy and example accuracy agree',()=>{assert.equal(typeof M.evaluate,'function');let r=M.evaluate([[0,Math.log(3)],[3,0]],[1,1]);assert.ok(Math.abs(r.probabilities[0][1]-.75)<1e-12);assert.deepEqual(r.predictions,[1,0]);assert.equal(r.accuracy,.5);assert.ok(Math.abs(r.loss-(-Math.log(.75)+Math.log1p(Math.exp(3)))/2)<1e-12);assert.ok(Number.isFinite(M.evaluate([[1000,-1000]],[1]).loss));assert.equal(M.evaluate([[0,0]],[0]).accuracy,1);});
