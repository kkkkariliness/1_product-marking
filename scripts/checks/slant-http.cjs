const fs=require('node:fs');
const assert=require('node:assert/strict');
(async()=>{
const base='http://127.0.0.1:8000/';
const folder=fs.readdirSync('..').find(s=>s.startsWith('Проект '));
const form=new FormData();
form.append('image',new Blob([fs.readFileSync('../'+folder+'/190202~1.JPG')],{type:'image/jpeg'}),'input.jpg');
const data=await (await fetch(base+'recognize',{method:'POST', body:form})).json();
assert.equal(data.heat,'2023-В203536');
assert.equal(data.sheet,'191602000');
const saved=await (await fetch(base+'save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({receipt:data.receipt,heat:data.heat,sheet:data.sheet})})).json();
assert.deepEqual(saved.final,saved.recognized);
console.log(saved,data.elapsed_seconds);
fs.writeFileSync('reports/slant-train-smoke.json',JSON.stringify({angle:data.angle,seconds:data.elapsed_seconds,saved},null,2));
})();
