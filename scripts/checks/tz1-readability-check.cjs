const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
async function until(probe, timeout = 12000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    const value = await probe();
    if (value) return value;
    await pause(120);
  }
  throw Error('Timed out waiting for expected state');
}
(async () => {
  const dir = await fs.mkdtemp(path.resolve('.venv/readability-browser-'));
  const csv = path.join(dir,'marks.csv');
  const source = JSON.parse((await fs.readFile('reports/tz1-readability-browser-check.json','utf8')).replace(/^\uFEFF/,''));
  const filenames = (await fs.readFile('reports/tz1-readability-browser-check.csv','utf8')).trim().split(/\r?\n/).slice(1).map(line => line.split(',')[0]);
  assert.equal(filenames.length,3);
  const url = 'http://127.0.0.1:18574';
  const server = spawn(path.resolve('.venv/ocr/Scripts/python.exe'), ['-B','-X','utf8','scripts/readability_tool.py','--tz1','--csv',csv,'--note','interface check','--port','18574','--frames',...filenames],
    {windowsHide:true,stdio:['ignore','inherit','inherit'],env:{...process.env,PYTHONPATH:process.cwd()}});
  const edge = spawn(require('node:path').join(process.env['ProgramFiles(x86)'] || process.env.ProgramFiles, 'Microsoft/Edge/Application/msedge.exe'), [
    '--headless=new','--disable-gpu','--disable-background-networking','--disable-sync','--no-first-run',
    '--remote-debugging-port=0','--user-data-dir='+path.join(dir,'edge'),'about:blank'
  ],{windowsHide:true,stdio:'ignore'});
  let ws;
  try {
    await until(() => fetch(url+'/queue',{signal:AbortSignal.timeout(1000)}).then(r=>r.ok,()=>false),25000);
    const port = await until(async () => (await fs.readFile(path.join(dir,'edge','DevToolsActivePort'),'utf8').catch(()=> '')).split(/\r?\n/)[0],25000);
    const pages = await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
    ws = new WebSocket(pages.find(x=>x.type==='page').webSocketDebuggerUrl);
    await new Promise((resolve,reject)=>{ ws.addEventListener('open',resolve,{once:true}); ws.addEventListener('error',reject,{once:true}); });
    let sequence=0;
    const pending=new Map(), posts=[];
    ws.addEventListener('message',({data})=>{
      const msg=JSON.parse(data);
      if(msg.method==='Network.requestWillBeSent' && msg.params.request.method==='POST') posts.push(msg.params.request.postData);
      const waiter=pending.get(msg.id);
      if(!waiter) return;
      pending.delete(msg.id);
      if(msg.error) waiter.reject(Error(JSON.stringify(msg.error))); else waiter.resolve(msg.result);
    });
    function call(method,params={}) {
      return new Promise((resolve,reject)=>{
        const id=++sequence;
        const timer=setTimeout(()=>{pending.delete(id);reject(Error(method+' timeout'));},12000);
        pending.set(id,{resolve:x=>{clearTimeout(timer);resolve(x);},reject:x=>{clearTimeout(timer);reject(x);}});
        ws.send(JSON.stringify({id,method,params}));
      });
    }
    const evalJs=async (expression)=>{
      const r=await call('Runtime.evaluate',{expression,returnByValue:true});
      if(r.exceptionDetails) throw Error(JSON.stringify(r.exceptionDetails));
      return r.result.value;
    };
    await call('Network.enable');
    const pageReady=(pos)=>until(()=>evalJs(`location.pathname === '/item/${pos}' && document.readyState==='complete' && !!document.querySelector('#save')`));
    const state=()=>evalJs(`({
      heat: document.querySelector('[name=heat_readability]:checked')?.value ?? null,
      sheet: document.querySelector('[name=sheet_readability]:checked')?.value ?? null,
      disabled:document.querySelector('#save').disabled
    })`);
    const click=(selector)=>evalJs(`document.querySelector(${JSON.stringify(selector)}).click()`);
    const cases=[
      {format:'В', first:['readable','readable'], edit:['sheet','partial'], frame:'partial'},
      {format:'V', first:['readable','unreadable'], edit:['heat','partial'], frame:'partial'},
      {format:'Z', first:['unreadable','partial'], edit:['sheet','unreadable'], frame:'unreadable'},
    ];
    async function open(pos) {
      await call('Page.navigate',{url:url+'/item/'+pos});
      await pageReady(pos);
    }
    async function select(field,value) { await click(`[name=${field}_readability][value=${value}]`); }
    for (const [pos,c] of cases.entries()) {
      await open(pos);
      assert.deepEqual(await state(),{heat:null,sheet:null,disabled:true});
      const before=posts.length;
      await select('heat',c.first[0]);
      assert.deepEqual(await state(),{heat:c.first[0],sheet:null,disabled:true}); assert.equal(posts.length,before);
      await select('sheet',c.first[1]);
      assert.deepEqual(await state(),{heat:c.first[0],sheet:c.first[1],disabled:false}); assert.equal(posts.length,before);
      await click('#save');
      await until(()=>posts.length===before+1);
      const body=new URLSearchParams(posts.at(-1));
      assert.equal(body.get('heat_readability'),c.first[0]); assert.equal(body.get('sheet_readability'),c.first[1]);
      await until(async ()=>(await fs.readFile(csv,'utf8').catch(()=> '')).includes(filenames[pos]+','+c.first.join(',')));
      await open(pos);
      const saved={heat:c.first[0],sheet:c.first[1],disabled:false};
      assert.deepEqual(await state(),saved);
      await select(...c.edit);
      saved[c.edit[0]]=c.edit[1];
      assert.deepEqual(await state(),saved); assert.equal(posts.length,before+1);
      await click('#save');
      await until(()=>posts.length===before+2);
      const edited=new URLSearchParams(posts.at(-1));
      assert.equal(edited.get('heat_readability'),saved.heat); assert.equal(edited.get('sheet_readability'),saved.sheet);
      await until(async ()=>(await fs.readFile(csv,'utf8').catch(()=> '')).includes(filenames[pos]+','+saved.heat+','+saved.sheet+','+c.frame));
      await open(pos);
      assert.deepEqual(await state(),saved);
      console.log(c.format,'save, reopen, edit, reopen: OK');
    }
    console.log('Six POST requests; both values in each. Temporary CSV:',csv);
  } finally { ws?.close(); edge.kill(); server.kill(); server.unref(); }
})().catch(err=>{console.error(err);process.exitCode=1;});
