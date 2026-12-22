const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
async function waitFor(probe, timeout = 120000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    const value = await probe();
    if (value) return value;
    await pause(250);
  }
  throw Error('Timed out waiting for browser state');
}
(async () => {
  const scratch = await fs.mkdtemp(path.resolve('.venv/browser-check-'));
  const edge = spawn(require('node:path').join(process.env['ProgramFiles(x86)'] || process.env.ProgramFiles, 'Microsoft/Edge/Application/msedge.exe'), [
    '--headless=new', '--disable-gpu', '--no-first-run', '--disable-background-networking',
    '--disable-sync', '--remote-debugging-port=0', '--user-data-dir=' + scratch, 'about:blank'
  ], {windowsHide:true, stdio:'ignore'});
  const server = spawn(path.resolve('.venv/clean/Scripts/python.exe'), ['-B', 'scripts/readability_tool.py','--tz1','--port','18570','--note','smoke','--csv',path.join(scratch,'check.csv')], {
    windowsHide:true, stdio:['ignore','inherit','inherit'],
    env:{...process.env, PYTHONPATH:process.cwd(), PYTHONIOENCODING:'utf-8'}
  });
  let ws;
  try {
    await waitFor(async () => {
      if (server.exitCode !== null) throw Error('Flask process exited with ' + server.exitCode);
      return fetch('http://127.0.0.1:18570/', {signal:AbortSignal.timeout(1500)}).then(r => r.ok, () => false);
    }, 120000);
    const port = await waitFor(async () => {
      const file = await fs.readFile(path.join(scratch, 'DevToolsActivePort'), 'utf8').catch(() => '');
      return file.split(/\r?\n/)[0];
    }, 25000);
    const targets = await (await fetch('http://127.0.0.1:' + port + '/json/list')).json();
    ws = new WebSocket(targets.find(x => x.type === 'page').webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      ws.addEventListener('open', resolve, {once:true});
      ws.addEventListener('error', reject, {once:true});
    });
    let sequence = 0;
    const pending = new Map();
    ws.addEventListener('message', ({data}) => {
      const message = JSON.parse(data);
      const waiter = pending.get(message.id);
      if (!waiter) return;
      pending.delete(message.id);
      if (message.error) waiter.reject(Error(JSON.stringify(message.error)));
      else waiter.resolve(message.result);
    });
    const call = (method, params = {}) => new Promise((resolve, reject) => {
      const id = ++sequence;
      pending.set(id, {resolve, reject});
      ws.send(JSON.stringify({id, method, params}));
    });
    const evaluate = async expression => {
      const result = await call('Runtime.evaluate', {expression, returnByValue:true});
      if (result.exceptionDetails) throw Error(JSON.stringify(result.exceptionDetails));
      return result.result.value;
    };
    const goto = async () => {
      await call('Page.navigate', {url:'http://127.0.0.1:18570/'});
      await waitFor(() => evaluate("location.port === '18570' && document.readyState==='complete' && document.querySelector('.viewer img')?.naturalWidth>0"));
    };
    await goto();
    assert(await evaluate("document.getElementById('save').disabled"));
    assert(await evaluate("!document.body.innerText.includes('Плавка №')"));
    await evaluate("document.querySelector('.viewer img').click()");
    assert(await evaluate("document.querySelector('.viewer img').classList.contains('large')"));
    await evaluate("document.querySelector('a[href*=\"rot=90\"][href*=item]').click()");
    await waitFor(() => evaluate("location.search.includes('rot=90') && document.querySelector('.viewer img')?.naturalWidth===720"),10000);
    await evaluate("document.dispatchEvent(new KeyboardEvent('keydown',{key:'2'}))");
    assert(await evaluate("document.getElementById('save').disabled"));
    await evaluate("document.dispatchEvent(new KeyboardEvent('keydown',{key:'4'}))");
    assert(await evaluate("!document.getElementById('save').disabled"));
    await evaluate("document.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter'}))");
    await waitFor(() => evaluate("location.pathname==='/item/1' && document.readyState==='complete'"),10000);
    const marks = await fs.readFile(path.join(scratch,'check.csv'),'utf8');
    assert(marks.includes('partial,readable,partial,smoke'));
    await goto();
    assert(await evaluate("location.pathname==='/item/1'"));
    console.log("Expert viewer: load, zoom, rotate, keyboard, separate marks and resume passed.");
  } finally {
    ws?.close();
    edge.kill(); server.kill();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
