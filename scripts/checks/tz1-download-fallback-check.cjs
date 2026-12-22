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
  const server = spawn(path.resolve('.venv/ocr/Scripts/python.exe'), ['-B', 'scripts/checks/tz1-download-fallback-server.py'], {
    windowsHide:true, stdio:['ignore','inherit','inherit'],
    env:{...process.env, PYTHONPATH:process.cwd(), PYTHONIOENCODING:'utf-8', PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:'True'}
  });
  let ws;
  try {
    await waitFor(async () => {
      if (server.exitCode !== null) throw Error('Flask process exited with ' + server.exitCode);
      return fetch('http://127.0.0.1:18579/', {signal:AbortSignal.timeout(1500)}).then(r => r.ok, () => false);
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
      const timer = setTimeout(() => { pending.delete(id); reject(Error("CDP timeout: " + method)); }, 15000); pending.set(id, {resolve: value => {clearTimeout(timer); resolve(value);}, reject: error => {clearTimeout(timer); reject(error);}});
      ws.send(JSON.stringify({id, method, params}));
    });
    const evaluate = async expression => {
      const result = await call('Runtime.evaluate', {expression, returnByValue:true});
      if (result.exceptionDetails) throw Error(JSON.stringify(result.exceptionDetails));
      return result.result.value;
    };
    const source = (await fs.readdir('..')).find(name => name.startsWith('Проект '));
    assert(source);
    const cases = [
      {format:'Z', photo:'Труба №19980 Плавка №2023-Z30672 Лист №2.jpg', heat:'2023-Z30672', sheet:'2'},
    ];
    const records = [];
    for (const reference of cases) {
      const photo = path.resolve('..', source, reference.photo);
      await fs.access(photo);
      const downloadPath = path.join(scratch, reference.format);
      await fs.mkdir(downloadPath);
      await call('Browser.setDownloadBehavior', {behavior:'allow', downloadPath});
      await call('Page.navigate', {url:'http://127.0.0.1:18579/'});
      await waitFor(() => evaluate("location.port === '18579' && document.readyState === 'complete' && document.getElementById('run')?.disabled"), 15000);
      const {root} = await call('DOM.getDocument');
      const {nodeId} = await call('DOM.querySelector', {nodeId:root.nodeId, selector:'#file'});
      await call('DOM.setFileInputFiles', {nodeId, files:[photo]});
      await waitFor(() => evaluate("!document.getElementById('run').disabled"), 5000);
      await evaluate("document.getElementById('run').click()"); console.log("Clicked recognize");
      await waitFor(() => evaluate("!document.getElementById('run').disabled"), 180000);
      const screen = await evaluate(`Object.fromEntries(['heat','sheet','result','message','meta','save'].map(id => {
        const node = document.getElementById(id);
        return [id, id === 'save' ? !node.disabled : node.value ?? node.textContent];
      }))`);
      console.log("Screen", screen); assert(screen.save, screen.message);
      await evaluate("document.getElementById('save').click()"); console.log("Clicked download");
      const saved = await waitFor(() => fs.readFile(path.join(downloadPath, 'marking-result.json'), 'utf8').catch(() => ''), 15000);
      const download = JSON.parse(saved);
      assert.equal(download.photo, reference.photo);
      assert.equal(download.ocr_text, screen.result);
      assert.deepEqual(download.recognized, {heat:screen.heat, sheet:screen.sheet});
      assert.deepEqual(download.final, download.recognized);
      assert.deepEqual(download.manually_edited, {heat:false, sheet:false});
      assert.equal(await evaluate("document.getElementById('export-json').value"), saved);
      assert.equal(await evaluate("document.getElementById('message').textContent"), screen.message);
      await evaluate("document.getElementById('sheet').value = '002'; document.getElementById('sheet').dispatchEvent(new Event('input'))");
      assert.equal(await evaluate("document.getElementById('export-result').hidden"), true);
      await evaluate("document.getElementById('download').click = () => { throw Error('download blocked in test'); }; document.getElementById('save').click()");
      await waitFor(() => evaluate("document.getElementById('export-error').textContent.includes('скопируйте JSON')"), 10000);
      const fallback = JSON.parse(await evaluate("document.getElementById('export-json').value"));
      assert.deepEqual(fallback.recognized, {heat:'', sheet:''});
      assert.deepEqual(fallback.final, {heat:'', sheet:'002'});
      assert.deepEqual(fallback.manually_edited, {heat:false, sheet:true});
      assert.equal(await evaluate("document.getElementById('message').textContent"), screen.message);
      console.log("Normal download passed; copyable JSON preserved when automatic download throws");
      records.push({reference, screen, download});
      console.log(JSON.stringify({reference, screen, downloaded:true}));
    }
    await fs.writeFile(path.join(scratch, 'download-check.json'), JSON.stringify(records, null, 2) + '\n', {encoding:'utf8', flag:'wx'});
  } finally {
    ws?.close();
    edge.kill(); server.kill(); server.unref();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
