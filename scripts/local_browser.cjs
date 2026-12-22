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
  const server = spawn(path.resolve('.venv/clean/Scripts/python.exe'), ['-B', '-m','src.app'], {
    windowsHide:true, stdio:['ignore','inherit','inherit'],
    env:{...process.env, PYTHONPATH:process.cwd(), PYTHONIOENCODING:'utf-8'}
  });
  let ws;
  try {
    await waitFor(async () => {
      if (server.exitCode !== null) throw Error('Flask process exited with ' + server.exitCode);
      return fetch('http://127.0.0.1:8000/', {signal:AbortSignal.timeout(1500)}).then(r => r.ok, () => false);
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
    const source = (await fs.readdir('..')).find(name => name.startsWith('Проект '));
    assert(source);
    const cases = [
      {format:'В', photo:'Труба №31854 Плавка №2023-В106305 Лист №192102000.jpg', heat:'2023-В106305', sheet:'192102000'},
      {format:'V', photo:'Труба №37226 Плавка №2023-V31062 Лист №10.jpg', heat:'2023-V31062', sheet:'10'},
      {format:'Z', photo:'Труба №41370 Плавка №2023-Z32230 Лист №10.jpg', heat:'2023-Z32230', sheet:'10'},
    ];
    const records = [];
    for (const reference of cases) {
      const photo = path.resolve('demo',reference.format+'.jpg');
      assert.deepEqual(await fs.readFile(photo),await fs.readFile(path.resolve('..',source,reference.photo)));
      await fs.access(photo);
      const downloadPath = path.join(scratch, reference.format);
      await fs.mkdir(downloadPath);
      await call('Browser.setDownloadBehavior', {behavior:'allow', downloadPath});
      await call('Page.navigate', {url:'http://127.0.0.1:8000/'});
      await waitFor(() => evaluate("location.port === '8000' && document.readyState === 'complete' && document.getElementById('run')?.disabled"), 15000);
      const {root} = await call('DOM.getDocument');
      const {nodeId} = await call('DOM.querySelector', {nodeId:root.nodeId, selector:'#file'});
      await call('DOM.setFileInputFiles', {nodeId, files:[photo]});
      await waitFor(() => evaluate("!document.getElementById('run').disabled"), 5000);
      await evaluate("document.getElementById('run').click()");
      await waitFor(() => evaluate("!document.getElementById('run').disabled"), 180000);
      const screen = await evaluate(`Object.fromEntries(['heat','sheet','result','message','meta','save'].map(id => {
        const node = document.getElementById(id);
        return [id, id === 'save' ? !node.disabled : node.value ?? node.textContent];
      }))`);
      assert(screen.save, screen.message);
      assert.equal(screen.sheet, reference.sheet);
      assert.equal(screen.heat, reference.format==='В' ? reference.heat : reference.heat.slice(5));
      assert(await evaluate("document.getElementById('preview').src.startsWith('data:image')"));
      await evaluate("document.getElementById('boxes').click()");
      assert(await evaluate("document.getElementById('preview').src.startsWith('blob:')"));
      await evaluate("document.getElementById('boxes').click(); document.getElementById('turn').click()");
      await waitFor(() => evaluate("document.getElementById('preview').naturalWidth===720"), 5000);
      assert(await evaluate("document.getElementById('zoom').click(); document.getElementById('preview').classList.contains('large')"));
      const highlighted = await evaluate("document.getElementById('heat').classList.contains('check')");
      const key = reference.format === 'V' ? 'heat' : 'sheet';
      const edit = key === 'heat' ? '2020-'+screen.heat : reference.format === 'В' ? '001000001' : '01';
      await evaluate(`document.getElementById('${key}').value='${edit}'; document.getElementById('${key}').dispatchEvent(new Event('input'))`);
      await evaluate("document.getElementById('save').click()");
      const saved = await waitFor(() => fs.readFile(path.join(downloadPath, 'marking-result.json'), 'utf8').catch(() => ''), 15000);
      const download = JSON.parse(saved);
      assert.equal(download.photo, path.basename(photo));
      assert.equal(download.ocr_text, screen.result);
      assert.deepEqual(download.recognized, {heat:screen.heat, sheet:screen.sheet});
      assert.deepEqual(download.final, {...download.recognized,[key]:edit});
      assert.deepEqual(download.manually_edited, {heat:key==='heat', sheet:key==='sheet'});
      assert.equal(download.needs_review.heat, highlighted);
      assert.equal(highlighted, download.field_confidence.heat < download.thresholds.heat || reference.format!=='В');
      records.push({reference, screen, download});
      console.log(JSON.stringify({reference, screen, downloaded:true}));
    }
    await fs.writeFile('reports/tz1-local-browser.json', JSON.stringify(records, null, 2) + '\n', {encoding:'utf8', flag:'w'});
  } finally {
    ws?.close();
    edge.kill(); server.kill();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
