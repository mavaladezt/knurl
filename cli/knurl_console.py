"""Offline UI for the loopback engine. No model or workspace access from the browser."""

HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Knurl · Offloading console</title>
<style>
/* Shared console chassis */
.chassis{--type:'SFMono-Regular',Consolas,'Liberation Mono',Menlo,monospace;background:#f7f8f9;border:1px solid #dcdfe2;border-radius:8px;overflow:hidden;color:#141618;font:12px/1.5 var(--type);-webkit-font-smoothing:antialiased}
.chassis button{font:600 11px/1.4 var(--type);cursor:pointer;color:inherit}
.k-head,.k-actions,.k-title{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.k-head{background:#141618;color:white;padding:12px 16px;border-bottom:1px solid #34383d;gap:14px}
.k-title{margin:0;font:600 15px/1.4 'Helvetica Neue',Arial,sans-serif;letter-spacing:0}
.k-led,.socket small:before{content:'';display:inline-block;width:7px;height:7px;background:#22c55e;border-radius:50%}
.k-led{animation:signalPulse 2s ease infinite}
@keyframes signalPulse{50%{opacity:.48}}
.k-led.swapping,.socket.hot small:before{background:#ff5014}
.k-mode,.k-actions button{border:1px solid #444a50;border-radius:20px;padding:5px 12px;background:#24282c}
.k-mode{font:bold 10px var(--type);letter-spacing:.06em;color:#d4dbe1}
.k-actions{margin-left:auto}
.k-actions button:hover,.k-actions button:focus-visible{background:#fff;color:#141618}
.k-bank{display:grid;grid-template-columns:1fr 1fr;gap:20px;background:#1c2024;color:#e8edf2;padding:14px 16px}
.sockets,.k-stats,.k-foot{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));align-items:center}
.sockets{gap:8px}
.socket{border:1px solid #3e454c;border-radius:5px;background:#141618;padding:8px 12px;overflow-wrap:anywhere}
.socket small,.k-bank label,.k-foot label{display:block;font:600 10px/1.6 var(--type);letter-spacing:.06em;text-transform:uppercase;color:#aab3bc}
.socket small:before{margin-right:7px;background:#505861}
.socket.warm small:before{background:#22c55e}
.socket.hot{border-color:#ff5014}
.socket b,.k-stats b,.k-foot b{display:block;font:bold 15px/1.6 var(--type)}
.socket:not(.hot,.warm) b{color:#8d969f}
.k-stats>div,.k-foot>div{padding:0 14px;border-left:1px solid #394046}
.k-stats>div:last-child b{color:#34d399}
.k-cols{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}
.k-cols>div{min-width:0;overflow-wrap:anywhere}
.k-cols>div+div{border-left:1px solid #dcdfe2}
.k-cols>div:last-child{background:#16191c;color:#e8edf2;border-color:#16191c}
.k-headings>div{padding:13px 16px;border-bottom:1px solid #dcdfe2;text-transform:uppercase;font:bold 11px var(--type);letter-spacing:.09em}
.k-headings>div:last-child{border-bottom-color:#34393f}
.k-headings i{font-style:normal;color:#7a838c;margin-right:10px}
.k-headings>div:last-child i{color:#aab3bc}
.k-card{background:#fff;border:1px solid #e3e6e9;border-radius:5px;padding:10px 12px}
.k-card.active,.k-card.run{box-shadow:inset 3px 0 #ff5014}
.chassis .pill{display:inline-block;width:fit-content;font:bold 10px/1.6 var(--type);letter-spacing:.05em;padding:1px 7px;border-radius:4px;background:#30373e;color:#e8edf2}
.chassis .PASS{background:#12382f;color:#34d399}
.chassis .REPAIR{background:#40291e;color:#ff7137}
.chassis .ESCALATE,.chassis .FAIL{background:#412429;color:#f87171}
.k-foot{background:#fff;border-top:1px solid #dcdfe2;padding:12px 0}
.k-foot>div{border-color:#e3e6e9}
.k-foot>div:first-child{border:0}
.k-foot label{color:#58616a}
@media(max-width:1050px){
  .k-bank{grid-template-columns:1fr;gap:12px}
  .k-stats>div:first-child{border:0}
}
@media(max-width:680px){
  .k-cols{grid-template-columns:1fr}
  .k-bank{padding:10px}
  .socket{padding:6px}
  .socket b,.k-stats b,.k-foot b{font-size:12px}
  .k-stats,.k-foot{grid-template-columns:1fr 1fr;row-gap:8px}
}
@media(prefers-reduced-motion:reduce){.k-led{animation:none}}
/* End shared console */

*{box-sizing:border-box}
body{background:#f7f7f5;margin:4vw auto;width:min(92%,1340px)}
footer{font:11px/1.6 Menlo,monospace;color:#58616a;margin-top:12px}
#feed{max-height:60vh;overflow:auto}
article>div{padding:6px 12px}
article:first-child>div{padding-top:12px}
article:last-child>div{padding-bottom:12px}
article section{display:grid;gap:4px;height:100%;align-content:start}
article section>b{font-size:14px}
.meta{font-size:11px;color:#606973}
article>div:last-child section{padding:10px 4px;border-bottom:1px solid #34393f}
article>div:last-child .meta,a{color:#adb8c3}
#empty{padding:70px 20px;text-align:center}
#empty b{display:block;margin-bottom:8px}
@media(max-width:680px){
  .k-headings{display:none}
  article>div:before{content:attr(data-title);display:block;text-transform:uppercase;margin:6px 0}
}
</style>
<main class="chassis">
    <div class="k-head">
      <div class="k-title"><i class="k-led" id="cLed"></i>knurl serve · Offloading Console</div>
      <span class="k-mode" id="mode"><span id="service" role="status">Connecting…</span></span>
      <div class="k-actions"><button id="demo" title="Simulate Sample Loop (Local Demo)">Demo</button><button id="pause">Pause</button><button id="clear">Clear</button></div>
    </div>
    <div class="k-bank">
      <div class="sockets" id="slots" aria-label="Isolated KV slots"></div>
      <div class="k-stats">
        <div><label>Offloaded</label><b id="tokens">—</b></div>
        <div><label>Hot-swap</label><b id="times">—</b></div>
        <div><label>Cloud egress</label><b id="egress">0 B</b></div>
        <div><label>Privacy</label><b>SHIELD</b></div>
      </div>
    </div>
    <div class="k-cols k-headings">
      <div><i>01</i>Architect</div>
      <div><i>02</i>Knurl Router</div>
      <div><i>03</i>Local Verifier</div>
    </div>
    <div id="empty"><b>Waiting for the first request</b>Run knurl_check or knurl_repair via MCP or HTTP.</div>
    <div id="feed"></div>
    <div class="k-foot">
      <div><label>Requests offloaded</label><b id="count">0</b></div>
      <div><label>Tokens offloaded</label><b id="rTok">0</b></div>
      <div><label>Median swap</label><b id="median">—</b></div>
      <div><label>Cloud egress</label><b id="bytes">0 bytes</b></div>
    </div>
</main>
<footer><span id="model"></span> · 127.0.0.1 · Latest 50 requests · Local time · Source, prompts and diagnostics stay out of the stream.</footer>
<script>
'use strict';
const $ = id => document.getElementById(id);
const preview = new URLSearchParams(location.search).get('demo') === '1';
function add(parent, tag, text, cls = '') {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  parent.append(node);
  return node;
}
const cards = Array.from({length:4}, (_, i) => {
  const card = add($('slots'), 'div', '', 'socket');
  add(card, 'small', 'Slot ' + i);
  return {card, bit:add(card, 'b', 'idle')};
});
function slot(i, entry) {
  const {card, bit} = cards[i];
  bit.textContent = entry?.bit_id || (entry ? 'idle' : 'off');
  card.title = !entry ? 'Disabled' : entry.in_flight ? 'In flight' : entry.warm ? 'Warm' : 'Idle';
  card.classList.toggle('hot', Boolean(entry?.in_flight));
  card.classList.toggle('warm', Boolean(entry?.warm && !entry.in_flight));
  $('cLed').classList.toggle('swapping', cards.some(c => c.card.classList.contains('hot')));
}
const swaps = [];
function telemetry({base_model, vram, stats, slots}) {
  if (paused) return;
  $('model').textContent = 'Base ' + base_model + '   /   VRAM ' + vram;
  $('tokens').textContent = stats.tokens_offloaded.toLocaleString();
  $('bytes').textContent = stats.egress_bytes + ' bytes';
  $('count').textContent = stats.requests.toLocaleString();
  $('rTok').textContent = $('tokens').textContent;
  $('egress').textContent = stats.egress_bytes + ' B';
  cards.forEach((_, i) => slot(i, slots[i]));
}
const rows = new Map();
const commands = {
  py_compile:'Python compile', py_unit:'pytest', go_unit:'go test', go_package:'go build ./...',
  go_build:'go build', cpp_syntax:'c++ -fsyntax-only', rust_check:'cargo check', rust_unit:'cargo test',
  rust_metadata:'rustc --emit=metadata', ts_project:'tsc --noEmit --project', ts_noemit:'tsc --noEmit',
  java_compile:'javac', kotlin_compile:'kotlinc', zig_ast:'zig ast-check', sql_schema:'SQLite + schema',
  sql_explain:'SQLite EXPLAIN', rattle_build:'Rattle build'
};
function createRow(id) {
  $('empty').hidden = true;
  const row = document.createElement('article');
  row.className = 'k-cols';
  const cells = Array.from(document.querySelectorAll('.k-headings>div'), (heading, i) => {
    const well = add(row, 'div', '');
    well.dataset.title = heading.textContent.replace(/^(\d+)/, '$1 ');
    return add(well, 'section', '', i < 2 ? 'k-card' : '');
  });
  $('feed').prepend(row);
  rows.set(id, {id, row, cells});
  if (rows.size > 50) {
    const oldest = rows.keys().next().value;
    rows.get(oldest).row.remove();
    rows.delete(oldest);
  }
  return rows.get(id);
}
let paused = false;
const backlog = [];
function receive(e) {
  if (paused) {
    if (backlog.length >= 1000) backlog.shift();
    backlog.push(e);
    return;
  }
  if (e.event === 'slot_assigned' && Number.isFinite(e.swap_ms)) {
    swaps.push(e.swap_ms);
    if (swaps.length > 50) swaps.shift();
    const sorted = [...swaps].sort((a,b) => a-b);
    const mid = Math.floor(sorted.length / 2);
    const median = sorted.length % 2 ? sorted[mid] : (sorted[mid-1] + sorted[mid]) / 2;
    $('median').textContent = Number(median.toFixed(2)) + ' ms';
    $('times').textContent = e.swap_ms + ' ms';
  }
  const r = rows.get(e.id) || createRow(e.id);
  r.time ??= new Date(e.timestamp_ms).toLocaleTimeString();
  Object.assign(r, e);
  const [input, route, result] = r.cells;
  for (const cell of r.cells) cell.replaceChildren();
  add(input, 'span', r.time + ' · ' + r.id, 'meta');
  add(input, 'b', r.operation ? 'knurl_' + r.operation : 'Request');
  if (r.path) add(input, 'span', r.path);
  if (r.intent) add(input, 'span', r.intent, 'meta');

  add(route, 'b', r.bit?.toUpperCase() || (r.status ? 'Unassigned' : 'Routing…'));
  if (r.slot_id != null) {
    const hit = r.evicted_bit ? 'LRU evicted ' + r.evicted_bit.toUpperCase() : r.warm ? 'Warm hit' : r.cache_hit ? 'Slot retained' : 'Cold load';
    add(route, 'span', 'Slot ' + r.slot_id + ' · ' + hit);
    if (e.event === 'slot_assigned') {
      slot(r.slot_id, {bit_id:r.bit, in_flight:true});
    }
  }
  const attempt = r.tries ?? r.attempt;
  if (attempt) add(route, 'span', r.status ? 'repair@' + attempt : 'try ' + attempt + '/2');
  if (r.tokens_offloaded != null) add(route, 'span', r.tokens_offloaded.toLocaleString() + ' tokens offloaded', 'meta');

  add(result, 'b', commands[r.check] || r.check || (r.status ? 'No check' : 'Pending'));
  if (r.status) {
    add(result, 'span', r.status, 'pill ' + r.status);
    add(result, 'span', r.wall_ms + ' ms wall' + (r.tokens_offloaded ? ' · ' + r.tokens_offloaded + ' tok local' : ''));
    if (preview) add(result, 'span', r.id, 'meta');
    else {
      const link = add(result, 'a', r.id + ' ↗');
      link.href = '/v1/receipts/' + encodeURIComponent(r.id);
      link.target = '_blank';
      link.rel = 'noopener';
    }
  } else if (r.ok != null) {
    if (!r.ok && r.operation === 'repair') add(result, 'span', 'REPAIR', 'pill REPAIR');
    add(result, 'span', (r.ok ? 'Passed' : 'Failed') + ' · ' + Math.round(r.verify_ms) + ' ms');
  }
  if (r.total != null && r.passed != null) add(result, 'span', r.passed + '/' + r.total + ' tests passed');
  document.querySelector('#feed .active')?.classList.remove('active');
  if (!r.status) (e.event === 'request_received' ? input : route).classList.add('active');
}
let resume;
$('pause').onclick = () => {
  paused = !paused;
  $('pause').textContent = paused ? 'Play' : 'Pause';
  if (!paused) {
    backlog.splice(0).forEach(receive);
    resume();
  }
};
$('clear').onclick = () => {
  rows.clear();
  backlog.length = 0;
  $('feed').replaceChildren();
  $('empty').hidden = false;
};
function live() {
  // Keep the same EventSource so the browser sends Last-Event-ID on reconnect.
  const stream = new EventSource('/v1/events');
  let pending = false, dirty = false;
  function service(label, up = false) {
    $('service').textContent = up ? 'LIVE SSE' : label;
    $('service').classList.toggle('live', up);
  }
  async function refresh() {
    if (pending) { dirty = true; return; }
    pending = true;
    try {
      const response = await fetch('/v1/status');
      if (!response.ok) throw Error();
      telemetry(await response.json());
      if (stream.readyState === EventSource.OPEN) service('Live', true);
    } catch {
      service('Status unavailable');
    } finally {
      pending = false;
      if (dirty) { dirty = false; refresh(); }
    }
  }
  resume = refresh;
  stream.onopen = refresh;
  stream.onerror = () => service('Reconnecting…');
  for (const name of ['request_received','bit_selected','slot_assigned','verifier_result','llm_attempt','receipt_emitted']) {
    stream.addEventListener(name, message => {
      receive(JSON.parse(message.data));
      if (name === 'receipt_emitted') refresh();
    });
  }
  refresh();
  setInterval(refresh, 4000);
}
async function demo() {
  document.body.classList.add('preview');
  $('mode').title = 'SIMULATED PREVIEW';
  $('service').textContent = 'DEMO';
  $('demo').title = 'Return to live console';
  $('demo').textContent = 'Live';
  const stats = {requests:0, slot_assignments:0, tokens_offloaded:0, swap_ms:0, wall_ms:0, egress_bytes:0};
  const slots = Array.from({length:4}, () => ({}));
  const update = () => telemetry({base_model:'Qwen3.5-9B', vram:'16GB', stats, slots});
  resume = update;
  const samples = [
    ['rust','src/lib.rs','cargo check',0,392],
    ['ts','src/index.ts','tsc --strict',1,271],
    ['sql','db/report.sql','SQLite',2,0],
    ['py','app/main.py','pytest',3,486],
    ['ts','src/utils.ts','tsc --strict',1,0],
    ['diff','src/parse.rs','cargo check',0,712]
  ];
  async function wait() {
    do { await new Promise(resolve => setTimeout(resolve, 460)); } while (paused);
  }
  update();
  for (const [bit,path,check,i,tokens] of samples) {
    const send = (event, fields) => receive({id:'sample-0' + (stats.requests + 1), timestamp_ms:Date.now(), event, ...fields});
    const old = slots[i].bit_id;
    const swap = old === bit ? 0 : 8;
    send('request_received', {operation:tokens || old ? 'repair' : 'check'});
    await wait();
    send('bit_selected', {bit,path,check,intent:tokens ? 'Fix failing check' : 'Verify file'});
    slots[i] = {bit_id:bit, in_flight:true};
    send('slot_assigned', {swap_ms:swap, slot_id:i, cache_hit:old === bit, warm:old === bit, evicted_bit:swap && old});
    await wait();
    const tries = !tokens ? 0 : bit === 'diff' ? 2 : 1;
    for (let attempt = 1; attempt <= tries; attempt++) {
      send('verifier_result', {ok:false, verify_ms:125});
      await wait();
      send('llm_attempt', {attempt});
      await wait();
    }
    const wall_ms = 920 + tries * 920;
    send('receipt_emitted', {status:tries === 2 ? 'ESCALATE' : !tokens && old ? 'UNCHANGED' : 'PASS',
      wall_ms, tries, tokens_offloaded:tokens, ...(bit === 'py' ? {passed:12,total:12} : {})});
    slots[i].in_flight = false;
    slots[i].warm = Boolean(tokens || old === bit);
    stats.requests++;
    stats.slot_assignments++;
    stats.tokens_offloaded += tokens;
    stats.swap_ms += swap;
    stats.wall_ms += wall_ms;
    update();
    await wait();
  }
}
$('demo').onclick = () => location.assign(preview ? '/console' : '/console?demo=1');
if (preview) demo();
else live();
</script>
</html>
"""
