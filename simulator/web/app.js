import {LineChart} from './chart.js';
import {initCompare} from './compare.js';

const $ = id => document.getElementById(id);
const make = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const clone = v => structuredClone(v);
const pc = v => Math.round(v * 100) + '%';
export const secs = v => v == null ? '–' : v < 1 ? Math.round(v * 1000) + ' ms' : (v < 10 ? v.toFixed(1) : Math.round(v)) + ' s';
export const ms = v => v == null ? '–' : Math.round(v * 1000) + ' ms';
const num = v => v >= 1000 ? (v / 1000).toFixed(1) + 'k' : v >= 10 || v === 0 ? Math.round(v) : v.toFixed(1);

const meta = await (await fetch('/api/meta')).json();
const strat = Object.fromEntries(meta.strategies.map(s => [s.id, s]));
const KEY = 'pd-simulator-config';
let cfg = clone(meta.default), good, ws, playing = true, room = '';
try { const c = JSON.parse(localStorage.getItem(KEY)); if (c?.nodes && c.workload) cfg = c; } catch { /* private window */ }
good = clone(cfg);

// ---------------------------------------------------------------- connection
const send = m => !room && ws?.readyState === 1 && ws.send(JSON.stringify(m));
let errorTimer;
export function showError(text) {
  $('error').textContent = text; $('error').hidden = false;
  clearTimeout(errorTimer); errorTimer = setTimeout(() => $('error').hidden = true, 8000);
}
function connect() {
  const me = ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/${room || 'live'}`);
  ws.onopen = () => { $('error').hidden = true; clearHistory(); send({type: 'start', config: cfg}); sendRun(); };
  ws.onmessage = e => {
    if (me !== ws) return;
    const m = JSON.parse(e.data);
    if (m.type === 'notes') return showNotes(m);
    if (room && m.type === 'ok') { cfg = m.config; if (m.fresh) clearHistory(); renderControls(); buildCards(); return; }
    if (m.type === 'snap') onSnap(m);
    else if (m.type === 'ok') {
      good = m.config;
      try { localStorage.setItem(KEY, JSON.stringify(good)); } catch { /* not saved */ }
    } else if (m.type === 'error') {
      showError(m.message); if (room) return; cfg = clone(good); renderControls(); buildCards();
      if (!last) send({type: 'start', config: cfg = clone(meta.default)});
    }
  };
  ws.onclose = () => { if (me !== ws) return; showError('Lost the connection to the simulator. Retrying; a new run will start.'); setTimeout(connect, 1500); };
}
const sendRun = () => send({type: 'run', playing, speed: +$('speed').value});
let applyTimer;
const changed = () => { clearTimeout(applyTimer); applyTimer = setTimeout(() => send({type: 'apply', config: cfg}), 150); compare.stale(); };

// ---------------------------------------------------------------- controls
const FIELDS = {
  shape: [['period', 'Cycle (s)', 1], ['burst_x', 'Burst height (×)', 1], ['burst_share', 'Burst share (%)', 100]],
  sizes: [['prompt', 'Prompt tokens', 1], ['prompt_cv', 'Prompt spread (%)', 100], ['output', 'Answer tokens', 1],
    ['output_cv', 'Answer spread (%)', 100], ['shared', 'Shared prefix (%)', 100], ['groups', 'Prefix groups', 1]],
  targets: [['ttft', 'First token (s)', 1], ['tpot', 'Per token (ms)', 1000]],
  system: [['network_gbps', 'Network (Gb/s)', 1], ['scrape_ms', 'Stats every (ms)', 1], ['queue_limit', 'Router queue limit', 1], ['seed', 'Random seed', 1]],
};
const home = box => box === 'targets' ? cfg.slo : box === 'system' ? cfg : cfg.workload;
for (const box in FIELDS) for (const [key, label, k] of FIELDS[box]) {
  const input = make('input', {type: 'number', id: `f-${key}`, step: 'any', min: 0});
  input.onchange = () => { if (input.value === '') return renderControls(); home(box)[key] = +input.value / k; if (box === 'sizes') renderControls(); changed(); };
  $(box).append(make('label', {htmlFor: input.id, textContent: label, id: `l-${key}`}), input);
}
const family = {pd: 'Prefill/decode split', flat: 'No split: every node does both'};
for (const f in family) $('strategy').append(make('optgroup', {label: family[f]}, ...meta.strategies.filter(s => s.family === f).map(s => new Option(s.label, s.id))));
$('preset').append(...Object.keys(meta.presets).map(n => new Option(n)), new Option('Custom', ''));
$('model').append(...meta.models.map(n => new Option(n)));
const presetOf = () => Object.keys(meta.presets).find(n => Object.entries(meta.presets[n]).every(([k, v]) => cfg.workload[k] === v)) ?? '';

$('strategy').onchange = e => { cfg.strategy = e.target.value; renderControls(); changed(); };
$('preset').onchange = e => { Object.assign(cfg.workload, meta.presets[e.target.value]); renderControls(); changed(); };
$('model').onchange = e => { cfg.model = e.target.value; changed(); };
for (const k of ['arrivals', 'pattern']) $(k).onchange = e => { cfg.workload[k] = e.target.value; renderControls(); changed(); };
// slider is a cubic curve, so small loads are easy to set and large ones reachable
const SPAN = {rate: 300, users: 5000};
for (const k of ['rate', 'users']) {
  $(k).onchange = () => { if ($(k).value === '') return renderControls(); cfg.workload[k] = +$(k).value; renderControls(); changed(); };
  $(k + '-slide').oninput = e => {
    const v = SPAN[k] * (e.target.value / 1000) ** 3;
    cfg.workload[k] = k === 'users' ? Math.round(v) : +v.toPrecision(2);
    $(k).value = cfg.workload[k]; changed();
  };
}
document.querySelectorAll('[data-burst]').forEach(b => b.onclick = () => send({type: 'burst', n: +b.dataset.burst}));
$('defaults').onclick = () => { cfg = clone(meta.default); renderControls(); buildCards(); changed(); };

function renderControls() {
  const w = cfg.workload;
  $('strategy').value = cfg.strategy; $('about').textContent = strat[cfg.strategy].about + '.';
  $('preset').value = presetOf(); $('model').value = cfg.model;
  for (const k of ['arrivals', 'pattern']) $(k).value = w[k];
  for (const k of ['rate', 'users']) { $(k).value = w[k]; $(k + '-slide').value = 1000 * Math.min(1, w[k] / SPAN[k]) ** (1 / 3); }
  $('row-rate').hidden = w.arrivals !== 'open'; $('row-users').hidden = w.arrivals !== 'closed';
  for (const box in FIELDS) for (const [key, , k] of FIELDS[box]) $(`f-${key}`).value = +(home(box)[key] * k).toPrecision(6);
  for (const key of ['period', 'burst_x', 'burst_share']) {
    const hide = w.pattern === 'steady' || (key !== 'period' && w.pattern !== 'bursts');
    $(`f-${key}`).hidden = $(`l-${key}`).hidden = hide;
  }
  $('router-name').textContent = strat[cfg.strategy].label;
}

// ---------------------------------------------------------------- nodes
const KINDS = [['prefilling', 'Prefilling', '--s2'], ['split', 'Decoding a split request', '--s1'], ['whole', 'Whole request', '--s3'], ['incoming', 'Receiving KV', '--s4']];
$('key').append(...KINDS.map(([, name, c]) => { const d = make('i', {className: 'dot'}); d.style.background = `var(${c})`; return make('span', {}, d, name); }),
  make('span', {textContent: 'Busy = share of time running a step, not how full each step is.'}));
let cards = {};
function newNode(role) {
  const letter = role === 'prefill' ? 'P' : 'D', same = cfg.nodes.filter(n => n.role === role);
  let i = 1; while (cfg.nodes.some(n => n.id === letter + i)) i++;
  return {...(same.at(-1) ?? cfg.nodes[0]), id: letter + i, role};
}
document.querySelectorAll('[data-add]').forEach(b => b.onclick = () => {
  if (cfg.nodes.length >= 64) return showError('64 nodes is the limit.');
  cfg.nodes.push(newNode(b.dataset.add)); buildCards(); changed();
});
function buildCards() {
  cards = {};
  for (const role of ['prefill', 'decode']) {
    const mine = cfg.nodes.filter(n => n.role === role);
    $('count-' + role).textContent = mine.length;
    $('pool-' + role).replaceChildren(...mine.map(card));
    if (!mine.length) $('pool-' + role).append(make('p', {className: 'soft', textContent: 'None. PD routing needs at least one.'}));
  }
}
function card(n) {
  const c = {}, meter = (name) => {
    const bar = make('div', {className: 'bar'}), val = make('span');
    return [make('div', {className: 'meter'}, make('span', {textContent: name}), bar, val), bar, val];
  };
  let busy, slots, kv;
  [busy, c.busyBar, c.busy] = meter('Busy'); [slots, c.slotBar, c.slots] = meter('Active'); [kv, c.kvBar, c.kv] = meter('KV');
  c.state = make('span', {className: 'soft'}); c.say = make('div', {className: 'say'});
  c.kill = make('button', {textContent: 'Crash', onclick: () => send({type: c.dead ? 'restore' : 'kill', id: n.id})});
  c.drain = make('button', {textContent: 'Drain', onclick: () => send({type: 'drain', id: n.id, on: !c.draining})});
  const remove = make('button', {textContent: 'Remove', onclick: () => {
    if (cfg.nodes.length === 1) return showError('Keep at least one node.');
    cfg.nodes = cfg.nodes.filter(x => x.id !== n.id); buildCards(); changed();
  }});
  const grid = make('div', {className: 'grid'});
  const gpu = make('select', {ariaLabel: 'GPU'}, ...meta.gpus.map(g => new Option(g))); gpu.value = n.gpu;
  gpu.onchange = () => edit('gpu', gpu.value);
  const edit = (k, v) => { cfg.nodes.find(x => x.id === n.id)[k] = v; title.textContent = `${cfg.nodes.find(x => x.id === n.id).count} × ${gpu.value}`; changed(); };
  grid.append(make('span', {textContent: 'GPU'}), gpu);
  for (const [k, label] of [['count', 'GPUs in node'], ['max_seqs', 'Max sequences'], ['max_batch', 'Tokens per step']]) {
    const i = make('input', {type: 'number', min: 1, value: n[k], ariaLabel: label}); i.onchange = () => i.value ? edit(k, +i.value) : i.value = n[k];
    grid.append(make('span', {textContent: label}), i);
  }
  const title = make('div', {textContent: `${n.count} × ${n.gpu}`});
  c.root = make('div', {className: 'card'}, make('div', {className: 'top'}, make('b', {textContent: n.id}), c.state), title,
    busy, slots, kv, c.say, make('details', {}, make('summary', {textContent: 'Hardware and limits'}), grid, make('p', {className: 'soft', textContent: 'Changing these restarts the node.'})),
    make('div', {className: 'acts'}, c.kill, c.drain, remove));
  cards[n.id] = c;
  return c.root;
}
const fill = (bar, parts) => {
  while (bar.children.length < parts.length) bar.append(make('i'));
  parts.forEach(([share, color], i) => { bar.children[i].style.cssText = `width:${Math.min(100, share * 100)}%;background:var(${color})`; });
};
function updateCard(n, share) {
  const c = cards[n.id];
  if (!c) return;
  c.dead = !n.alive; c.draining = n.draining;
  c.root.classList.toggle('dead', c.dead);
  c.state.textContent = c.dead ? 'Down' : n.draining ? 'Draining' : n.waiting ? `${n.waiting} waiting` : n.decoding + n.prefilling + n.incoming ? 'Working' : 'Idle';
  c.kill.textContent = c.dead ? 'Restore' : 'Crash'; c.drain.textContent = n.draining ? 'Resume' : 'Drain'; c.drain.disabled = c.dead;
  fill(c.busyBar, [[share, '--soft']]); c.busy.textContent = pc(share);
  const active = n.prefilling + n.decoding + n.incoming, wholeDec = Math.max(0, Math.min(n.decoding, n.whole));
  fill(c.slotBar, [[n.prefilling, '--s2'], [n.decoding - wholeDec, '--s1'], [wholeDec, '--s3'], [n.incoming, '--s4']].map(([v, k]) => [v / n.max_seqs, k]));
  c.slots.textContent = active;
  fill(c.kvBar, [[Math.max(0, n.kv - n.held), '--soft'], [n.held, '--s4']]); c.kv.textContent = pc(n.kv);
  const say = [];
  if (n.decoding) say.push(`${Math.round(n.step_ms)} ms per step`);
  if (n.held > .005) say.push(`${pc(n.held)} KV waiting for pickup`);
  if (n.preempted) say.push(`${n.preempted} preemptions`);
  c.say.textContent = say.join(', ');
}

// ---------------------------------------------------------------- live numbers
const T = v => `${Math.floor(v / 60)}:${String(Math.floor(v % 60)).padStart(2, '0')}`;
const line = (id, title, fmt, extra) => new LineChart($(id), {title, fmt, x: T, ...extra});
const charts = {
  ttft: line('c-ttft', 'Time to first token', secs), tpot: line('c-tpot', 'Time per output token', ms),
  rps: line('c-rps', 'Requests per second', num), busy: line('c-busy', 'Average node busy time', pc, {max: 1}),
};
let hist = [], last = null, frames = [];
function clearHistory() { hist = []; frames = []; last = null; }
function onSnap(s) {
  if (last && s.t < last.t) clearHistory();
  frames.push(s); while (frames.length > 2 && frames[1].t < s.t - 10) frames.shift();
  // busy share over about the last 2 simulated seconds
  const past = [...frames].reverse().find(f => f.t <= s.t - 2) ?? frames[0], dt = s.t - past.t;
  const old = Object.fromEntries(past.nodes.map(n => [n.id, n.busy]));
  const share = {};
  for (const n of s.nodes) share[n.id] = n.alive && dt > 0 && n.id in old ? Math.max(0, Math.min(1, (n.busy - old[n.id]) / dt)) : 0;
  s.nodes.forEach(n => updateCard(n, share[n.id]));
  const avg = role => { const m = s.nodes.filter(n => n.role === role); return m.length ? m.reduce((a, n) => a + share[n.id], 0) / m.length : null; };
  if (!last || s.t - (hist.at(-1)?.t ?? -9) >= .5) {
    hist.push({t: s.t, ttft50: s.ttft50, ttft95: s.ttft95, tpot50: s.tpot50, tpot95: s.tpot95, rate: s.rate, rps: s.rps, good: s.good_rps, p: avg('prefill'), d: avg('decode')});
    if (hist.length > 360) hist.shift();
    if (!$('live').hidden) drawLive(s.slo);
  }
  last = s;
  if ($('live').hidden) return;
  if (room) $('lab-time').textContent = `Simulated time ${T(s.t)}, ${Math.round(s.real_speed)}× speed`;
  $('time').textContent = `${T(s.t)}${s.playing && s.real_speed < .8 * $('speed').value ? ` (running at ${s.real_speed.toFixed(1)}×)` : ''}`;
  const kpi = [
    [s.attain == null ? '–' : pc(s.attain), 'within both targets', s.attain != null && s.attain < .9], [secs(s.ttft95), 'first token, p95', s.ttft95 > s.slo.ttft],
    [ms(s.tpot95), 'per output token, p95', s.tpot95 > s.slo.tpot], [num(s.good_rps), 'good requests/s'], [num(s.tokens), 'output tokens/s'],
    [num(s.active), 'requests in the system'], [pc(s.wasted), 'capacity idle while work waited'], [num(s.counts.failed ?? 0), 'failed so far', s.counts.failed > 0]];
  $('kpis').replaceChildren(...kpi.map(([v, name, miss]) => make('div', {className: miss ? 'miss' : ''}, make('b', {textContent: v}), name)));
  $('queue').replaceChildren(make('b', {textContent: s.queue}), 'held in the router queue');
  const base = frames[0].routes, rows = Object.entries(s.routes).map(([k, v]) => [k, v - (base[k] ?? 0)]).filter(r => r[1] > 0).sort((a, b) => b[1] - a[1]);
  const total = rows.reduce((a, r) => a + r[1], 0), names = {split: 'P, then D', normal: 'One node, no split', 'whole on P': 'Whole on P', 'whole on D': 'Whole on D'};
  $('routes').replaceChildren(...rows.map(([k, v]) => {
    const bar = make('div', {className: 'bar'}); fill(bar, [[v / total, k === 'split' ? '--s1' : '--s3']]);
    return make('div', {className: 'route'}, make('div', {}, make('span', {textContent: names[k] ?? k}), make('span', {textContent: pc(v / total)})), bar);
  }));
  if (!rows.length) $('routes').textContent = 'Nothing finished yet.';
  drawLog(s);
}
function drawLive(slo) {
  const xs = hist.map(h => h.t), v = k => hist.map(h => h[k]);
  charts.ttft.set(xs, [{name: 'p50', color: 'var(--s1)', values: v('ttft50')}, {name: 'p95', color: 'var(--s2)', values: v('ttft95')}], slo.ttft);
  charts.tpot.set(xs, [{name: 'p50', color: 'var(--s1)', values: v('tpot50')}, {name: 'p95', color: 'var(--s2)', values: v('tpot95')}], slo.tpot);
  const load = cfg.workload.arrivals === 'open' ? [{name: 'Arriving', color: 'var(--s3)', values: v('rate')}] : [];
  charts.rps.set(xs, [{name: 'Finished', color: 'var(--s1)', values: v('rps')}, {name: 'Within targets', color: 'var(--s2)', values: v('good')}, ...load]);
  charts.busy.set(xs, [{name: 'Decode nodes', color: 'var(--s1)', values: v('d')}, {name: 'Prefill nodes', color: 'var(--s2)', values: v('p')}]);
}
function drawLog(s) {
  const head = [['Time', 'l'], ['Prompt'], ['Answer'], ['Route', 'l'], ['First token'], ['Per token'], ['Reason for the route', 'l']];
  const rows = [...s.log].reverse().map(([t, , p, o, route, via, node, ttft, tpot, , why]) => make('tr', {},
    make('td', {className: 'l', textContent: T(t)}), make('td', {textContent: p}), make('td', {textContent: o}),
    make('td', {className: 'l', textContent: route === 'split' ? `${via} → ${node}` : node ? `${node} (${route})` : route}),
    make('td', {textContent: secs(ttft), className: ttft > s.slo.ttft ? 'late' : ''}), make('td', {textContent: tpot == null ? '–' : Math.round(tpot) + ' ms', className: tpot > s.slo.tpot * 1000 ? 'late' : ''}),
    make('td', {className: 'l', textContent: why})));
  $('log').replaceChildren(make('thead', {}, make('tr', {}, ...head.map(([h, c]) => make('th', {textContent: h, className: c ?? ''})))), make('tbody', {}, ...rows));
}

// ---------------------------------------------------------------- top bar
$('play').onclick = () => { playing = !playing; $('play').textContent = playing ? 'Pause' : 'Play'; sendRun(); };
$('speed').onchange = sendRun;
$('restart').onclick = () => { clearHistory(); send({type: 'start', config: cfg}); };
function show(tab) {
  for (const t of ['live', 'compare']) { $(t).hidden = t !== tab; $('tab-' + t).setAttribute('aria-selected', t === tab); }
  $('clock').hidden = tab !== 'live';
}
const labNotes = [];
function showNotes(m) {
  if (m.all) labNotes.length = 0;
  labNotes.push(...m.notes);
  $('notes').replaceChildren(...labNotes.map(n => {
    const box = make('div', {className: 'note'}, make('b', {textContent: n.title}), make('time', {textContent: new Date(n.at * 1000).toLocaleTimeString()}), make('p', {textContent: n.text}));
    if (n.table) {
      const best = r => { const v = r.slice(1).map(Number); return Math.max(...v.filter(x => !Number.isNaN(x))); };
      box.append(make('div', {className: 'scroll'}, make('table', {}, make('tr', {}, ...n.table.head.map((h, i) => make('th', {textContent: h, className: i ? '' : 'l'}))),
        ...n.table.rows.map(r => make('tr', {}, ...r.map((v, i) => make('td', {textContent: v, className: !i ? 'l' : n.table.bold !== false && +v === best(r) ? 'top1' : ''})))))));
    }
    return box;
  }).reverse());
}
let mine = null;
function enter(next) {
  if (next === room && ws) return;
  if (next) mine = clone(cfg); else if (mine) cfg = mine;
  room = next; $('notebook').hidden = !room; $('controls').inert = $('cluster').inert = !!room;
  const old = ws; ws = null; if (old) old.close();
  renderControls(); buildCards(); connect();
}
$('tab-live').onclick = () => { location.hash = 'live'; };
$('tab-compare').onclick = () => { location.hash = 'compare'; };
$('tab-lab').onclick = () => { location.hash = 'lab'; };
const byHash = () => {
  const h = location.hash;
  show(h === '#compare' ? 'compare' : 'live');
  $('tab-live').setAttribute('aria-selected', h !== '#compare' && h !== '#lab'); $('tab-lab').setAttribute('aria-selected', h === '#lab');
  $('clock').hidden = h === '#lab' || h === '#compare';
  enter(h === '#lab' ? 'lab' : '');
};
addEventListener('hashchange', byHash);

const compare = initCompare({meta, strat, getConfig: () => clone(cfg), make, showError, secs, ms, pc});
byHash();
