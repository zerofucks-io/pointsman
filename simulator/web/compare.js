import {LineChart} from './chart.js';

const $ = id => document.getElementById(id);
const MAX = 6;   // as many colours as stay easy to tell apart

export function initCompare({meta, strat, getConfig, make, showError, secs, ms, pc}) {
  const slot = {};              // mechanism -> colour number, kept while it stays selected
  let rows = [], job = null, used = null, picked = false;
  const take = id => { for (let i = 1; i <= MAX; i++) if (!Object.values(slot).includes(i)) { slot[id] = i; return; } };
  ['pointsman', 'pd_dynamo', 'flat_kv_aware', 'pd_kv_aware', 'flat_pointsman'].forEach(take);
  const boxes = meta.strategies.map(s => {
    const box = make('input', {type: 'checkbox', value: s.id, checked: s.id in slot});
    box.onchange = () => {
      if (!box.checked) delete slot[s.id];
      else if (Object.keys(slot).length >= MAX) { box.checked = false; showError(`Compare up to ${MAX} at a time.`); }
      else take(s.id);
    };
    return make('label', {title: s.about}, box, s.label);
  });
  $('picks').append(...boxes);

  const post = async (url, body) => {
    const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const data = await r.json();
    if (!r.ok) throw new Error(data.error);
    return data;
  };
  async function suggest() {
    $('suggest').disabled = true; $('progress').textContent = 'Finding where this cluster fills up';
    try { $('levels').value = (await post('/api/suggest', {config: getConfig()})).levels.join(', '); }
    finally { $('suggest').disabled = false; $('progress').textContent = ''; }
  }
  $('suggest').onclick = () => suggest().catch(e => showError(e.message));

  const fmtLoad = v => used?.closed ? `${v}` : `${v}/s`;
  const chart = (id, title, fmt, extra) => new LineChart($(id), {title, fmt, x: v => fmtLoad(v), dots: true, ...extra});
  const n1 = v => v == null ? '–' : v >= 100 ? Math.round(v) : +v.toFixed(1);
  const charts = {
    goodput: chart('r-good', 'Good requests per second, by load', n1), attain: chart('r-attain', 'Share within both targets, by load', pc, {max: 1}),
    ttft95: chart('r-ttft', 'Time to first token p95, by load (cut off at 4× target)', secs, {cap: 4}), tpot95: chart('r-tpot', 'Time per token p95, by load (cut off at 4× target)', ms, {cap: 4}),
  };

  $('go').onclick = async () => {
    try {
      if (!$('levels').value.trim()) await suggest();
      const rates = $('levels').value.split(/[\s,;]+/).filter(Boolean).map(Number);
      if (rates.some(Number.isNaN)) throw new Error('Load levels must be numbers separated by commas.');
      const config = getConfig(), names = Object.keys(slot);
      const {id} = await post('/api/compare', {config, strategies: names, rates, seconds: +$('seconds').value, repeats: +$('repeats').value});
      job = id; rows = []; picked = false;
      used = {names, colors: {...slot}, slo: config.slo, closed: config.workload.arrivals === 'closed'};
      $('go').disabled = true; $('stop').hidden = false; $('stale').hidden = true; $('results').hidden = true;
      poll(id);
    } catch (e) { showError(e.message); }
  };
  $('stop').onclick = () => { if (job) fetch(`/api/compare/${job}`, {method: 'DELETE'}).catch(() => {}); };

  async function poll(id) {
    let s;
    try {
      const r = await fetch(`/api/compare/${id}`); s = await r.json();
      if (!r.ok) throw new Error(s.error);
    } catch (e) { showError(e.message); s = {rows, cancelled: true, done: 0, total: 0, errors: []}; }
    if (id !== job) return;
    rows = s.rows;
    const over = s.cancelled || s.done === s.total;
    $('progress').textContent = over ? (s.cancelled ? 'Stopped' : '') : `${s.done} of ${s.total} runs`;
    if (rows.length) render(over && !s.cancelled);
    if (!over) return setTimeout(poll, 400, id);
    $('go').disabled = false; $('stop').hidden = true;
    if (s.errors.length) showError(s.errors.join(' '));
  }

  const cell = (name, rate) => rows.find(r => r.strategy === name && r.rate === rate);
  function render(final) {
    $('results').hidden = false;
    const rates = [...new Set(rows.map(r => r.rate))].sort((a, b) => a - b);
    for (const k in charts) {
      const target = k === 'ttft95' ? used.slo.ttft : k === 'tpot95' ? used.slo.tpot : null;
      charts[k].set(rates, used.names.map(n => ({name: strat[n].label, color: `var(--s${used.colors[n]})`, values: rates.map(r => cell(n, r)?.[k] ?? null)})), target);
    }
    $('verdict').textContent = final ? verdict(rates) : 'Running. Results appear as they finish.';
    const keep = $('at').value;
    $('at').replaceChildren(...rates.map(r => new Option(fmtLoad(r), r)));
    $('at').value = picked && rates.includes(+keep) ? keep : bestRate(rates);
    table();
  }
  // the load where the choice of router matters most
  const bestRate = rates => rates.map(r => { const g = rows.filter(x => x.rate === r).map(x => x.goodput); return [Math.max(...g) - Math.min(...g), r]; }).sort((a, b) => b[0] - a[0])[0][1];

  function verdict(rates) {
    // peak goodput over the tested levels, with the range seen across repeats
    const peak = used.names.map(n => {
      const mine = rates.map(r => cell(n, r)).filter(Boolean);
      return mine.length ? {n, ...mine.reduce((a, b) => b.goodput > a.goodput ? b : a)} : null;
    }).filter(Boolean).sort((a, b) => b.goodput - a.goodput);
    if (peak.length < 2) return `${strat[peak[0].n].label} peaks at ${n1(peak[0].goodput)} good requests per second.`;
    const [a, b] = peak, label = p => strat[p.n].label;
    const near = p => p.goodput_max >= a.goodput_min || p.goodput > .97 * a.goodput;
    const tied = peak.slice(1).filter(near);
    let text = tied.length
      ? `${[a, ...tied].map(label).join(', ')} are too close to separate, at about ${n1(a.goodput)} good requests per second at best.`
      : `${label(a)} peaks highest: ${n1(a.goodput)} good requests per second, ${Math.round((a.goodput / Math.max(b.goodput, 1e-9) - 1) * 100)}% more than ${label(b)}.`;
    const pd = peak.find(p => strat[p.n].family === 'pd'), flat = peak.find(p => strat[p.n].family === 'flat');
    if (pd && flat) {
      const [hi, lo] = pd.goodput >= flat.goodput ? [pd, flat] : [flat, pd], gap = Math.round((hi.goodput / Math.max(lo.goodput, 1e-9) - 1) * 100);
      text += lo.goodput_max >= hi.goodput_min || gap < 3 ? ' Splitting prefill and decode brings no clear gain here over nodes that do both.'
        : hi === pd ? ` The best split setup beats the best no-split setup by ${gap}%.` : ` Not splitting wins here: the best no-split setup is ${gap}% ahead of the best split one.`;
    } else if (!flat) text += ' Add a “Normal vLLM” option to see whether splitting is worth it at all.';
    return text;
  }

  const COLS = [['Good req/s', r => n1(r.goodput)], ['Repeats, low to high', r => `${n1(r.goodput_min)} to ${n1(r.goodput_max)}`], ['Within targets', r => r.attain == null ? '–' : pc(r.attain)],
    ['First token p50', r => secs(r.ttft50)], ['p95', r => secs(r.ttft95)], ['Per token p50', r => ms(r.tpot50)], ['p95', r => ms(r.tpot95)],
    ['Long prompts within', r => r.attain_long_prompt == null ? '–' : pc(r.attain_long_prompt)], ['Long answers within', r => r.attain_long_answer == null ? '–' : pc(r.attain_long_answer)],
    ['P busy', r => r.busy_p == null ? '–' : pc(r.busy_p)], ['D busy', r => r.busy_d == null ? '–' : pc(r.busy_d)], ['Idle while work waited', r => pc(r.wasted)],
    ['KV moved', r => `${n1(r.moved_gb)} GB`], ['Preemptions', r => n1(r.preempted)],
    ['Whole on P', r => share(r, 'whole on P')], ['Whole on D', r => share(r, 'whole on D')]];
  const share = (r, k) => { const t = Object.values(r.routes).reduce((a, b) => a + b, 0); return strat[r.strategy].family === 'flat' ? '–' : t ? pc((r.routes[k] ?? 0) / t) : '–'; };
  function table() {
    const mine = rows.filter(r => r.rate === +$('at').value).sort((a, b) => b.goodput - a.goodput);
    $('table').replaceChildren(make('thead', {}, make('tr', {}, make('th', {className: 'l', textContent: 'Mechanism'}), ...COLS.map(c => make('th', {textContent: c[0]})))),
      make('tbody', {}, ...mine.map(r => { const d = make('i', {className: 'dot'}); d.style.background = `var(--s${used.colors[r.strategy]})`;
        return make('tr', {}, make('td', {className: 'l'}, d, strat[r.strategy].label), ...COLS.map(c => make('td', {textContent: c[1](r)}))); })));
  }
  $('at').onchange = () => { picked = true; table(); };
  $('csv').onclick = () => {
    const keys = Object.keys(rows[0]).filter(k => !['routes', 'seed', 'wall'].includes(k)), routes = ['split', 'whole on P', 'whole on D', 'normal'];
    const text = [[...keys, ...routes].join(','), ...rows.map(r => [...keys.map(k => r[k] ?? ''), ...routes.map(k => r.routes[k] ?? 0)].join(','))].join('\n');
    const a = make('a', {href: URL.createObjectURL(new Blob([text], {type: 'text/csv'})), download: 'router-comparison.csv'});
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  return {stale: () => { if (rows.length) $('stale').hidden = false; }};
}
