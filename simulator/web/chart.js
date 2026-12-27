// Small line chart: one y-axis, optional target line, crosshair tooltip.
const NS = 'http://www.w3.org/2000/svg';
const tip = document.getElementById('tip');
const el = (tag, attrs, parent, text) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  parent.append(e);
  return e;
};
const niceStep = (max, n) => {
  const raw = max / n, p = 10 ** Math.floor(Math.log10(raw)), m = raw / p;
  return p * (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10);
};

export class LineChart {
  constructor(figure, {title, fmt, x, target, max, dots, cap}) {
    Object.assign(this, {fmt, xfmt: x, target, max, dots, cap, series: [], xs: []});
    figure.innerHTML = '<figcaption></figcaption><div class="legend"></div>';
    figure.firstChild.textContent = title;
    this.legend = figure.children[1];
    this.svg = el('svg', {role: 'img', 'aria-label': title}, figure);
    this.svg.addEventListener('pointermove', e => { this.hover = e; this.draw(); });
    this.svg.addEventListener('pointerleave', () => { this.hover = null; tip.hidden = true; this.draw(); });
    this.ro = new ResizeObserver(() => this.draw());
    this.ro.observe(this.svg);
  }

  // series: [{name, color, values}] aligned with xs; null leaves a gap
  set(xs, series, target) {
    this.xs = xs; this.series = series;
    if (target !== undefined) this.target = target;
    const names = series.map(s => s.name).join('|') + this.target;
    if (names !== this.names) {
      this.names = names;
      this.legend.replaceChildren(...series.map(s => {
        const span = document.createElement('span'), dot = document.createElement('i');
        dot.className = 'dot'; dot.style.background = s.color;
        span.append(dot, s.name);
        return span;
      }));
      if (this.target != null) this.legend.append(`Dashed line: target ${this.fmt(this.target)}`);
    }
    this.draw();
  }

  draw() {
    const {svg, xs, series} = this, W = svg.clientWidth, H = svg.clientHeight;
    if (!W) return;
    svg.replaceChildren();
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    if (!xs.length) { el('text', {x: W / 2, y: H / 2, 'text-anchor': 'middle'}, svg, 'Waiting for data'); return; }
    const L = 46, R = 12, T = 10, B = 24;
    const all = series.flatMap(s => s.values).filter(v => v != null);
    let top = Math.max(...all, (this.target ?? 0) * 1.15, 1e-9);
    if (this.cap && this.target) top = Math.min(top, this.target * this.cap);
    const step = niceStep(top, 4), yMax = this.max ?? Math.ceil(top / step - 1e-9) * step;
    const x0 = xs[0], x1 = xs.at(-1), X = v => L + (x1 > x0 ? (v - x0) / (x1 - x0) : 0.5) * (W - L - R);
    const Y = v => T + (1 - Math.min(v, yMax) / yMax) * (H - T - B);
    for (let v = 0; v <= yMax * 1.001; v += this.max ? this.max / 4 : step) {
      el('line', {x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: 'var(--line)', 'stroke-width': v ? .6 : 1}, svg);
      el('text', {x: L - 6, y: Y(v) + 4, 'text-anchor': 'end'}, svg, this.fmt(v));
    }
    const ticks = this.dots ? xs : [x0, (x0 + x1) / 2, x1];
    let lastX = -99;
    ticks.forEach((v, i) => {
      if (X(v) - lastX < 38) return;
      lastX = X(v);
      el('text', {x: X(v), y: H - 6, 'text-anchor': i === 0 ? 'start' : i === ticks.length - 1 ? 'end' : 'middle'}, svg, this.xfmt(v));
    });
    if (this.target != null && this.target <= yMax)
      el('line', {x1: L, x2: W - R, y1: Y(this.target), y2: Y(this.target), stroke: 'var(--ink)', 'stroke-width': 1.2, 'stroke-dasharray': '5 4'}, svg);
    for (const s of series) {
      let d = '', pen = false;
      s.values.forEach((v, i) => {
        if (v == null) { pen = false; return; }
        d += `${pen ? 'L' : 'M'}${X(xs[i]).toFixed(1)} ${Y(v).toFixed(1)}`; pen = true;
      });
      el('path', {d, fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-linejoin': 'round'}, svg);
      if (this.dots) s.values.forEach((v, i) => v != null && el('circle', {cx: X(xs[i]), cy: Y(v), r: 4, fill: s.color, stroke: 'var(--panel)', 'stroke-width': 2}, svg));
    }
    if (this.hover) this.showTip(X, H, T, B);
  }

  showTip(X, H, T, B) {
    const {xs, series, hover} = this, px = hover.clientX - this.svg.getBoundingClientRect().left;
    let k = 0;
    xs.forEach((v, i) => { if (Math.abs(X(v) - px) < Math.abs(X(xs[k]) - px)) k = i; });
    el('line', {x1: X(xs[k]), x2: X(xs[k]), y1: T, y2: H - B, stroke: 'var(--soft)', 'stroke-width': 1}, this.svg);
    const lines = series.map(s => {
      const div = document.createElement('div'), dot = document.createElement('i');
      dot.className = 'dot'; dot.style.background = s.color;
      div.append(dot, `${s.name}: ${s.values[k] == null ? 'no data' : this.fmt(s.values[k])}`);
      return div;
    });
    tip.replaceChildren(this.xfmt(xs[k]), ...lines);
    tip.hidden = false;
    tip.style.left = Math.max(4, Math.min(innerWidth - tip.offsetWidth - 8, hover.clientX + 14)) + 'px';
    tip.style.top = Math.max(4, Math.min(innerHeight - tip.offsetHeight - 8, hover.clientY + 14)) + 'px';
  }
}
