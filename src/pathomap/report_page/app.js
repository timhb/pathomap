"use strict";
(function (root) {
  // ---------------------------------------------------------------- core (pure, run by the tests in node)

  const METRIC_INFO = {
    auroc: { label: "AUROC", chance: () => 0.5, chanceLabel: "0.5" },
    balanced_accuracy: { label: "Balanced accuracy", chance: (run) => 1 / run.k, chanceLabel: "1/K" },
    macro_f1: { label: "Macro F1", chance: null },
    accuracy: { label: "Accuracy", chance: null },
  };
  const STATUSES = ["done", "skipped"];
  const AGGS = ["best", "mean"];
  const TOP_CHOICES = [10, 20, 50, 100];

  function metricInfo(id) {
    return METRIC_INFO[id] || { label: id, chance: null };
  }

  /** The payload as the page uses it: runs with their axis values (`dims`, status included), the
   * values present per dimension in registry order, and a key index. */
  function buildModel(payload) {
    const axes = Object.keys(payload.axes);
    const dims = axes.concat(["status"]);
    const order = Object.assign({}, payload.axes, { status: STATUSES });
    const runs = payload.runs.map((r) => {
      const parts = r.key.split("/");
      const d = { status: r.status };
      axes.forEach((a, i) => { d[a] = parts[i]; });
      return Object.assign({}, r, { dims: d, k: r.classes.length });
    });
    const values = {};
    for (const dim of dims) {
      const seen = new Set(runs.map((r) => r.dims[dim]));
      values[dim] = order[dim].filter((v) => seen.has(v)).concat([...seen].filter((v) => !order[dim].includes(v)).sort());
    }
    return { payload, runs, axes, dims, values, metrics: payload.metrics, byKey: new Map(runs.map((r) => [r.key, r])) };
  }

  function defaultState(model) {
    const methods = model.values.method || [];
    const [ma, mb] = methods.includes("ridge") && methods.includes("logreg")
      ? ["ridge", "logreg"] : [methods[0], methods[1] || methods[0]];
    return {
      filters: {}, // dim -> values kept; a dim without an entry keeps every value
      metric: model.metrics.includes("auroc") ? "auroc" : model.metrics[0],
      lift: false,
      minCases: 0,
      top: 20,
      pivots: [{ rows: "encoder", cols: "task", agg: "best" }, { rows: "scope", cols: "task", agg: "best" }],
      pairs: [{ axis: "pooling", a: "mean", b: "max" }, { axis: "stain", a: "he", b: "all" }, { axis: "method", a: ma, b: mb }],
      sort: { col: "metric", dir: "desc" },
      q: "",
      run: null,
    };
  }

  /** State -> URL hash: only what differs from the default, so a bookmark stays short. */
  function formatHash(state, model) {
    const d = defaultState(model);
    const p = new URLSearchParams();
    for (const dim of model.dims) if (state.filters[dim]) p.set(dim, state.filters[dim].join(","));
    if (state.metric !== d.metric) p.set("metric", state.metric);
    if (state.lift) p.set("lift", "1");
    if (state.minCases > 0) p.set("min", String(state.minCases));
    if (state.top !== d.top) p.set("top", String(state.top));
    state.pivots.forEach((v, i) => {
      const s = [v.rows, v.cols, v.agg].join(",");
      if (s !== [d.pivots[i].rows, d.pivots[i].cols, d.pivots[i].agg].join(",")) p.set(`pivot${i + 1}`, s);
    });
    state.pairs.forEach((v, i) => {
      const s = [v.axis, v.a, v.b].join(",");
      if (s !== [d.pairs[i].axis, d.pairs[i].a, d.pairs[i].b].join(",")) p.set(`pair${i + 1}`, s);
    });
    if (state.sort.col !== d.sort.col || state.sort.dir !== d.sort.dir) p.set("sort", `${state.sort.col},${state.sort.dir}`);
    if (state.q) p.set("q", state.q);
    if (state.run) p.set("run", state.run);
    return p.toString().replace(/%2C/g, ",").replace(/%2F/g, "/");
  }

  /** URL hash -> state. Unknown or invalid entries fall back to the default. */
  function parseHash(hash, model) {
    const s = defaultState(model);
    const p = new URLSearchParams(hash.replace(/^#/, ""));
    for (const dim of model.dims) {
      if (p.has(dim)) s.filters[dim] = p.get(dim) === "" ? [] : p.get(dim).split(",");
    }
    if (model.metrics.includes(p.get("metric"))) s.metric = p.get("metric");
    s.lift = p.get("lift") === "1";
    const min = parseInt(p.get("min"), 10);
    if (min > 0) s.minCases = min;
    const top = parseInt(p.get("top"), 10);
    if (TOP_CHOICES.includes(top)) s.top = top;
    s.pivots.forEach((_, i) => {
      const v = (p.get(`pivot${i + 1}`) || "").split(",");
      if (v.length === 3 && model.axes.includes(v[0]) && model.axes.includes(v[1]) && AGGS.includes(v[2])) {
        s.pivots[i] = { rows: v[0], cols: v[1], agg: v[2] };
      }
    });
    s.pairs.forEach((_, i) => {
      const v = (p.get(`pair${i + 1}`) || "").split(",");
      if (v.length === 3 && model.axes.includes(v[0])) s.pairs[i] = { axis: v[0], a: v[1], b: v[2] };
    });
    const sort = (p.get("sort") || "").split(",");
    if (sort.length === 2 && (sort[0] === "metric" || columns(model).some((c) => c.id === sort[0])) && ["asc", "desc"].includes(sort[1])) {
      s.sort = { col: sort[0], dir: sort[1] };
    }
    s.q = p.get("q") || "";
    if (model.byKey.has(p.get("run"))) s.run = p.get("run");
    return s;
  }

  /** The runs passing every filter; `except` names one dimension whose filter is ignored. */
  function filterRuns(model, state, except) {
    const active = Object.keys(state.filters).filter((dim) => dim !== except);
    return model.runs.filter((r) => r.n_cases >= state.minCases && active.every((dim) => state.filters[dim].includes(r.dims[dim])));
  }

  function chance(run, metric) {
    const c = metricInfo(metric).chance;
    return c ? c(run) : null;
  }

  function liftable(metric) {
    return Boolean(metricInfo(metric).chance);
  }

  /** The run's mean of `metric`, minus its chance level when lift applies; null for skipped runs. */
  function score(run, metric, lift) {
    const m = run.metrics && run.metrics[metric];
    if (!m || m[0] == null) return null;
    return lift && liftable(metric) ? m[0] - chance(run, metric) : m[0];
  }

  function byKey(a, b) {
    return a.key < b.key ? -1 : a.key > b.key ? 1 : 0;
  }

  /** The n done runs with the highest score, ties by key. */
  function topRuns(runs, metric, lift, n) {
    return runs
      .map((r) => ({ run: r, v: score(r, metric, lift) }))
      .filter((e) => e.v != null)
      .sort((a, b) => b.v - a.v || byKey(a.run, b.run))
      .slice(0, n)
      .map((e) => e.run);
  }

  /** One cell per (rows value, cols value): the best or mean score over its done runs, the run count,
   * and the best run. Rows and columns list the values that have a cell, in registry order. */
  function pivot(model, runs, rows, cols, metric, lift, agg) {
    const cells = new Map();
    const seenRows = new Set();
    const seenCols = new Set();
    for (const r of runs) {
      const v = score(r, metric, lift);
      if (v == null) continue;
      const id = `${r.dims[rows]}\u0000${r.dims[cols]}`;
      let c = cells.get(id);
      if (!c) cells.set(id, (c = { n: 0, sum: 0, best: r, bestValue: v }));
      c.n += 1;
      c.sum += v;
      if (v > c.bestValue || (v === c.bestValue && r.key < c.best.key)) {
        c.best = r;
        c.bestValue = v;
      }
      seenRows.add(r.dims[rows]);
      seenCols.add(r.dims[cols]);
    }
    for (const c of cells.values()) c.value = agg === "mean" ? c.sum / c.n : c.bestValue;
    return {
      rows: model.values[rows].filter((v) => seenRows.has(v)),
      cols: model.values[cols].filter((v) => seenCols.has(v)),
      cell: (r, c) => cells.get(`${r}\u0000${c}`) || null,
    };
  }

  /** Runs under `axis`=a matched with the run that differs only in `axis`=b, both scored. */
  function pairs(model, runs, axis, a, b, metric, lift) {
    const at = model.axes.indexOf(axis);
    const index = new Map(runs.map((r) => [r.key, r]));
    const out = [];
    for (const ra of runs) {
      if (ra.dims[axis] !== a) continue;
      const parts = ra.key.split("/");
      parts[at] = b;
      const rb = index.get(parts.join("/"));
      if (!rb) continue;
      const x = score(ra, metric, lift);
      const y = score(rb, metric, lift);
      if (x != null && y != null) out.push({ a: ra, b: rb, x, y });
    }
    return out;
  }

  function median(values) {
    if (!values.length) return null;
    const s = values.slice().sort((p, q) => p - q);
    const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }

  function pairSummary(ps) {
    return {
      n: ps.length,
      higher: ps.filter((p) => p.y > p.x).length,
      lower: ps.filter((p) => p.y < p.x).length,
      medianDelta: median(ps.map((p) => p.y - p.x)),
    };
  }

  /** The runs table's columns: id, header, value getter, and how to sort and show it. */
  function columns(model) {
    return [
      ...model.axes.map((a) => ({ id: a, label: a, get: (r) => r.dims[a], order: model.values[a] })),
      { id: "status", label: "status", get: (r) => r.status, order: STATUSES },
      { id: "n_slides", label: "slides", get: (r) => r.n_slides, num: true },
      { id: "n_cases", label: "cases", get: (r) => r.n_cases, num: true },
      { id: "k", label: "K", get: (r) => r.k, num: true },
      ...model.metrics.map((m) => ({ id: m, label: metricInfo(m).label, get: (r) => score(r, m, false), num: true, metric: m })),
      { id: "reason", label: "reason", get: (r) => r.reason || "" },
    ];
  }

  /** Sorted copy; "metric" sorts by the selected metric. Missing values go last in both directions. */
  function sortRuns(model, runs, sort, metric) {
    const id = sort.col === "metric" ? metric : sort.col;
    const col = columns(model).find((c) => c.id === id);
    const sign = sort.dir === "asc" ? 1 : -1;
    const rank = col.order ? (v) => col.order.indexOf(v) : (v) => v;
    return runs.slice().sort((a, b) => {
      const va = col.get(a);
      const vb = col.get(b);
      const ma = va == null || va === "";
      const mb = vb == null || vb === "";
      if (ma || mb) return ma === mb ? byKey(a, b) : ma ? 1 : -1;
      const ra = rank(va);
      const rb = rank(vb);
      const c = typeof ra === "number" && typeof rb === "number" ? ra - rb : String(ra).localeCompare(String(rb));
      return c * sign || byKey(a, b);
    });
  }

  function searchRuns(runs, q) {
    const needle = q.trim().toLowerCase();
    if (!needle) return runs;
    return runs.filter((r) => r.key.toLowerCase().includes(needle) || (r.reason || "").toLowerCase().includes(needle));
  }

  function niceTicks(lo, hi, count) {
    if (!(hi > lo)) return [lo];
    const raw = (hi - lo) / count;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 5, 10].map((f) => f * mag).find((s) => s >= raw);
    const ticks = [];
    for (let t = Math.ceil(lo / step - 1e-9) * step; t <= hi + 1e-9; t += step) ticks.push(Math.round(t / step) * step);
    return ticks;
  }

  /** Tick labels with as many decimals as the tick step needs. */
  function tickFormat(ticks, signed) {
    const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : 0.1;
    const d = Math.max(0, Math.min(4, -Math.floor(Math.log10(step) + 1e-9)));
    return (t) => (signed && t > 0 ? "+" : "") + t.toFixed(d);
  }

  const core = {
    METRIC_INFO, buildModel, defaultState, formatHash, parseHash, filterRuns, chance, liftable, score, topRuns,
    pivot, pairs, pairSummary, columns, sortRuns, searchRuns, niceTicks, tickFormat,
  };
  root.PathomapCore = core;
  if (typeof document === "undefined") return;

  // ---------------------------------------------------------------- page

  const RAMP = ["#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
    "#1757ac", "#0f4a96", "#0e3d7e"];
  const LIGHT_TEXT_FROM = 7; // ramp steps from here on carry white text
  const PAGE_SIZE = 50;
  const SVG = "http://www.w3.org/2000/svg";

  const fmtInt = (n) => (n == null ? "—" : Number(n).toLocaleString("en-US"));
  function fmt3(v, signed) {
    if (v == null) return "—";
    const s = v.toFixed(3).replace(/^-(0\.0+)$/, "$1");
    return (signed && Number(s) > 0 ? "+" : "") + s;
  }

  /** An element from a tag, attributes (class, text, on<event>, anything else as an attribute) and children. */
  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    setAttrs(el, attrs);
    for (const c of children.flat(Infinity)) if (c != null && c !== false) el.append(c instanceof Node ? c : String(c));
    return el;
  }

  function sv(tag, attrs, ...children) {
    const el = document.createElementNS(SVG, tag);
    setAttrs(el, attrs);
    for (const c of children.flat(Infinity)) if (c != null && c !== false) el.append(c);
    return el;
  }

  function setAttrs(el, attrs) {
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === "text") el.textContent = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
  }

  function ramp(t) {
    const i = Math.max(0, Math.min(RAMP.length - 1, Math.round((Number.isFinite(t) ? t : 0.5) * (RAMP.length - 1))));
    return { background: RAMP[i], color: i >= LIGHT_TEXT_FROM ? "#ffffff" : "#1d1d1f" };
  }

  function scale(d0, d1, r0, r1) {
    const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0);
    return (v) => r0 + (v - d0) * k;
  }

  // Nav tabs scroll to their section (the hash holds the view state, so no anchors); the tab of the
  // section nearest the top of the viewport is current. The sticky header's height sets scroll-padding.
  function sectionNav() {
    const sticky = document.querySelector(".top-sticky");
    const fit = () => document.documentElement.style.setProperty("--sticky-h", `${sticky.offsetHeight}px`);
    if (typeof ResizeObserver === "function") new ResizeObserver(fit).observe(sticky);
    else window.addEventListener("resize", fit);
    fit();
    const tabs = [...document.querySelectorAll(".navbar .tab")].map((tab) => ({ tab, sec: document.getElementById(tab.dataset.section) }));
    for (const { tab, sec } of tabs) tab.addEventListener("click", () => sec.scrollIntoView({ block: "start" }));
    const mark = () => {
      const line = sticky.offsetHeight + 24;
      let current = tabs[0];
      for (const t of tabs) if (t.sec.getBoundingClientRect().top <= line) current = t;
      if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) current = tabs[tabs.length - 1];
      for (const t of tabs) t.tab.setAttribute("aria-current", String(t === current));
    };
    window.addEventListener("scroll", mark, { passive: true });
    window.addEventListener("resize", mark);
    mark();
  }

  function chevron() {
    return sv("svg", { class: "chev", viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": 2, "aria-hidden": "true" },
      sv("path", { d: "m6 9 6 6 6-6" }));
  }

  function boot() {
    const payload = JSON.parse(document.getElementById("report-data").textContent);
    const model = buildModel(payload);
    const cols = columns(model);
    let state = parseHash(location.hash, model);
    let page = 0;
    let cmNormalized = true;
    let drawerShown = null;
    let returnFocus = null;
    const $ = (id) => document.getElementById(id);
    const tip = $("tooltip");

    function lifting() {
      return state.lift && liftable(state.metric);
    }

    function metricTitle() {
      const info = metricInfo(state.metric);
      return lifting() ? `${info.label} − chance (${info.chanceLabel})` : info.label;
    }

    function commit(mutate, keepPage) {
      const next = structuredClone(state);
      mutate(next);
      state = next;
      if (!keepPage) page = 0;
      const hash = formatHash(state, model);
      history.replaceState(null, "", hash ? `#${hash}` : location.pathname + location.search);
      render();
    }

    window.addEventListener("hashchange", () => {
      state = parseHash(location.hash, model);
      page = 0;
      render();
    });

    // ------------------------------------------------------------ tooltip

    function showTip(event, value, lines) {
      tip.replaceChildren(h("div", { class: "v", text: value }), ...lines.map((l) => h("div", { class: "k", text: l })));
      tip.hidden = false;
      let x;
      let y;
      if (event.clientX != null && event.type !== "focus") {
        x = event.clientX + 14;
        y = event.clientY + 14;
      } else {
        const box = event.target.getBoundingClientRect();
        x = box.right + 8;
        y = box.top;
      }
      const w = tip.offsetWidth;
      const ht = tip.offsetHeight;
      if (x + w > innerWidth - 8) x = Math.max(8, x - w - 28);
      if (y + ht > innerHeight - 8) y = Math.max(8, innerHeight - ht - 8);
      tip.style.left = `${x}px`;
      tip.style.top = `${y}px`;
    }

    function hideTip() {
      tip.hidden = true;
    }

    function runLines(run) {
      return [
        run.key,
        `${fmtInt(run.n_slides)} slides, ${fmtInt(run.n_cases)} cases, ${run.k} classes`,
      ];
    }

    function runLabel(run) {
      const rest = model.axes.filter((a) => a !== "task").map((a) => run.dims[a]);
      return [h("strong", { text: run.dims.task }), " ", ...rest.flatMap((v, i) => (i ? [h("span", { class: "sep", text: " · " }), v] : [v]))];
    }

    function openRun(key) {
      returnFocus = document.activeElement;
      commit((s) => { s.run = key; }, true);
    }

    // ------------------------------------------------------------ filters

    const filterEls = {};
    for (const dim of model.dims) {
      const summaryValue = h("span", { class: "dim" });
      const options = model.values[dim].map((v) => {
        const input = h("input", { type: "checkbox", value: v });
        const count = h("span", { class: "count" });
        return { v, input, count, el: h("label", { class: "multi-option" }, input, h("span", { text: v }), count) };
      });
      const setAll = (on) => commit((s) => { if (on) delete s.filters[dim]; else s.filters[dim] = []; });
      const panel = h("div", { class: "multi-panel" },
        h("div", { class: "multi-actions" },
          h("button", { class: "btn", "data-variant": "ghost", "data-size": "xs", type: "button", text: "All", onclick: () => setAll(true) }),
          h("button", { class: "btn", "data-variant": "ghost", "data-size": "xs", type: "button", text: "None", onclick: () => setAll(false) })),
        options.map((o) => o.el));
      panel.addEventListener("change", () => {
        const kept = options.filter((o) => o.input.checked).map((o) => o.v);
        commit((s) => {
          if (kept.length === options.length) delete s.filters[dim];
          else s.filters[dim] = kept;
        });
      });
      const details = h("details", { class: "multi", "data-dim": dim },
        h("summary", { class: "btn input", "aria-label": `${dim} filter` }, summaryValue, chevron()),
        panel);
      filterEls[dim] = { details, summaryValue, options };
      $("filters").append(h("div", { class: "ctl" }, h("span", { class: "lbl", text: dim }), details));
    }
    document.addEventListener("click", (e) => {
      for (const { details } of Object.values(filterEls)) if (details.open && !details.contains(e.target)) details.open = false;
    });

    function syncFilters() {
      for (const dim of model.dims) {
        const { details, summaryValue, options } = filterEls[dim];
        const kept = state.filters[dim];
        const facet = filterRuns(model, state, dim);
        const counts = {};
        for (const r of facet) counts[r.dims[dim]] = (counts[r.dims[dim]] || 0) + 1;
        for (const o of options) {
          o.input.checked = !kept || kept.includes(o.v);
          o.count.textContent = fmtInt(counts[o.v] || 0);
        }
        const n = kept ? options.filter((o) => kept.includes(o.v)).length : options.length;
        summaryValue.textContent = !kept || n === options.length ? "all" : n === 0 ? "none" : n === 1 ? kept.find((v) => model.values[dim].includes(v)) : `${n} of ${options.length}`;
        details.dataset.active = String(Boolean(kept) && n !== options.length);
      }
    }

    const metricTabs = model.metrics.map((m) => {
      const b = h("button", { role: "tab", type: "button", text: metricInfo(m).label, onclick: () => commit((s) => { s.metric = m; }) });
      $("metric-tabs").append(b);
      return { m, b };
    });
    $("lift").addEventListener("change", (e) => commit((s) => { s.lift = e.target.checked; }));
    $("min-cases").addEventListener("change", (e) => {
      const v = Math.max(0, parseInt(e.target.value, 10) || 0);
      commit((s) => { s.minCases = v; });
    });
    $("reset").addEventListener("click", () => commit((s) => {
      s.filters = {};
      s.minCases = 0;
    }));
    $("top-n").addEventListener("change", (e) => commit((s) => { s.top = Number(e.target.value); }));
    $("search").addEventListener("input", (e) => commit((s) => { s.q = e.target.value; }));

    function syncControls(filtered) {
      syncFilters();
      for (const { m, b } of metricTabs) b.setAttribute("aria-selected", String(m === state.metric));
      const lift = $("lift");
      lift.checked = state.lift;
      lift.disabled = !liftable(state.metric);
      lift.parentElement.title = liftable(state.metric)
        ? `Subtract each run's chance level (${metricInfo(state.metric).chanceLabel})`
        : "Chance level is defined for AUROC (0.5) and balanced accuracy (1/K)";
      if (document.activeElement !== $("min-cases")) $("min-cases").value = state.minCases || "";
      $("min-cases").placeholder = "0";
      $("top-n").value = String(state.top);
      if (document.activeElement !== $("search")) $("search").value = state.q;
      const done = filtered.filter((r) => r.status === "done").length;
      $("scope-line").textContent = `${fmtInt(filtered.length)} of ${fmtInt(model.runs.length)} runs match: ${fmtInt(done)} done, `
        + `${fmtInt(filtered.length - done)} skipped. Charts use the done runs; skipped runs are in the table.`;
    }

    // ------------------------------------------------------------ top runs

    function renderTop(done) {
      const box = $("top-chart");
      const top = topRuns(done, state.metric, lifting(), state.top);
      $("top-title").textContent = `Top ${state.top} runs by ${metricInfo(state.metric).label}`;
      $("top-sub").textContent = `Mean over 5 outer folds, whisker ±1 std. ${chanceNote()}`;
      if (!top.length) {
        box.replaceChildren(h("p", { class: "empty", text: "No done runs match the filters." }));
        return;
      }
      const cs = getComputedStyle(box);
      const width = box.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
      const compact = width < 520; // the value column then shows the mean only; std stays in the tooltip and table
      const labelW = Math.round(Math.min(440, Math.max(120, width * 0.42)));
      const valueW = compact ? 56 : 120;
      const plotW = Math.max(80, width - labelW - valueW - 2 * 12 - 8);
      const pad = 6;
      const ext = top.flatMap((r) => {
        const v = score(r, state.metric, lifting());
        const sd = r.metrics[state.metric][1] || 0;
        return [v - sd, v + sd];
      });
      let lo = Math.min(...ext);
      let hi = Math.max(...ext);
      const span = hi - lo || 0.01;
      lo -= span * 0.05;
      hi += span * 0.05;
      const x = scale(lo, hi, pad, plotW - pad);
      const ticks = niceTicks(lo, hi, Math.max(2, Math.floor(plotW / 90)));
      const tf = tickFormat(ticks, lifting());
      const axis = sv("svg", { width: plotW, height: 20, class: "axis" },
        ticks.map((t) => sv("text", { x: x(t), y: 14, "text-anchor": "middle" }, document.createTextNode(tf(t)))));
      const rows = top.map((r) => {
        const v = score(r, state.metric, lifting());
        const sd = r.metrics[state.metric][1] || 0;
        const c = lifting() ? 0 : chance(r, state.metric);
        const strip = sv("svg", { width: plotW, height: 24, "aria-hidden": "true" },
          sv("g", { class: "grid" }, ticks.map((t) => sv("line", { x1: x(t), x2: x(t), y1: 0, y2: 24 }))),
          c != null && c >= lo && c <= hi ? sv("line", { class: "chance-line", x1: x(c), x2: x(c), y1: 5, y2: 19 }) : null,
          sv("line", { x1: x(v - sd), x2: x(v + sd), y1: 12, y2: 12, stroke: "var(--viz-series)", "stroke-width": 2, "stroke-linecap": "round" }),
          sv("circle", { cx: x(v), cy: 12, r: 4, fill: "var(--viz-series)", stroke: "var(--surface)", "stroke-width": 2 }));
        const tipLines = () => [...runLines(r), c != null ? `chance ${fmt3(c)}` : null].filter(Boolean);
        return h("button", {
          class: "top-row", type: "button", style: `--label-w:${labelW}px; grid-template-columns:${labelW}px ${plotW}px ${valueW}px`,
          "aria-label": `${r.key}: ${fmt3(v, lifting())} ± ${fmt3(sd)}`,
          onclick: () => openRun(r.key),
          onpointermove: (e) => showTip(e, `${fmt3(v, lifting())} ± ${fmt3(sd)}`, tipLines()),
          onpointerleave: hideTip, onfocus: (e) => showTip(e, `${fmt3(v, lifting())} ± ${fmt3(sd)}`, tipLines()), onblur: hideTip,
        }, h("span", { class: "top-label" }, runLabel(r)), strip,
        h("span", { class: "top-value" }, fmt3(v, lifting()), compact ? null : h("span", { class: "pm", text: ` ± ${fmt3(sd)}` })));
      });
      box.replaceChildren(h("div", { class: "top" },
        h("div", { class: "top-axis", style: `grid-template-columns:${labelW}px ${plotW}px ${valueW}px` }, h("span"), axis, h("span")),
        rows));
    }

    function chanceNote() {
      if (lifting()) return `Values are lift over each run's chance level (${metricInfo(state.metric).chanceLabel}).`;
      if (state.metric === "auroc") return "Gray tick: chance (0.5) when in range.";
      if (state.metric === "balanced_accuracy") return "Gray tick: each run's chance level 1/K when in range.";
      return "";
    }

    // ------------------------------------------------------------ pivots

    const pivotEls = [...document.querySelectorAll("[data-pivot]")].map((card) => {
      const i = Number(card.dataset.pivot);
      const axisSelect = (key) => {
        const sel = h("select", { class: "input", "aria-label": key === "rows" ? "Rows" : "Columns" },
          model.axes.map((a) => h("option", { value: a, text: a })));
        sel.addEventListener("change", () => commit((s) => { s.pivots[i][key] = sel.value; }, true));
        return sel;
      };
      const rows = axisSelect("rows");
      const cols = axisSelect("cols");
      const aggTabs = AGGS.map((agg) => h("button", {
        role: "tab", type: "button", text: agg === "best" ? "Best" : "Mean",
        onclick: () => commit((s) => { s.pivots[i].agg = agg; }, true),
      }));
      card.querySelector(".pivot-controls").append(
        h("label", { class: "ctl" }, h("span", { class: "lbl", text: "Rows" }), rows),
        h("label", { class: "ctl" }, h("span", { class: "lbl", text: "Columns" }), cols),
        h("div", { class: "ctl" }, h("span", { class: "lbl", text: "Aggregate" }),
          h("div", { class: "seg", role: "tablist", "aria-label": "Aggregate" }, aggTabs)));
      return { card, rows, cols, aggTabs, title: card.querySelector(".card-title"), sub: card.querySelector(".pivot-sub"), body: card.querySelector(".pivot-body") };
    });

    function renderPivot(i, done) {
      const cfg = state.pivots[i];
      const el = pivotEls[i];
      el.rows.value = cfg.rows;
      el.cols.value = cfg.cols;
      el.aggTabs.forEach((b, j) => b.setAttribute("aria-selected", String(AGGS[j] === cfg.agg)));
      el.title.textContent = `${cap(cfg.rows)} × ${cfg.cols}`;
      el.sub.textContent = `${cfg.agg === "best" ? "Best" : "Mean"} ${metricTitle()} per cell over the done runs that match. `
        + "Click a cell to open its best run.";
      const pv = pivot(model, done, cfg.rows, cfg.cols, state.metric, lifting(), cfg.agg);
      if (!pv.rows.length) {
        el.body.replaceChildren(h("p", { class: "empty", text: "No done runs match the filters." }));
        return;
      }
      const values = [];
      for (const r of pv.rows) for (const c of pv.cols) { const cell = pv.cell(r, c); if (cell) values.push(cell.value); }
      const lo = Math.min(...values);
      const hi = Math.max(...values);
      const t = scale(lo, hi, 0, 1);
      const table = h("table", { class: "heat" },
        h("thead", null, h("tr", null, h("th", { text: `${cfg.rows} \\ ${cfg.cols}` }), pv.cols.map((c) => h("th", { scope: "col", text: c })))),
        h("tbody", null, pv.rows.map((r) => h("tr", null, h("th", { scope: "row", text: r }), pv.cols.map((c) => {
          const cell = pv.cell(r, c);
          if (!cell) return h("td", { class: "na", text: "—", title: "no done run" });
          const color = ramp(hi === lo ? 0.5 : t(cell.value));
          const lines = () => [`${cfg.rows} ${r}, ${cfg.cols} ${c}`, `${cfg.agg === "best" ? "best" : "mean"} of ${fmtInt(cell.n)} run${cell.n === 1 ? "" : "s"}`,
            `best: ${cell.best.key} (${fmt3(cell.bestValue, lifting())})`];
          return h("td", {
            tabindex: 0, style: `background:${color.background};color:${color.color}`,
            "aria-label": `${r}, ${c}: ${fmt3(cell.value, lifting())}`,
            onclick: () => openRun(cell.best.key),
            onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openRun(cell.best.key); } },
            onpointermove: (e) => showTip(e, fmt3(cell.value, lifting()), lines()), onpointerleave: hideTip,
            onfocus: (e) => showTip(e, fmt3(cell.value, lifting()), lines()), onblur: hideTip,
          }, fmt3(cell.value, lifting()));
        })))));
      el.body.replaceChildren(h("div", { class: "table-scroll" }, table), legend(lo, hi));
    }

    function legend(lo, hi) {
      return h("div", { class: "legend" }, h("span", { text: fmt3(lo, lifting()) }),
        h("span", { class: "ramp", style: `background:linear-gradient(to right, ${RAMP.join(",")})` }),
        h("span", { text: fmt3(hi, lifting()) }), h("span", { text: metricTitle() }));
    }

    function cap(s) {
      return s.charAt(0).toUpperCase() + s.slice(1);
    }

    // ------------------------------------------------------------ paired comparisons

    const pairEls = state.pairs.map((_, i) => {
      const axis = h("select", { class: "input", "aria-label": "Compared axis" },
        model.axes.map((a) => h("option", { value: a, text: a })));
      const a = h("select", { class: "input", "aria-label": "Value A (x axis)" });
      const b = h("select", { class: "input", "aria-label": "Value B (y axis)" });
      axis.addEventListener("change", () => commit((s) => {
        const vals = model.values[axis.value];
        s.pairs[i] = { axis: axis.value, a: vals[0], b: vals[1] || vals[0] };
      }, true));
      a.addEventListener("change", () => commit((s) => { s.pairs[i].a = a.value; }, true));
      b.addEventListener("change", () => commit((s) => { s.pairs[i].b = b.value; }, true));
      const plot = h("div");
      const stats = h("p", { class: "pair-stats" });
      const el = h("div", { class: "pair" }, h("div", { class: "pair-controls" }, axis, a, h("span", { class: "muted", text: "vs" }), b), plot, stats);
      $("pairs").append(el);
      return { el, axis, a, b, plot, stats };
    });

    function syncOptions(select, values) {
      const now = [...select.options].map((o) => o.value).join("\u0000");
      if (now !== values.join("\u0000")) select.replaceChildren(...values.map((v) => h("option", { value: v, text: v })));
    }

    function renderPairs() {
      state.pairs.forEach((cfg, i) => {
        const el = pairEls[i];
        el.axis.value = cfg.axis;
        const vals = model.values[cfg.axis];
        syncOptions(el.a, vals);
        syncOptions(el.b, vals);
        el.a.value = cfg.a;
        el.b.value = cfg.b;
        const ps = pairs(model, filterRuns(model, state, cfg.axis), cfg.axis, cfg.a, cfg.b, state.metric, lifting());
        const sum = pairSummary(ps);
        el.stats.textContent = sum.n
          ? `${fmtInt(sum.n)} pairs. ${cfg.b} higher in ${fmtInt(sum.higher)} (${Math.round((100 * sum.higher) / sum.n)}%), `
            + `lower in ${fmtInt(sum.lower)}. Median difference ${cfg.b} − ${cfg.a}: ${fmt3(sum.medianDelta, true)}.`
          : `No pairs: no matching run is done under both ${cfg.axis} = ${cfg.a} and ${cfg.axis} = ${cfg.b}.`;
        el.plot.replaceChildren(sum.n ? scatter(ps, cfg, el.el.clientWidth) : h("p", { class: "empty", text: "Nothing to compare." }));
      });
    }

    function scatter(ps, cfg, width) {
      const size = Math.max(240, Math.min(520, width || 300));
      const m = { l: 46, r: 10, t: 10, b: 40 };
      const vals = ps.flatMap((p) => [p.x, p.y]);
      let lo = Math.min(...vals);
      let hi = Math.max(...vals);
      const span = hi - lo || 0.01;
      lo -= span * 0.04;
      hi += span * 0.04;
      const w = size - m.l - m.r;
      const x = scale(lo, hi, m.l, m.l + w);
      const y = scale(lo, hi, m.t + w, m.t);
      const ticks = niceTicks(lo, hi, Math.max(2, Math.floor(w / 70)));
      const tf = tickFormat(ticks, lifting());
      const ref = lifting() ? 0 : state.metric === "auroc" ? 0.5 : null;
      const dots = ps.map((p) => sv("circle", { class: "dot", cx: x(p.x), cy: y(p.y), r: 4 }));
      const svg = sv("svg", { viewBox: `0 0 ${size} ${size}`, width: size, height: size, role: "img",
        "aria-label": `${cfg.b} against ${cfg.a} on ${cfg.axis}, ${ps.length} pairs` },
      sv("g", { class: "grid" }, ticks.map((t) => [sv("line", { x1: x(t), x2: x(t), y1: m.t, y2: m.t + w }), sv("line", { x1: m.l, x2: m.l + w, y1: y(t), y2: y(t) })])),
      ref != null && ref > lo && ref < hi ? [
        sv("line", { class: "chance-line", x1: x(ref), x2: x(ref), y1: m.t, y2: m.t + w }),
        sv("line", { class: "chance-line", x1: m.l, x2: m.l + w, y1: y(ref), y2: y(ref) })] : null,
      sv("line", { class: "diag", x1: x(lo), y1: y(lo), x2: x(hi), y2: y(hi) }),
      sv("g", { class: "axis" },
        sv("line", { x1: m.l, x2: m.l + w, y1: m.t + w, y2: m.t + w }),
        sv("line", { x1: m.l, x2: m.l, y1: m.t, y2: m.t + w }),
        ticks.map((t) => [
          sv("text", { x: x(t), y: m.t + w + 14, "text-anchor": "middle" }, document.createTextNode(tf(t))),
          sv("text", { x: m.l - 6, y: y(t) + 4, "text-anchor": "end" }, document.createTextNode(tf(t)))])),
      sv("text", { class: "axis-title", x: m.l + w / 2, y: size - 6, "text-anchor": "middle" }, document.createTextNode(`${cfg.axis} = ${cfg.a}`)),
      sv("text", { class: "axis-title", x: 12, y: m.t + w / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${m.t + w / 2})` },
        document.createTextNode(`${cfg.axis} = ${cfg.b}`)),
      sv("g", null, dots));
      let hot = null;
      const nearest = (e) => {
        const box = svg.getBoundingClientRect();
        const k = size / box.width;
        const px = (e.clientX - box.left) * k;
        const py = (e.clientY - box.top) * k;
        let best = -1;
        let bestD = 16 * 16 * k * k;
        ps.forEach((p, j) => {
          const d = (x(p.x) - px) ** 2 + (y(p.y) - py) ** 2;
          if (d < bestD) { bestD = d; best = j; }
        });
        return best;
      };
      svg.addEventListener("pointermove", (e) => {
        const j = nearest(e);
        if (hot != null) dots[hot].classList.remove("hot");
        hot = j >= 0 ? j : null;
        if (hot == null) { hideTip(); svg.style.cursor = ""; return; }
        dots[hot].classList.add("hot");
        dots[hot].parentNode.append(dots[hot]);
        svg.style.cursor = "pointer";
        const p = ps[hot];
        const shared = model.axes.filter((a) => a !== cfg.axis).map((a) => p.a.dims[a]).join(" · ");
        showTip(e, `${cfg.b} − ${cfg.a}: ${fmt3(p.y - p.x, true)}`, [shared, `${cfg.a}: ${fmt3(p.x, lifting())}`, `${cfg.b}: ${fmt3(p.y, lifting())}`, "click: open the y run"]);
      });
      svg.addEventListener("pointerleave", () => {
        if (hot != null) dots[hot].classList.remove("hot");
        hot = null;
        hideTip();
      });
      svg.addEventListener("click", (e) => {
        const j = nearest(e);
        if (j >= 0) openRun(ps[j].b.key);
      });
      return svg;
    }

    // ------------------------------------------------------------ runs table

    const headCells = cols.map((c) => {
      const button = h("button", { type: "button", onclick: () => commit((s) => {
        const current = s.sort.col === "metric" ? s.metric : s.sort.col;
        s.sort = current === c.id ? { col: s.sort.col, dir: s.sort.dir === "asc" ? "desc" : "asc" }
          : { col: c.metric === s.metric ? "metric" : c.id, dir: c.num ? "desc" : "asc" };
      }) }, c.label, h("span", { class: "arrow", "aria-hidden": "true" }));
      return { c, th: h("th", { class: c.num ? "num" : null, scope: "col" }, button), arrow: button.lastChild };
    });
    const tbody = h("tbody");
    $("runs").append(h("thead", null, h("tr", null, headCells.map((x) => x.th))), tbody);

    function renderTable(filtered) {
      const sortedCol = state.sort.col === "metric" ? state.metric : state.sort.col;
      for (const { c, th, arrow } of headCells) {
        th.classList.toggle("current", c.id === state.metric);
        if (c.id === sortedCol) {
          th.setAttribute("aria-sort", state.sort.dir === "asc" ? "ascending" : "descending");
          arrow.textContent = state.sort.dir === "asc" ? "↑" : "↓";
        } else {
          th.removeAttribute("aria-sort");
          arrow.textContent = "";
        }
      }
      const rows = sortRuns(model, searchRuns(filtered, state.q), state.sort, state.metric);
      const pages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
      page = Math.min(page, pages - 1);
      const shown = rows.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
      tbody.replaceChildren(...shown.map((r) => h("tr", {
        tabindex: 0, "aria-selected": String(r.key === state.run),
        onclick: () => openRun(r.key), onkeydown: (e) => { if (e.key === "Enter") openRun(r.key); },
      }, cols.map((c) => cell(c, r)))));
      if (!shown.length) tbody.append(h("tr", null, h("td", { colspan: cols.length, class: "empty", text: "No runs match." })));
      const first = rows.length ? page * PAGE_SIZE + 1 : 0;
      $("pager").replaceChildren(
        h("span", { text: `${fmtInt(first)}–${fmtInt(page * PAGE_SIZE + shown.length)} of ${fmtInt(rows.length)}` }),
        h("button", { class: "btn", "data-variant": "outline", "data-size": "sm", type: "button", text: "Previous", disabled: page === 0,
          onclick: () => { page -= 1; renderTable(filterRuns(model, state)); } }),
        h("button", { class: "btn", "data-variant": "outline", "data-size": "sm", type: "button", text: "Next", disabled: page >= pages - 1,
          onclick: () => { page += 1; renderTable(filterRuns(model, state)); } }));
    }

    function cell(c, r) {
      if (c.id === "status") return h("td", null, badge(r.status));
      if (c.metric) {
        const m = r.metrics && r.metrics[c.metric];
        return h("td", { class: "num" }, m ? [fmt3(m[0]), h("span", { class: "muted", text: ` ± ${fmt3(m[1])}` })] : h("span", { class: "muted", text: "—" }));
      }
      if (c.id === "reason") return h("td", { class: "reason", title: r.reason || null, text: r.reason || "" });
      return h("td", { class: c.num ? "num" : null, text: c.num ? fmtInt(c.get(r)) : c.get(r) });
    }

    function badge(status) {
      return h("span", { class: "badge", "data-intent": status === "done" ? "success" : "warning", text: status });
    }

    // ------------------------------------------------------------ detail drawer

    const drawer = $("drawer");
    const scrim = $("scrim");
    const closeRun = () => commit((s) => { s.run = null; }, true);
    scrim.addEventListener("click", closeRun);
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      const open = Object.values(filterEls).filter(({ details }) => details.open);
      if (open.length) {
        open.forEach(({ details }) => { details.open = false; details.querySelector("summary").focus(); });
      } else if (state.run) {
        closeRun();
      }
    });

    function renderDrawer() {
      const run = state.run ? model.byKey.get(state.run) : null;
      const token = run ? `${run.key}|${cmNormalized}` : null;
      if (token === drawerShown) return;
      const wasOpen = drawerShown != null;
      drawerShown = token;
      drawer.hidden = !run;
      scrim.hidden = !run;
      if (!run) {
        drawer.replaceChildren();
        if (returnFocus && document.contains(returnFocus)) returnFocus.focus();
        returnFocus = null;
        return;
      }
      const scrollTop = drawer.scrollTop;
      drawer.replaceChildren(...detail(run));
      if (wasOpen) drawer.scrollTop = scrollTop;
      else drawer.querySelector(".close").focus();
    }

    function detail(run) {
      const path = `${payload.root}/${run.key}`;
      const copy = h("button", { class: "btn", "data-variant": "outline", "data-size": "sm", type: "button", text: "Copy",
        onclick: () => navigator.clipboard.writeText(path).then(() => { copy.textContent = "Copied"; }, () => { copy.textContent = "Copy failed"; }) });
      const parts = [
        h("div", { class: "drawer-head" },
          h("div", null,
            h("h2", { id: "drawer-title" }, runLabel(run)),
            h("div", { class: "meta" }, badge(run.status),
              h("span", { class: "muted", text: `${fmtInt(run.n_slides)} slides · ${fmtInt(run.n_cases)} cases · ${run.k} classes · ${run.elapsed_s}s` }))),
          h("button", { class: "btn close", "data-variant": "ghost", "data-size": "sm", type: "button", "aria-label": "Close details", text: "Close", onclick: closeRun })),
        h("div", { class: "path" }, h("code", { text: path }), copy),
        h("dl", { class: "spec" }, model.axes.map((a) => h("div", null, h("dt", { text: a }), h("dd", { text: run.dims[a] })))),
      ];
      if (run.status !== "done") parts.push(h("div", { class: "reason-box", text: `Skipped: ${run.reason}` }));
      if (run.metrics) {
        parts.push(h("h3", { text: "Metrics (mean ± std over 5 outer folds)" }),
          mini(["metric", "mean ± std", "chance", "lift"], model.metrics.map((m) => {
            const [mean, sd] = run.metrics[m];
            const c = chance(run, m);
            return [metricInfo(m).label, `${fmt3(mean)} ± ${fmt3(sd)}`, c == null ? "—" : fmt3(c), c == null || mean == null ? "—" : fmt3(mean - c, true)];
          }), [false, true, true, true]));
        parts.push(h("h3", { text: "Per fold" }),
          mini(["fold", "test slides", `best ${run.param}`, ...model.metrics.map((m) => metricInfo(m).label)],
            run.folds.map((f, i) => [String(i), fmtInt(f.n_test), String(f.best), ...model.metrics.map((m) => fmt3(f[m]))])
              .concat([["final", fmtInt(run.n_slides), String(run.final_best), ...model.metrics.map(() => "")]]),
            [false, true, true, ...model.metrics.map(() => true)]));
        parts.push(h("h3", { text: "Confusion matrix (pooled out-of-fold)" }), confusion(run));
      }
      parts.push(h("h3", { text: "Classes" }),
        mini(["#", "class", "cases", ...(run.class_slides ? ["slides"] : [])],
          run.classes.map((c, i) => [String(i + 1), c, fmtInt(run.class_cases[i]), ...(run.class_slides ? [fmtInt(run.class_slides[i])] : [])]),
          [true, false, true, true], [1]));
      const dropped = Object.entries(run.dropped || {});
      if (dropped.length) {
        parts.push(h("h3", { text: "Dropped classes (fewer than 25 cases)" }),
          mini(["class", "cases"], dropped.map(([c, n]) => [c, fmtInt(n)]), [false, true], [0]));
      }
      parts.push(h("h3", { text: "Attrition (slides left after each filter)" }),
        mini(["filter", "slides left", "removed"], run.attrition.map(([name, n], i) => [name, fmtInt(n), i ? fmtInt(run.attrition[i - 1][1] - n) : ""]),
          [false, true, true]));
      return parts;
    }

    function mini(head, rows, numeric, wrapCols) {
      const cls = (i) => [numeric[i] ? "num" : null, (wrapCols || []).includes(i) ? "wrap" : null].filter(Boolean).join(" ") || null;
      return h("div", { class: "table-scroll" }, h("table", { class: "mini" },
        h("thead", null, h("tr", null, head.map((x, i) => h("th", { class: cls(i), scope: "col", text: x })))),
        h("tbody", null, rows.map((r) => h("tr", null, r.map((x, i) => h("td", { class: cls(i), text: x })))))));
    }

    function confusion(run) {
      const counts = run.cm;
      const totals = counts.map((row) => row.reduce((p, q) => p + q, 0));
      const max = Math.max(1, ...counts.flat());
      const toggle = h("div", { class: "seg", role: "tablist", "aria-label": "Confusion matrix values" },
        [["Row %", true], ["Counts", false]].map(([label, norm]) => h("button", {
          role: "tab", type: "button", "aria-selected": String(cmNormalized === norm), text: label,
          onclick: () => { cmNormalized = norm; renderDrawer(); },
        })));
      const table = h("table", { class: "cm" },
        h("thead", null, h("tr", null, h("th", { text: "true \\ predicted" }), run.classes.map((c, j) => h("th", { scope: "col", title: c, text: String(j + 1) })))),
        h("tbody", null, counts.map((row, i) => h("tr", null,
          h("th", { scope: "row", title: run.classes[i], text: `${i + 1} ${run.classes[i]}` }),
          row.map((n, j) => {
            const share = totals[i] ? n / totals[i] : 0;
            const color = ramp(cmNormalized ? share : n / max);
            return h("td", {
              style: `background:${color.background};color:${color.color}`,
              title: `true ${run.classes[i]}, predicted ${run.classes[j]}: ${fmtInt(n)} slides (${(100 * share).toFixed(1)}% of the row)`,
              text: cmNormalized ? `${(100 * share).toFixed(share >= 0.1 || share === 0 ? 0 : 1)}%` : fmtInt(n),
            });
          })))));
      return h("div", null, h("div", { class: "filter-row" }, toggle,
        h("span", { class: "muted", text: cmNormalized ? "Each row sums to 100%: recall on the diagonal." : "Slides; rows true, columns predicted." })),
      h("div", { class: "cm-wrap" }, table));
    }

    // ------------------------------------------------------------ render

    function render() {
      hideTip();
      const filtered = filterRuns(model, state);
      const done = filtered.filter((r) => r.status === "done");
      syncControls(filtered);
      renderTop(done);
      pivotEls.forEach((_, i) => renderPivot(i, done));
      renderPairs();
      renderTable(filtered);
      renderDrawer();
    }

    const counts = { done: model.runs.filter((r) => r.status === "done").length };
    $("provenance-pill").textContent = `${fmtInt(model.runs.length)} runs · ${fmtInt(counts.done)} done · read ${payload.generated}`;
    sectionNav();
    $("provenance").textContent = `${fmtInt(model.runs.length)} runs (${fmtInt(counts.done)} done, `
      + `${fmtInt(model.runs.length - counts.done)} skipped) from ${payload.root}, read ${payload.generated}. `
      + "Regenerate with: uv run pathomap report";
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(render, 150);
    });
    render();
  }

  boot();
})(typeof globalThis !== "undefined" ? globalThis : this);
