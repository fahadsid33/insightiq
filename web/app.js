const $ = (s) => document.querySelector(s);
const SID = "web-" + Math.random().toString(36).slice(2, 9);
const API_BASE = (window.INSIGHTIQ_API_BASE || "").replace(/\/+$/, "");
const apiUrl = (path) => (path.startsWith("http") ? path : `${API_BASE}${path}`);

const ICONS = {
  overview: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>',
  briefing: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 13h8M8 17h5"/></svg>',
  leaks: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>',
  pareto: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 3v18h18"/><path d="M7 16v-4M12 16V8M17 16V5"/></svg>',
  forecast: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 17l6-6 4 4 8-8"/><path d="M17 7h4v4"/></svg>',
  customers: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/></svg>',
  insights: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 18h6M10 22h4M12 2a7 7 0 0 0-4 12.7c.7.6 1 1.3 1 2.3h6c0-1 .3-1.7 1-2.3A7 7 0 0 0 12 2z"/></svg>',
  anomalies: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
  whatif: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/></svg>',
  quality: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
};

const TABS = [
  { id: "overview", label: "Overview", url: "/kpis?period=30d", section: "kpis", icon: ICONS.overview },
  { id: "briefing", label: "Executive Briefing", url: "/executive-briefing?period=30d", section: "executive_briefing", icon: ICONS.briefing },
  { id: "profit_leaks", label: "Profit Leaks", url: "/profit-leaks", section: "profit_leaks", icon: ICONS.leaks },
  { id: "pareto", label: "Pareto and ABC", url: "/pareto-abc", section: "pareto", icon: ICONS.pareto },
  { id: "forecast", label: "Forecast", url: "/forecast", section: "forecast", icon: ICONS.forecast },
  { id: "customers", label: "Customers", url: "/segments", section: "segments", icon: ICONS.customers },
  { id: "auto_insights", label: "Auto Insights", url: "/auto-insights", section: "kpis", icon: ICONS.insights },
  { id: "anomalies", label: "Anomalies", url: "/anomalies", section: "anomalies", icon: ICONS.anomalies },
  { id: "what_if", label: "What-If", url: "/what-if", section: "kpis", icon: ICONS.whatif },
  { id: "data_quality", label: "Data Quality", url: "/data-quality", section: "kpis", icon: ICONS.quality },
];

let cur = 0;
let ready = false;
let datasetName = "dataset";
const lang = "en";
let activeTableRows = [];
let activePlotEl = null;

function mk(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
}

function fmt(v) {
  if (typeof v === "number") {
    const abs = Math.abs(v);
    if (abs >= 1_000_000) return (v / 1_000_000).toFixed(2) + "M";
    if (abs >= 10_000) return (v / 1_000).toFixed(1) + "K";
    return abs >= 1000
      ? v.toLocaleString(undefined, { maximumFractionDigits: 0 })
      : Number(v.toFixed(2)).toString();
  }
  return String(v ?? "");
}

function toast(msg, isErr = false) {
  const t = mk("div", "toast" + (isErr ? " err" : ""), msg);
  $("#toasts").append(t);
  setTimeout(() => t.remove(), 4200);
}

function makeFilename(suffix, ext) {
  const stem = (datasetName || "dataset").replace(/\.[^.]+$/, "").replace(/[^a-zA-Z0-9_-]+/g, "_");
  const dateStr = new Date().toISOString().slice(0, 10);
  return `${stem}_${suffix}_${dateStr}.${ext}`;
}

function withLang(url) {
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}lang=${encodeURIComponent(lang)}`;
}

async function api(path, opts) {
  const res = await fetch(apiUrl(path), opts);
  if (!res.ok) {
    throw new Error(res.status === 401 ? "Please sign in again." : `Request failed (${res.status})`);
  }
  return res.json();
}

/* Theme */
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("iq_theme", theme);
  $("#theme-icon").textContent = theme === "dark" ? "☾" : "☀";
  $("#theme-label").textContent = theme === "dark" ? "Night" : "Day";
}

const savedTheme = localStorage.getItem("iq_theme");
applyTheme(savedTheme || "light");

$("#theme-toggle").onclick = () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(next);
  if (ready) show(cur);
};

const NOTE_STEPS = [
  "Reading your numbers…",
  "Jotting down key highlights…",
  "Sketching your charts…",
  "Putting the summary together…",
];

const DOWNLOAD_STEPS = [
  "Gathering insights…",
  "Formatting your pages…",
  "Almost ready…",
];

function startAnimatedStatus(el, steps) {
  let idx = 0;
  el.textContent = steps[0];
  return setInterval(() => {
    idx = (idx + 1) % steps.length;
    el.textContent = steps[idx];
  }, 1800);
}

/* Downloads */
async function triggerBlobDownload(url, filename, btn) {
  if (!ready) {
    toast("Please upload a file first.", true);
    return;
  }
  const prev = btn ? btn.textContent : "";
  let dlTimer = null;
  if (btn) {
    btn.disabled = true;
    dlTimer = startAnimatedStatus(btn, DOWNLOAD_STEPS);
  }
  try {
    const res = await fetch(apiUrl(url), { credentials: "same-origin" });
    if (!res.ok) {
      let msg = `Download failed (${res.status})`;
      try {
        const j = await res.json();
        if (j && j.detail) msg = j.detail;
      } catch (_) {}
      throw new Error(msg);
    }
    const blob = await res.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2500);
  } catch (err) {
    toast(err.message || "Could not prepare download.", true);
  } finally {
    if (dlTimer) clearInterval(dlTimer);
    if (btn) {
      btn.disabled = false;
      btn.textContent = prev;
    }
  }
}

async function downloadChartPng(plotEl, suffix, btn) {
  if (!plotEl) {
    toast("No chart available on this view.", true);
    return;
  }
  const prev = btn ? btn.textContent : "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Preparing…";
  }
  try {
    await Plotly.downloadImage(plotEl, {
      format: "png",
      width: 1100,
      height: 620,
      filename: makeFilename(suffix, "png").replace(/\.png$/, ""),
    });
  } catch (err) {
    toast("Could not export chart image.", true);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = prev;
    }
  }
}

function downloadTableCsv(rows, suffix, btn) {
  if (!rows || !rows.length) {
    toast("No table data available to export.", true);
    return;
  }
  const prev = btn ? btn.textContent : "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Preparing…";
  }
  try {
    const cols = Object.keys(rows[0]).filter((c) => typeof rows[0][c] !== "object");
    const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const lines = [cols.map(esc).join(",")];
    rows.forEach((r) => lines.push(cols.map((c) => esc(r[c])).join(",")));
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = makeFilename(suffix, "csv");
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  } catch (err) {
    toast("Could not export CSV.", true);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = prev;
    }
  }
}

/* Global Download Report menu */
$("#global-dl-btn").onclick = (e) => {
  e.stopPropagation();
  $("#global-dl-wrap").classList.toggle("open");
};

document.querySelectorAll("[data-dl-full]").forEach((b) => {
  b.onclick = () => {
    const fmtType = b.dataset.dlFull;
    $("#global-dl-wrap").classList.remove("open");
    if (!ready) {
      toast("Load a dataset first to download a report.", true);
      return;
    }
    triggerBlobDownload(
      `/report?period=30d&lang=${encodeURIComponent(lang)}&format=${fmtType}`,
      makeFilename("report", fmtType),
      $("#global-dl-btn")
    );
  };
});

document.addEventListener("click", () => {
  document.querySelectorAll(".dropdown.open").forEach((d) => d.classList.remove("open"));
});

/* Plot Helper */
function plot(host, figJson, capture = true) {
  try {
    const f = typeof figJson === "string" ? JSON.parse(figJson) : figJson;
    const div = mk("div", "plot-wrap");
    host.append(div);
    const txtColor = getComputedStyle(document.body).color;
    const gridColor = "rgba(148, 163, 184, 0.18)";
    const cleanData = (f.data || []).map((trace) => {
      const copy = { ...trace };
      // Prevent congested value labels directly on dense charts
      if (Array.isArray(copy.x) && copy.x.length > 7) {
        delete copy.text;
        delete copy.texttemplate;
        copy.textposition = "none";
      }
      return copy;
    });
    const baseLayout = f.layout || {};
    Plotly.newPlot(
      div,
      cleanData,
      {
        ...baseLayout,
        height: 390,
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: { color: txtColor, family: "DM Sans, sans-serif", size: 12 },
        margin: { t: 52, l: 64, r: 28, b: 64 },
        xaxis: {
          ...(baseLayout.xaxis || {}),
          automargin: true,
          nticks: 8,
          gridcolor: gridColor,
          zerolinecolor: gridColor,
        },
        yaxis: {
          ...(baseLayout.yaxis || {}),
          automargin: true,
          nticks: 6,
          gridcolor: gridColor,
          zerolinecolor: gridColor,
        },
        legend: {
          ...(baseLayout.legend || {}),
          orientation: "h",
          y: -0.22,
        },
        autosize: true,
        template: undefined,
      },
      { responsive: true, displaylogo: false }
    );
    if (capture && !activePlotEl) activePlotEl = div;
    return div;
  } catch (e) {
    return null;
  }
}

function renderKpiCards(host, cards) {
  if (!cards || !cards.length) return;
  const grid = mk("div", "kpi-grid");
  cards.forEach((c) => {
    if (c.available === false) return;
    const chg = typeof c.pct_change === "number" ? c.pct_change : null;
    const cls = chg === null ? "warn" : chg >= 0 ? "good" : "bad";
    const card = mk("div", "kpi-card " + cls);
    const valText =
      c.format === "percent" ? `${Number(c.value).toFixed(1)}%` : fmt(c.value);
    card.append(mk("small", "", c.label), mk("b", "", valText));
    if (chg !== null) {
      const unit = c.is_percentage_points ? "pp" : "%";
      card.append(
        mk("span", chg >= 0 ? "delta-up" : "delta-dn", `${chg >= 0 ? "▲" : "▼"} ${Math.abs(chg).toFixed(1)}${unit}`)
      );
    }
    grid.append(card);
  });
  host.append(grid);
}

function renderTable(host, title, rows) {
  if (!rows || !rows.length) return;
  const pan = mk("div", "panel");
  pan.append(mk("h3", "", title.replace(/_/g, " ")));
  if (typeof rows[0] !== "object") {
    const ul = mk("ul");
    rows.forEach((item) => ul.append(mk("li", "", String(item))));
    pan.append(ul);
    host.append(pan);
    return;
  }
  if (!activeTableRows.length) activeTableRows = rows;
  const cols = Object.keys(rows[0]).filter((c) => typeof rows[0][c] !== "object" && !/fig_json|charts_json/.test(c)).slice(0, 5);
  const tbl = mk("table");
  const thead = mk("thead");
  const hr = mk("tr");
  cols.forEach((c) => hr.append(mk("th", "", c.replace(/_/g, " "))));
  thead.append(hr);
  tbl.append(thead);
  const tbody = mk("tbody");
  rows.slice(0, 10).forEach((r) => {
    const tr = mk("tr");
    cols.forEach((c) => tr.append(mk("td", "", fmt(r[c]))));
    tbody.append(tr);
  });
  tbl.append(tbody);
  pan.append(tbl);
  host.append(pan);
}

function buildTabHeader(tab) {
  const head = mk("div", "tab-header");
  head.append(mk("h1", "", tab.label));

  const wrap = mk("div", "dropdown");
  const btn = mk("button", "btn", "Download ▾");
  const menu = mk("div", "dropdown-menu");

  const bSecPdf = mk("button", "", "Summary + chart (PDF page)");
  bSecPdf.onclick = () => {
    wrap.classList.remove("open");
    triggerBlobDownload(
      `/report?period=30d&lang=${encodeURIComponent(lang)}&format=pdf&section=${encodeURIComponent(tab.section)}`,
      makeFilename(tab.id, "pdf"),
      btn
    );
  };
  const bPng = mk("button", "", "Chart as PNG");
  bPng.onclick = () => {
    wrap.classList.remove("open");
    downloadChartPng(activePlotEl, tab.id + "_chart", btn);
  };
  const bCsv = mk("button", "", "Table as CSV");
  bCsv.onclick = () => {
    wrap.classList.remove("open");
    downloadTableCsv(activeTableRows, tab.id + "_table", btn);
  };

  menu.append(bSecPdf, bPng, bCsv, mk("div", "dropdown-sep"));

  [
    ["Full report (PDF)", "pdf"],
    ["Full report (HTML)", "html"],
    ["Full report (Markdown)", "md"],
  ].forEach(([label, fmtType]) => {
    const b = mk("button", "", label);
    b.onclick = () => {
      wrap.classList.remove("open");
      triggerBlobDownload(
        `/report?period=30d&lang=${encodeURIComponent(lang)}&format=${fmtType}`,
        makeFilename("report", fmtType),
        btn
      );
    };
    menu.append(b);
  });

  btn.onclick = (e) => {
    e.stopPropagation();
    wrap.classList.toggle("open");
  };
  wrap.append(btn, menu);
  head.append(wrap);
  return head;
}

function renderTabData(host, tab, d) {
  activeTableRows = [];
  activePlotEl = null;
  host.append(buildTabHeader(tab));

  if (d.supported === false) {
    const empty = mk("div", "empty-state");
    empty.append(mk("h1", "", "Not available for this file"), mk("p", "", d.reason || d.message || "This view needs columns your current dataset does not include."));
    host.append(empty);
    return;
  }

  // 1. Plain-language summary on top (synthesize if endpoint returns structured fields)
  let summaryText = d.summary || d.explanation || d.verdict || d.message || "";
  if (!summaryText && tab.id === "briefing") {
    const w0 = Array.isArray(d.wins) && d.wins[0] ? d.wins[0] : "";
    const r0 = Array.isArray(d.risks) && d.risks[0] ? d.risks[0] : "";
    summaryText = [w0, r0].filter(Boolean).join(" ");
  }
  if (!summaryText && tab.id === "what_if" && d.baseline && d.simulated) {
    const baseRev = fmt(d.baseline.revenue ?? 0);
    const simRev = fmt(d.simulated.revenue ?? 0);
    const baseProf = fmt(d.baseline.profit ?? 0);
    const simProf = fmt(d.simulated.profit ?? 0);
    const note = Array.isArray(d.assumptions) && d.assumptions[0] ? d.assumptions[0] : "";
    summaryText = `Simulated revenue: ${simRev} (baseline ${baseRev}); simulated profit: ${simProf} (baseline ${baseProf}). ${note}`.trim();
  }
  if (summaryText) {
    host.append(mk("div", "summary-box", summaryText));
  }

  // 2. KPI cards
  if (Array.isArray(d.cards)) {
    renderKpiCards(host, d.cards);
  } else if (d.kpis && Array.isArray(d.kpis.cards)) {
    renderKpiCards(host, d.kpis.cards);
  } else if (tab.id === "data_quality") {
    renderKpiCards(host, [
      { label: "Quality Score", value: d.score ?? 0, format: "percent" },
      { label: "Total Rows", value: d.total_rows ?? 0, format: "int" },
      { label: "Duplicate Rows", value: d.duplicate_rows ?? 0, format: "int" },
      { label: "Missing Cells", value: d.total_missing_cells ?? 0, format: "int" },
    ]);
  } else if (tab.id === "what_if" && d.baseline && d.simulated) {
    renderKpiCards(host, [
      { label: "Baseline Revenue", value: d.baseline.revenue ?? 0, format: "float" },
      { label: "Projected Revenue", value: d.simulated.revenue ?? 0, format: "float", pct_change: d.delta?.revenue_pct },
      { label: "Baseline Profit", value: d.baseline.profit ?? 0, format: "float" },
      { label: "Projected Profit", value: d.simulated.profit ?? 0, format: "float", pct_change: d.delta?.profit_pct },
    ]);
  }

  // Interactive controls for What-If & Data Quality
  if (tab.id === "what_if") {
    const bar = mk("div", "whatif-bar");
    const discIn = mk("input");
    discIn.type = "range";
    discIn.min = "-20";
    discIn.max = "20";
    discIn.step = "1";
    discIn.value = String(d.discount_change_pct ?? 0);
    const discVal = mk("span", "", `${discIn.value}%`);
    discIn.oninput = () => (discVal.textContent = `${discIn.value}%`);
    const priceIn = mk("input");
    priceIn.type = "range";
    priceIn.min = "-20";
    priceIn.max = "20";
    priceIn.step = "1";
    priceIn.value = String(d.price_change_pct ?? 0);
    const priceVal = mk("span", "", `${priceIn.value}%`);
    priceIn.oninput = () => (priceVal.textContent = `${priceIn.value}%`);
    const runBtn = mk("button", "btn pri", "Simulate");
    runBtn.onclick = async () => {
      runBtn.disabled = true;
      try {
        const res = await api("/what-if", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            discount_change_pct: Number(discIn.value),
            price_change_pct: Number(priceIn.value),
            lang,
          }),
        });
        host.replaceChildren();
        renderTabData(host, tab, res);
      } catch (e) {
        toast(e.message, true);
      } finally {
        runBtn.disabled = false;
      }
    };
    const l1 = mk("label", "", "Discount change: ");
    l1.append(discIn, discVal);
    const l2 = mk("label", "", "Price change: ");
    l2.append(priceIn, priceVal);
    bar.append(l1, l2, runBtn);
    host.append(bar);
  }

  if (tab.id === "data_quality") {
    const cleanBtn = mk("button", "btn pri", "Clean dataset safely");
    cleanBtn.style.marginBottom = "14px";
    cleanBtn.onclick = async () => {
      cleanBtn.disabled = true;
      cleanBtn.textContent = "Cleaning…";
      try {
        const res = await api(`/data-quality/clean?lang=${encodeURIComponent(lang)}`, { method: "POST" });
        toast(res.summary || "Dataset cleaned.");
        show(cur);
      } catch (e) {
        toast(e.message, true);
      } finally {
        cleanBtn.disabled = false;
      }
    };
    host.append(cleanBtn);
  }

  // 3. Interactive Chart(s)
  if (d.fig_json) {
    const pan = mk("div", "panel");
    plot(pan, d.fig_json);
    host.append(pan);
  } else if (d.charts_json) {
    const list = Array.isArray(d.charts_json) ? d.charts_json : Object.values(d.charts_json);
    if (list.length) {
      const pan = mk("div", "panel");
      list.forEach((c) => plot(pan, c));
      host.append(pan);
    }
  } else if (Array.isArray(d.cards) && d.cards.length) {
    // Render Overview KPI bar chart so Overview always has an interactive chart
    const avail = d.cards.filter((c) => c.available && c.format !== "percent");
    if (avail.length) {
      const pan = mk("div", "panel");
      const fig = {
        data: [{ type: "bar", x: avail.map((c) => c.label), y: avail.map((c) => c.value), marker: { color: "#0f7b8a" } }],
        layout: { title: "Key Financial Metrics" },
      };
      plot(pan, fig);
      host.append(pan);
    }
  }

  // 4. Tables / Lists
  if (Array.isArray(d.cards) && d.cards.length) {
    activeTableRows = d.cards.filter((c) => c.available !== false).map((c) => ({
      Metric: c.label,
      Value: c.value,
      Change_Pct: c.pct_change ?? "",
    }));
  }
  for (const [k, v] of Object.entries(d)) {
    if (Array.isArray(v) && v.length && !/charts|fig|cards/.test(k)) {
      renderTable(host, k, v);
    }
  }
}

function renderNav() {
  const side = $("#side-nav");
  const bot = $("#bottom-nav");
  side.replaceChildren();
  bot.replaceChildren();

  TABS.forEach((t, i) => {
    const b1 = mk("button", "nav-item" + (i === cur ? " active" : ""));
    b1.innerHTML = `${t.icon}<span>${t.label}</span>`;
    b1.onclick = () => show(i);
    side.append(b1);

    const b2 = mk("button", "nav-item" + (i === cur ? " active" : ""));
    b2.innerHTML = `${t.icon}<span>${t.label}</span>`;
    b2.onclick = () => show(i);
    bot.append(b2);
  });
}

function welcome() {
  $("#clear-btn").style.display = "none";
  const stage = mk("div", "center-stage");
  const w = mk("div", "empty-state");
  w.append(
    mk("h1", "", "Turn your business data into clear decisions."),
    mk("p", "", "Upload your CSV or Excel file to unlock executive summaries, profit leak detection, forecasts, and plain-language answers.")
  );
  const b = mk("label", "upload-drop-btn");
  b.innerHTML = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg><span>Upload CSV / Excel</span>';
  const inp = mk("input");
  inp.type = "file";
  inp.accept = ".csv,.xlsx,.xls";
  inp.hidden = true;
  inp.onchange = (e) => handleUpload(e.target.files[0]);
  b.append(inp);
  w.append(b);
  stage.append(w);
  $("#main").replaceChildren(stage);
}

async function show(i) {
  cur = i;
  renderNav();
  const main = $("#main");
  if (!ready) {
    welcome();
    return;
  }

  const card = mk("div", "loader-card");
  const iconWrap = mk("div", "note-anim");
  iconWrap.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>';
  const label = mk("div", "loader-label", NOTE_STEPS[0]);
  const dots = mk("div", "loader-dots");
  dots.innerHTML = "<span></span><span></span><span></span>";
  card.append(iconWrap, label, dots);
  main.replaceChildren(card, mk("div", "skel skel-chart"));

  const iv = startAnimatedStatus(label, NOTE_STEPS);

  try {
    const tab = TABS[i];
    const data = await api(withLang(tab.url));
    if (cur !== i) return;
    const host = mk("div");
    renderTabData(host, tab, data);
    main.replaceChildren(host);
  } catch (err) {
    toast(err.message || "Could not load this tab.", true);
    main.replaceChildren(mk("div", "empty-state", err.message));
  } finally {
    clearInterval(iv);
  }
}

function onDatasetLoaded(d) {
  ready = true;
  datasetName = d.dataset_name || "dataset.csv";
  $("#clear-btn").style.display = "flex";
  $("#sidebar-ds").textContent = datasetName;
  $("#top-ds").textContent = datasetName;
  toast(`Loaded ${datasetName}`);
  show(0);
}

async function handleUpload(file) {
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  try {
    const d = await api("/upload", { method: "POST", body: fd });
    onDatasetLoaded(d);
  } catch (err) {
    toast(err.message || "Upload failed.", true);
  }
}

$("#side-file-input").onchange = (e) => handleUpload(e.target.files[0]);

$("#clear-btn").onclick = async () => {
  try {
    await fetch(apiUrl(`/memory/clear?session_id=${encodeURIComponent(SID)}`), { method: "POST" });
  } catch (_) {}
  ready = false;
  datasetName = "dataset";
  activeTableRows = [];
  activePlotEl = null;
  $("#sidebar-ds").textContent = "Ready for your file";
  $("#top-ds").textContent = "";
  $("#side-file-input").value = "";
  $("#chat-log").replaceChildren();
  addChatRow("Hi! Ask me about your sales, profit, customers, or why something changed.", "ai");
  addStarterChips();
  welcome();
  toast("Cleared current session.");
};

/* Chat Assistant */
function addChatRow(text, who) {
  const row = mk("div", "msg-row " + who);
  const bubble = mk("div", "bubble", text);
  row.append(bubble);
  $("#chat-log").append(row);
  $("#chat-log").scrollTop = 1e9;
  return { row, bubble };
}

function addStarterChips() {
  const c = mk("div", "chips");
  ["Top 5 products by sales", "Which region makes most profit?", "Why did sales drop last month?"].forEach((q) => {
    const b = mk("button", "", q);
    b.onclick = () => askQuestion(q);
    c.append(b);
  });
  $("#chat-log").append(c);
}

async function askQuestion(q) {
  if (!q.trim()) return;
  if (!ready) {
    addChatRow("Upload a file or try the sample data first.", "ai");
    return;
  }
  $("#chat-log .chips")?.remove();
  $("#tip").classList.remove("show");
  addChatRow(q, "me");

  const { row, bubble } = addChatRow(NOTE_STEPS[0], "ai");
  const iv = startAnimatedStatus(bubble, NOTE_STEPS);

  try {
    const d = await api("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, session_id: SID, simple_mode: true }),
    });
    clearInterval(iv);
    const ansText = d.answer || d.error || "No answer available.";
    bubble.textContent = ansText;

    let ansPlot = null;
    if (d.fig_json) {
      ansPlot = plot(row, d.fig_json, false);
    }

    const meta = mk("div", "ans-meta");
    if (d.confidence) {
      meta.append(mk("span", "badge-pill", "Confidence: " + (d.confidence.level || d.confidence)));
    }
    const dlBtn = mk("button", "ans-dl-btn", "Download answer");
    dlBtn.onclick = async () => {
      dlBtn.disabled = true;
      dlBtn.textContent = "Preparing…";
      try {
        const txtBlob = new Blob([`Question: ${q}\n\nAnswer:\n${ansText}\n`], { type: "text/plain;charset=utf-8" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(txtBlob);
        a.download = makeFilename("answer", "txt");
        document.body.append(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(a.href), 1500);
        if (ansPlot) {
          await Plotly.downloadImage(ansPlot, {
            format: "png",
            width: 1000,
            height: 560,
            filename: makeFilename("answer_chart", "png").replace(/\.png$/, ""),
          });
        }
      } catch (e) {
        toast("Could not download answer.", true);
      } finally {
        dlBtn.disabled = false;
        dlBtn.textContent = "Download answer";
      }
    };
    meta.append(dlBtn);
    row.append(meta);

    if (d.code) {
      const det = mk("details", "code-box");
      det.append(mk("summary", "", "Show code"), mk("pre", "", d.code));
      row.append(det);
    }
  } catch (err) {
    clearInterval(iv);
    bubble.textContent = err.message || "Request failed.";
    toast(err.message || "Chat request failed.", true);
  } finally {
    $("#chat-log").scrollTop = 1e9;
  }
}

$("#chat-form").onsubmit = (e) => {
  e.preventDefault();
  const val = $("#chat-input").value;
  $("#chat-input").value = "";
  askQuestion(val);
};

$("#orb").onclick = () => {
  $("#chat").classList.toggle("open");
  if ($("#chat").classList.contains("open")) $("#chat-input").focus();
};
$("#chat-close").onclick = () => $("#chat").classList.remove("open");

setTimeout(() => {
  if (!$("#chat").classList.contains("open")) $("#tip").classList.add("show");
}, 2500);
setTimeout(() => $("#tip").classList.remove("show"), 9000);

addChatRow("Hi! Ask me about your sales, profit, customers, or why something changed.", "ai");
addStarterChips();
renderNav();

api("/health")
  .then((h) => {
    if (h.dataset_loaded) {
      ready = true;
      datasetName = h.dataset_name || "dataset.csv";
      $("#clear-btn").style.display = "flex";
      $("#sidebar-ds").textContent = datasetName;
      $("#top-ds").textContent = datasetName;
      show(0);
    } else {
      welcome();
    }
  })
  .catch(welcome);
