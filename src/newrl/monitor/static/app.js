const SECTION_ORDER = [
  "learning", "metric_episode", "metric_active", "reward_episode", "reward_active",
  "episode_native", "episode_prior", "eval_ema", "diagnostics", "performance",
  "memory", "timing", "timing_share", "endings", "other",
];
const SKIP_METRICS = new Set(["iteration", "env_frames", "time"]);

const state = {
  runs: [],
  selected: new Set(),
  series: {},
  names: [],
  hoverRun: null,
  hoverX: null,
  pinned: loadPins(),
  chartAxes: loadChartAxes(),
  openSections: new Set(["Pinned", "learning"]),
  loading: false,
  storage: { runs: {}, runs_bytes: null, filesystem: null },
  configs: {},
  colors: ["#6cb6ff", "#7ddea0", "#ffb86c", "#ff8b8b", "#d2a8ff", "#79e0d8", "#f2cc60"],
  a11y: loadAccessibility(),
};

const COLORBLIND_COLORS = ["#0072b2", "#e69f00", "#009e73", "#d55e00", "#cc79a7", "#56b4e9", "#f0e442"];

const $ = (id) => document.getElementById(id);
const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[char]));

async function api(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || response.statusText);
  return payload;
}

function page(name) {
  document.querySelectorAll(".page").forEach((node) => node.classList.toggle("active", node.id === name));
  document.querySelectorAll("nav button").forEach((node) => node.classList.toggle("active", node.dataset.page === name));
  if (name === "plots") loadPlots();
}

function setProgress(rootId, labelId, done, total, text) {
  const root = $(rootId);
  const ratio = total ? Math.max(0, Math.min(1, done / total)) : 0;
  const percent = Math.round(ratio * 100);
  root.hidden = false;
  root.querySelector(".progress").setAttribute("aria-valuenow", String(percent));
  root.querySelector(".progress > span").style.width = `${percent}%`;
  $(labelId).textContent = `${text} · ${percent}%`;
}

async function refreshRuns() {
  const payload = await api("/api/runs");
  state.runs = payload.runs;
  renderFleet();
  await renderCampaigns();
  await renderViews();
  if (document.getElementById("plots").classList.contains("active") && !state.selected.size) {
    await loadPlots();
  }
}

async function loadFleet() {
  setProgress("fleet-progress", "fleet-progress-label", 0, 1, "Finding runs");
  try {
    const index = await api("/api/run-index");
    const entries = index.runs || [];
    const total = entries.length + 2;
    const runs = [];
    setProgress("fleet-progress", "fleet-progress-label", 0, total, "Finding runs");
    await nextFrame();
    for (const [offset, entry] of entries.entries()) {
      setProgress("fleet-progress", "fleet-progress-label", offset, total, `Loading ${entry.run_id}`);
      runs.push(await api(`/api/runs/${entry.run_id}/status`));
      state.runs = runs;
      renderFleet();
      await nextFrame();
    }
    state.runs = runs;
    renderFleet();
    await renderCampaigns();
    await renderViews();
    setProgress("fleet-progress", "fleet-progress-label", entries.length + 1, total, "Loading disk usage");
    await refreshStorage(true);
  } catch (error) {
    $("run-rows").innerHTML = `<tr><td colspan="14" class="muted">${escapeHtml(error.message)}</td></tr>`;
  } finally {
    $("fleet-progress").hidden = true;
  }
}

async function refreshStorage(refresh) {
  const payload = await api(`/api/storage${refresh ? "?refresh=1" : ""}`);
  state.storage = {
    runs: Object.fromEntries((payload.runs || []).map((run) => [run.run_id, run.bytes])),
    runs_bytes: payload.runs_bytes,
    filesystem: payload.filesystem,
  };
  renderDiskStatus();
  renderFleet();
}

function formatBytes(value) {
  if (typeof value !== "number") return "";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let size = value;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${size >= 10 || unit === 0 ? size.toFixed(0) : size.toFixed(1)} ${units[unit]}`;
}

function renderDiskStatus() {
  const disk = state.storage.filesystem;
  if (!disk) {
    $("disk-status").textContent = "";
    return;
  }
  $("disk-status").textContent =
    `Runs ${formatBytes(state.storage.runs_bytes)} · free ${formatBytes(disk.free_bytes)} / ${formatBytes(disk.total_bytes)}`;
}

function filteredRuns() {
  const text = $("filter").value.trim().toLowerCase();
  const status = $("status-filter").value;
  return state.runs.filter((run) => {
    if (status && run.status !== status) return false;
    if (!text) return true;
    return [run.run_id, run.name, run.campaign, run.task, run.algo, ...(run.tags || [])]
      .filter(Boolean).join(" ").toLowerCase().includes(text);
  });
}

function renderFleet() {
  const visible = filteredRuns();
  const selectedVisible = visible.filter((run) => state.selected.has(run.run_id)).length;
  $("select-all-box").checked = visible.length > 0 && selectedVisible === visible.length;
  $("select-all-box").indeterminate = selectedVisible > 0 && selectedVisible < visible.length;
  $("delete-selected").disabled = state.selected.size === 0;
  $("delete-selected").textContent = state.selected.size ? `Delete selected (${state.selected.size})` : "Delete selected";
  $("run-rows").innerHTML = visible.map((run) => `
    <tr class="${state.selected.has(run.run_id) ? "selected" : ""}">
      <td><input type="checkbox" data-select="${escapeHtml(run.run_id)}" ${state.selected.has(run.run_id) ? "checked" : ""}></td>
      <td><a href="#plots" data-open="${escapeHtml(run.run_id)}">${escapeHtml(run.run_id)}</a><div class="muted">${escapeHtml(run.name || "")}</div></td>
      <td class="status-${escapeHtml(run.status)}">${escapeHtml(run.status)}</td>
      <td>${escapeHtml(run.campaign || "")}</td>
      <td>${escapeHtml(run.task || "")} <span class="muted">${escapeHtml(run.algo || "")}</span></td>
      <td>${escapeHtml(run.seed ?? "")}</td>
      <td>${escapeHtml(run.gpu ?? "")}</td>
      <td>${progressCell(run)}</td>
      <td>${escapeHtml(run.eta || "")}</td>
      <td>${run.age_s == null ? "" : escapeHtml(run.age_s) + "s"}</td>
      <td>${format(run.return)}</td>
      <td>${format(run.eval_success)}</td>
      <td>${formatBytes(state.storage.runs[run.run_id])}</td>
      <td><button data-watch="${escapeHtml(run.run_id)}">Watch</button></td>
    </tr>`).join("");
}

function format(value) {
  return typeof value === "number" ? value.toFixed(3) : "";
}

function progressCell(run) {
  if (run.progress == null && run.iteration == null) return "";
  const pct = run.progress == null ? null : Math.round(run.progress * 1000) / 10;
  const width = pct == null ? 0 : Math.max(0, Math.min(100, pct));
  const label = run.iterations
    ? `${run.iteration ?? 0} / ${run.iterations}${pct == null ? "" : ` · ${pct}%`}`
    : `${run.iteration ?? ""}`;
  const live = run.status === "live" || run.status === "stalled" ? " progress-live" : "";
  return `<div class="progress${live}"><span style="width:${width}%"></span></div><div class="progress-label">${escapeHtml(label)}</div>`;
}

function loadPins() {
  try {
    const saved = JSON.parse(localStorage.getItem("newrl.monitor.pins") || "[]");
    return new Set(Array.isArray(saved) && saved.length ? saved : ["learning/return"]);
  } catch (error) {
    return new Set(["learning/return"]);
  }
}

function savePins() {
  localStorage.setItem("newrl.monitor.pins", JSON.stringify([...state.pinned]));
}

function metricFilter() {
  return ($("metric-filter").value || "").trim().toLowerCase();
}

function sectionOf(name) {
  return name.includes("/") ? name.split("/")[0] : "other";
}

function matchesFilter(name) {
  const filter = metricFilter();
  return !filter || name.toLowerCase().includes(filter);
}

function flattenConfig(value, prefix, out) {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    Object.keys(value).sort().forEach((key) => {
      flattenConfig(value[key], prefix ? `${prefix}.${key}` : key, out);
    });
    return out;
  }
  out[prefix] = value;
  return out;
}

function formatConfigValue(value) {
  if (value === undefined) return "";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

function configRows() {
  const runIds = [...state.selected];
  const flats = Object.fromEntries(runIds.map((runId) => [runId, flattenConfig(state.configs[runId] || {}, "", {})]));
  const keys = [...new Set(runIds.flatMap((runId) => Object.keys(flats[runId])))].sort();
  const filter = ($("config-filter").value || "").trim().toLowerCase();
  const diffOnly = $("config-diff-only").checked;
  return keys.flatMap((key) => {
    if (filter && !key.toLowerCase().includes(filter)) return [];
    const values = runIds.map((runId) => formatConfigValue(flats[runId][key]));
    const differs = values.some((value) => value !== values[0]);
    if (diffOnly && runIds.length > 1 && !differs) return [];
    return [{ key, values, differs }];
  });
}

function nextFrame() {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}

function setPlotProgress(done, total, text) {
  setProgress("plot-progress", "plot-progress-label", done, total, text);
}

function clearPlotProgress() {
  $("plot-progress").hidden = true;
}

async function loadConfigs(onProgress) {
  const next = {};
  const runIds = [...state.selected];
  for (const [index, runId] of runIds.entries()) {
    if (state.configs[runId]) {
      next[runId] = state.configs[runId];
    } else {
      const detail = await api(`/api/runs/${runId}`);
      next[runId] = detail.config || {};
    }
    if (onProgress) onProgress(index + 1, runIds.length, `Loading config for ${runId}`);
    await nextFrame();
  }
  state.configs = next;
  renderConfigCompare();
}

function renderConfigCompare() {
  const runIds = [...state.selected];
  if (!runIds.length) {
    $("config-compare").innerHTML = "";
    return;
  }
  if (runIds.some((runId) => !state.configs[runId])) {
    $("config-compare").innerHTML = `<div class="muted">Loading config…</div>`;
    return;
  }
  const rows = configRows();
  if (!rows.length) {
    $("config-compare").innerHTML = `<div class="muted">${$("config-diff-only").checked && runIds.length > 1 ? "No config differences." : "No config keys match this filter."}</div>`;
    return;
  }
  $("config-compare").innerHTML = `<table>
    <thead><tr><th>Key</th>${runIds.map((runId) => `<th>${escapeHtml(runId)}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((row) => `<tr>
      <td class="key">${escapeHtml(row.key)}</td>
      ${row.values.map((value) => `<td class="${row.differs ? "diff" : ""}">${escapeHtml(value)}</td>`).join("")}
    </tr>`).join("")}</tbody>
  </table>`;
}

function groupedMetrics() {
  const groups = {};
  state.names.forEach((name) => {
    if (SKIP_METRICS.has(name) || !matchesFilter(name)) return;
    const section = sectionOf(name);
    (groups[section] ||= []).push(name);
  });
  return groups;
}

function visibleMetrics() {
  const groups = groupedMetrics();
  const names = new Set([...state.pinned].filter((name) => matchesFilter(name) && !SKIP_METRICS.has(name)));
  Object.entries(groups).forEach(([section, metrics]) => {
    if (metricFilter() || state.openSections.has(section)) {
      metrics.forEach((name) => names.add(name));
    }
  });
  return [...names];
}

function ensurePlotSelection() {
  if (state.selected.size) return;
  const live = state.runs.filter((run) => run.status === "live" || run.status === "stalled");
  const fallback = live.length ? live : state.runs.filter((run) => run.status === "finished").slice(0, 2);
  fallback.forEach((run) => state.selected.add(run.run_id));
}

async function loadPlots() {
  ensurePlotSelection();
  if (!state.selected.size) {
    clearPlotProgress();
    $("charts").innerHTML = `<div class="muted">Select one or more runs in Fleet.</div>`;
    $("plot-legend").innerHTML = "";
    $("config-compare").innerHTML = "";
    return;
  }
  const runCount = state.selected.size;
  const total = runCount + 1 + runCount;
  let done = 0;
  setPlotProgress(0, total, "Loading plots");
  await loadConfigs((loaded, count, text) => {
    done = loaded;
    setPlotProgress(done, total, text);
  });
  await loadSelectedSeries({
    start: done,
    total,
    onProgress(nextDone, nextTotal, text) {
      done = nextDone;
      setPlotProgress(done, nextTotal, text);
    },
  });
  clearPlotProgress();
}

async function loadSelectedSeries(progress) {
  if (state.loading || !state.selected.size) return;
  state.loading = true;
  const next = {};
  const names = new Set(state.names);
  const runIds = [...state.selected];
  const quiet = Boolean(progress && progress.quiet);
  const ownsProgress = !progress;
  let done = progress && !quiet ? progress.start : 0;
  let total = progress && !quiet ? progress.total : runIds.length + (state.names.length ? 0 : 1);
  const report = (text) => {
    if (quiet) return;
    if (progress) progress.onProgress(done, total, text);
    else setPlotProgress(done, total, text);
  };
  if (ownsProgress) setPlotProgress(0, total, "Loading plots");
  try {
    if (!state.names.length) {
      const first = runIds[0];
      report(`Reading metric names for ${first}`);
      const payload = await api(`/api/runs/${first}/metrics?keys=learning/return&max_points=2`);
      (payload.names || []).forEach((name) => names.add(name));
      state.names = [...names].sort();
      done += 1;
      report("Read metric names");
      await nextFrame();
    }
    const keys = visibleMetrics();
    const query = keys.length
      ? `keys=${encodeURIComponent(keys.join(","))}&max_points=800`
      : "keys=learning/return&max_points=800";
    for (const runId of runIds) {
      report(`Loading series for ${runId}`);
      const payload = await api(`/api/runs/${runId}/metrics?${query}`);
      next[runId] = payload.series;
      (payload.names || []).forEach((name) => names.add(name));
      done += 1;
      report(`Loaded series for ${runId}`);
      await nextFrame();
    }
  } catch (error) {
    $("charts").innerHTML = `<div class="muted">${escapeHtml(error.message)}</div>`;
    if (ownsProgress) clearPlotProgress();
    return;
  } finally {
    state.loading = false;
  }
  state.series = next;
  state.names = [...names].sort();
  if (quiet) {
    drawCharts();
    renderLegend();
    return;
  }
  drawCharts(false);
  const canvases = [...document.querySelectorAll("canvas.chart")];
  total += canvases.length;
  for (const [index, canvas] of canvases.entries()) {
    drawChart(canvas);
    done += 1;
    report(`Drawing charts ${index + 1}/${canvases.length}`);
    await nextFrame();
  }
  renderLegend();
  if (ownsProgress) clearPlotProgress();
}

function smooth(points, window) {
  if (window <= 1) return points;
  return points.map((point, index) => {
    const start = Math.max(0, index - window + 1);
    const slice = points.slice(start, index + 1).filter((item) => item[1] != null);
    const mean = slice.length ? slice.reduce((sum, item) => sum + item[1], 0) / slice.length : null;
    return [point[0], mean, ...point.slice(2)];
  });
}

function selectedAxes() {
  const chosen = [...document.querySelectorAll('input[name="x-axis"]:checked')].map((input) => input.value);
  if (chosen.includes("wall_time")) return ["wall_time"];
  return chosen.length ? chosen : ["env_frames"];
}

function applyAxisSelection(changed) {
  const wall = document.querySelector('input[name="x-axis"][value="wall_time"]');
  const frames = document.querySelector('input[name="x-axis"][value="env_frames"]');
  const iteration = document.querySelector('input[name="x-axis"][value="iteration"]');
  if (changed && changed.value === "wall_time" && changed.checked) {
    frames.checked = false;
    iteration.checked = false;
  } else if (changed && changed.value !== "wall_time" && changed.checked) {
    wall.checked = false;
  }
  if (![...document.querySelectorAll('input[name="x-axis"]:checked')].length) frames.checked = true;
}

function setSelectedAxes(axes) {
  const wanted = axes.includes("wall_time") ? ["wall_time"] : (axes.length ? axes : ["env_frames"]);
  document.querySelectorAll('input[name="x-axis"]').forEach((input) => {
    input.checked = wanted.includes(input.value);
  });
}

function axisValue(point, axis) {
  if (axis === "iteration") return point.length > 2 ? point[2] : null;
  if (axis === "wall_time") return point.length > 3 ? point[3] : null;
  return point[0];
}

function plotAxis(axes) {
  if (axes.includes("wall_time")) return "wall_time";
  if (axes.includes("env_frames")) return "env_frames";
  return "iteration";
}

function frameIterationMap(plotted) {
  const fits = [];
  plotted.forEach((item) => {
    const points = item.points.filter((point) => point[0] != null && point[2] != null);
    if (points.length < 2) return;
    const first = points[0];
    const last = points[points.length - 1];
    const delta = last[2] - first[2];
    if (!delta) return;
    const slope = (last[0] - first[0]) / delta;
    fits.push({ slope, intercept: first[0] - slope * first[2] });
  });
  if (!fits.length) return null;
  const { slope, intercept } = fits[0];
  const same = fits.every((fit) => (
    Math.abs(fit.slope - slope) <= Math.max(1e-6, Math.abs(slope) * 0.005)
    && Math.abs(fit.intercept - intercept) <= Math.max(1, Math.abs(slope))
  ));
  return same && slope ? { slope, intercept } : null;
}

function formatAxisTick(axis, value, log) {
  return axis === "wall_time" ? formatWall(value) : formatTick(value, log);
}

function loadChartAxes() {
  try {
    const saved = JSON.parse(localStorage.getItem("newrl.monitor.chartAxes") || "{}");
    return saved && typeof saved === "object" ? saved : {};
  } catch (error) {
    return {};
  }
}

function saveChartAxes() {
  localStorage.setItem("newrl.monitor.chartAxes", JSON.stringify(state.chartAxes));
}

function chartSettings(metric) {
  const current = state.chartAxes[metric] || {};
  return {
    xScale: current.xScale === "log" ? "log" : "linear",
    yScale: current.yScale === "log" ? "log" : "linear",
    xmin: current.xmin ?? "",
    xmax: current.xmax ?? "",
    ymin: current.ymin ?? "",
    ymax: current.ymax ?? "",
  };
}

function chartCard(metric) {
  const pinned = state.pinned.has(metric);
  const axes = chartSettings(metric);
  return `<article class="chart-card ${pinned ? "pinned" : ""}" data-chart="${escapeHtml(metric)}">
    <div class="chart-head">
      <span class="metric-name" title="${escapeHtml(metric)}">${escapeHtml(metric)}</span>
      <button data-pin="${escapeHtml(metric)}">${pinned ? "Unpin" : "Pin"}</button>
    </div>
    <div class="chart-axes">
      <label>X <select data-axis-field="xScale" data-metric="${escapeHtml(metric)}"><option value="linear" ${axes.xScale === "linear" ? "selected" : ""}>linear</option><option value="log" ${axes.xScale === "log" ? "selected" : ""}>log</option></select></label>
      <label>Y <select data-axis-field="yScale" data-metric="${escapeHtml(metric)}"><option value="linear" ${axes.yScale === "linear" ? "selected" : ""}>linear</option><option value="log" ${axes.yScale === "log" ? "selected" : ""}>log</option></select></label>
      <label>X min <input data-axis-field="xmin" data-metric="${escapeHtml(metric)}" value="${escapeHtml(axes.xmin)}"></label>
      <label>X max <input data-axis-field="xmax" data-metric="${escapeHtml(metric)}" value="${escapeHtml(axes.xmax)}"></label>
      <label>Y min <input data-axis-field="ymin" data-metric="${escapeHtml(metric)}" value="${escapeHtml(axes.ymin)}"></label>
      <label>Y max <input data-axis-field="ymax" data-metric="${escapeHtml(metric)}" value="${escapeHtml(axes.ymax)}"></label>
    </div>
    <canvas class="chart" data-metric="${escapeHtml(metric)}" width="720" height="300" role="img" aria-label="${escapeHtml(metric)}"></canvas>
  </article>`;
}

function chartCards(metrics) {
  return metrics.map(chartCard).join("");
}

function sectionBlock(name, metrics, open) {
  if (!metrics.length) return "";
  return `<section class="plot-section">
    <button class="section-head" data-section="${escapeHtml(name)}">${open ? "▾" : "▸"} ${escapeHtml(name)} <span class="muted">${metrics.length}</span></button>
    ${open ? `<div class="chart-grid">${chartCards(metrics)}</div>` : ""}
  </section>`;
}

function drawCharts(paint = true) {
  if (!state.names.length) {
    $("charts").innerHTML = `<div class="muted">No metrics for the selected runs yet.</div>`;
    return;
  }
  const groups = groupedMetrics();
  const pinned = [...state.pinned].filter((name) => matchesFilter(name) && state.names.includes(name));
  const filterOpen = Boolean(metricFilter());
  let html = sectionBlock("Pinned", pinned, state.openSections.has("Pinned") || filterOpen);
  const sections = [...SECTION_ORDER, ...Object.keys(groups).filter((name) => !SECTION_ORDER.includes(name)).sort()];
  sections.forEach((section) => {
    const metrics = (groups[section] || []).filter((name) => !state.pinned.has(name));
    html += sectionBlock(section, metrics, filterOpen || state.openSections.has(section));
  });
  const next = html || `<div class="muted">No metrics match this filter.</div>`;
  const currentMetrics = [...document.querySelectorAll("canvas.chart")].map((canvas) => canvas.dataset.metric).join("\n");
  const nextMetrics = [...next.matchAll(/<canvas class="chart" data-metric="([^"]+)"/g)].map((match) => match[1]).join("\n");
  if (currentMetrics && currentMetrics === nextMetrics) {
    if (paint) document.querySelectorAll("canvas.chart").forEach((canvas) => drawChart(canvas));
    return;
  }
  $("charts").innerHTML = next;
  if (paint) document.querySelectorAll("canvas.chart").forEach((canvas) => drawChart(canvas));
}

function togglePin(metric) {
  if (state.pinned.has(metric)) state.pinned.delete(metric);
  else state.pinned.add(metric);
  savePins();
  loadSelectedSeries();
}

function toggleSection(section) {
  if (state.openSections.has(section)) state.openSections.delete(section);
  else state.openSections.add(section);
  if (state.openSections.has(section)) loadSelectedSeries();
  else drawCharts();
}

function loadAccessibility() {
  try {
    const saved = JSON.parse(localStorage.getItem("newrl.monitor.a11y") || "{}");
    return {
      font: Number(saved.font) || 15,
      line: Number(saved.line) || 2.5,
      contrast: Boolean(saved.contrast),
      colorblind: Boolean(saved.colorblind),
      grid: saved.grid !== false,
    };
  } catch (error) {
    return { font: 15, line: 2.5, contrast: false, colorblind: false, grid: true };
  }
}

function chartColors() {
  return state.a11y.colorblind ? COLORBLIND_COLORS : state.colors;
}

function applyAccessibility() {
  $("a11y-font").value = String(state.a11y.font);
  $("a11y-line").value = String(state.a11y.line);
  $("a11y-contrast").checked = state.a11y.contrast;
  $("a11y-colorblind").checked = state.a11y.colorblind;
  $("a11y-grid").checked = state.a11y.grid;
  document.body.classList.toggle("high-contrast", state.a11y.contrast);
  localStorage.setItem("newrl.monitor.a11y", JSON.stringify(state.a11y));
  renderLegend();
  if (document.getElementById("plots").classList.contains("active")) {
    document.querySelectorAll("canvas.chart").forEach((canvas) => drawChart(canvas));
  }
}

function sizeCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(320, Math.round(canvas.clientWidth || 720));
  const height = Math.max(220, Math.round(canvas.clientHeight || 300));
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { ctx, width, height };
}

function drawChart(canvas) {
  const metric = canvas.dataset.metric;
  const axes = selectedAxes();
  const axis = plotAxis(axes);
  const dual = axes.includes("env_frames") && axes.includes("iteration");
  const { ctx, width, height } = sizeCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const font = state.a11y.font;
  const pad = {
    l: Math.max(64, font * 4.4),
    r: 18,
    t: dual ? Math.max(36, font * 2.6) : 18,
    b: Math.max(52, font * 3.1),
  };
  const window = Math.max(1, Number($("smooth").value) || 1);
  const colors = chartColors();
  const plotted = [...state.selected].map((runId, index) => ({
    runId,
    color: colors[index % colors.length],
    points: smooth((state.series[runId] || {})[metric] || [], window).filter((point) => point[1] != null && axisValue(point, axis) != null),
  }));
  const xs = plotted.flatMap((item) => item.points.map((point) => axisValue(point, axis)));
  const ys = plotted.flatMap((item) => item.points.map((point) => point[1]));
  ctx.font = `${font}px ui-sans-serif, system-ui, sans-serif`;
  if (!xs.length) {
    ctx.fillStyle = state.a11y.contrast ? "#ffffff" : "#d5dee8";
    ctx.fillText(state.selected.size ? "No points for this metric yet." : "Select one or more runs.", 20, 30);
    return;
  }
  const settings = chartSettings(metric);
  const xLog = settings.xScale === "log";
  const yLog = settings.yScale === "log";
  const plotXs = xLog ? xs.filter((value) => value > 0) : xs;
  const plotYs = yLog ? ys.filter((value) => value > 0) : ys;
  if (!plotXs.length || !plotYs.length) {
    ctx.fillStyle = state.a11y.contrast ? "#ffffff" : "#d5dee8";
    ctx.fillText("Log scale needs positive values.", 20, 30);
    return;
  }
  const xmin = positiveOr(settings.xmin, Math.min(...plotXs), xLog);
  const xmax = positiveOr(settings.xmax, Math.max(...plotXs), xLog);
  const ymin = positiveOr(settings.ymin, Math.min(...plotYs), yLog);
  const ymax = positiveOr(settings.ymax, Math.max(...plotYs), yLog);
  const xOf = (x) => pad.l + scaleRatio(x, xmin, xmax, xLog) * (width - pad.l - pad.r);
  const yOf = (y) => height - pad.b - scaleRatio(y, ymin, ymax, yLog) * (height - pad.t - pad.b);
  const xFrom = (pixel) => unscaleRatio((pixel - pad.l) / (width - pad.l - pad.r), xmin, xmax, xLog);
  const mapping = dual ? frameIterationMap(plotted) : null;

  const xTicks = axisTicks(xmin, xmax, xLog, 5);
  const yTicks = axisTicks(ymin, ymax, yLog, 5);
  const label = state.a11y.contrast ? "#ffffff" : "#d5dee8";
  const grid = state.a11y.contrast ? "#6d7d8f" : "#2f3b48";
  const axisColor = state.a11y.contrast ? "#ffffff" : "#8ea0b3";
  ctx.font = `${font}px ui-sans-serif, system-ui, sans-serif`;
  ctx.lineWidth = 1;
  if (state.a11y.grid) {
    ctx.strokeStyle = grid;
    xTicks.forEach((tick) => {
      const x = xOf(tick);
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, height - pad.b);
      ctx.stroke();
    });
    yTicks.forEach((tick) => {
      const y = yOf(tick);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(width - pad.r, y);
      ctx.stroke();
    });
  }
  ctx.strokeStyle = axisColor;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, height - pad.b);
  ctx.lineTo(width - pad.r, height - pad.b);
  ctx.stroke();
  ctx.fillStyle = label;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  yTicks.forEach((tick) => ctx.fillText(formatTick(tick, yLog), pad.l - 8, yOf(tick)));
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  xTicks.forEach((tick) => ctx.fillText(formatAxisTick(axis, tick, xLog), xOf(tick), height - pad.b + 8));
  ctx.fillText(axis, (pad.l + width - pad.r) / 2, height - pad.b + 8 + font + 2);
  if (dual && mapping) {
    ctx.strokeStyle = axisColor;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t);
    ctx.lineTo(width - pad.r, pad.t);
    ctx.stroke();
    const iterMin = (xmin - mapping.intercept) / mapping.slope;
    const iterMax = (xmax - mapping.intercept) / mapping.slope;
    const iterTicks = axisTicks(Math.min(iterMin, iterMax), Math.max(iterMin, iterMax), false, 5);
    ctx.fillStyle = label;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    iterTicks.forEach((tick) => {
      const frames = mapping.intercept + mapping.slope * tick;
      if (frames < Math.min(xmin, xmax) || frames > Math.max(xmin, xmax)) return;
      const x = xOf(frames);
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t - 4);
      ctx.stroke();
      ctx.fillText(formatTick(tick, false), x, pad.t - 6);
    });
    ctx.fillText("iteration", (pad.l + width - pad.r) / 2, Math.max(12, pad.t - font - 8));
  } else if (dual) {
    ctx.fillStyle = label;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("iteration labels need matching env_frames per iteration", pad.l, 4);
  }
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";

  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.l, pad.t, width - pad.l - pad.r, height - pad.t - pad.b);
  ctx.clip();
  plotted.forEach((item) => {
    const dim = state.hoverRun && state.hoverRun !== item.runId;
    ctx.strokeStyle = item.color;
    ctx.globalAlpha = dim ? 0.2 : 1;
    ctx.lineWidth = state.hoverRun === item.runId ? state.a11y.line + 1 : state.a11y.line;
    ctx.beginPath();
    let started = false;
    item.points.forEach((point) => {
      const rawX = axisValue(point, axis);
      const rawY = point[1];
      if ((xLog && rawX <= 0) || (yLog && rawY <= 0)) {
        started = false;
        return;
      }
      const x = xOf(rawX);
      const y = yOf(rawY);
      if (!started) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      started = true;
    });
    ctx.stroke();
    ctx.globalAlpha = 1;
  });
  ctx.restore();

  if (state.hoverX != null) {
    const x = xOf(state.hoverX);
    ctx.strokeStyle = "#93a0ad";
    ctx.beginPath();
    ctx.moveTo(x, pad.t);
    ctx.lineTo(x, height - pad.b);
    ctx.stroke();
  }
  canvas._map = { xmin, xmax, ymin, ymax, pad, width, height, axis, axes, plotted, xOf, yOf, xFrom, metric };
  canvas.onmousemove = onChartMove;
  canvas.onmouseleave = onChartLeave;
}

function numberOr(value, fallback) {
  const number = Number(value);
  return value === "" || Number.isNaN(number) ? fallback : number;
}

function positiveOr(value, fallback, log) {
  const number = numberOr(value, fallback);
  return log && number <= 0 ? fallback : number;
}

function scaleRatio(value, min, max, log) {
  if (!log) return (value - min) / ((max - min) || 1);
  const low = Math.log10(min);
  const high = Math.log10(max);
  return (Math.log10(value) - low) / ((high - low) || 1);
}

function unscaleRatio(ratio, min, max, log) {
  if (!log) return min + ratio * (max - min);
  const low = Math.log10(min);
  const high = Math.log10(max);
  return 10 ** (low + ratio * (high - low));
}

function axisTicks(min, max, log, count) {
  if (log) {
    const ticks = [];
    const start = Math.floor(Math.log10(min));
    const end = Math.ceil(Math.log10(max));
    for (let exp = start; exp <= end; exp += 1) {
      [1, 2, 5].forEach((mant) => {
        const value = mant * 10 ** exp;
        if (value >= min * 0.999 && value <= max * 1.001) ticks.push(value);
      });
    }
    return ticks.length ? ticks : [min, max];
  }
  const span = max - min || 1;
  const raw = span / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const residual = raw / mag;
  const step = residual >= 5 ? 5 * mag : residual >= 2 ? 2 * mag : mag;
  const start = Math.ceil((min - step * 1e-9) / step) * step;
  const ticks = [];
  for (let value = start; value <= max + step * 1e-9; value += step) ticks.push(Number(value.toPrecision(12)));
  return ticks.length ? ticks : [min, max];
}

function formatTick(value, log) {
  if (!Number.isFinite(value)) return "";
  const abs = Math.abs(value);
  if (log && (abs >= 1000 || (abs > 0 && abs < 0.01))) return value.toExponential(0);
  if (abs >= 1e9) return `${trimNumber(value / 1e9)}B`;
  if (abs >= 1e6) return `${trimNumber(value / 1e6)}M`;
  if (abs >= 1e3) return `${trimNumber(value / 1e3)}k`;
  if (abs >= 100) return value.toFixed(0);
  if (abs >= 1) return trimNumber(value);
  if (abs === 0) return "0";
  return trimNumber(value);
}

function trimNumber(value) {
  return String(Number(value.toPrecision(3)));
}

function formatWall(seconds) {
  if (!Number.isFinite(seconds)) return "";
  if (seconds < 120) return `${trimNumber(seconds)}s`;
  if (seconds < 7200) return `${trimNumber(seconds / 60)}m`;
  return `${trimNumber(seconds / 3600)}h`;
}

function renderLegend() {
  const colors = chartColors();
  $("plot-legend").innerHTML = [...state.selected].map((runId, index) =>
    `<span class="legend-item ${state.hoverRun && state.hoverRun !== runId ? "dim" : ""}" data-hover="${escapeHtml(runId)}" style="color:${colors[index % colors.length]}">${escapeHtml(runId)}</span>`
  ).join("");
}

async function showDetail(runId) {
  const detail = await api(`/api/runs/${runId}`);
  const notes = (detail.notes || []).map((note) =>
    `<div><span class="muted">${escapeHtml(note.time)} ${escapeHtml(note.author)}</span> ${escapeHtml(note.text)}</div>`
  ).join("");
  const evals = (detail.evaluations || []).map((item) => {
    const videos = (item.videos || []).map((video) =>
      `<a href="/media/${encodeURI(video.path)}" target="_blank" rel="noreferrer">${escapeHtml(video.name)}</a>`
    ).join(" ");
    return `<div>eval ${escapeHtml(item.iteration)} ${escapeHtml(item.actor)}: success=${format(item.success_rate)} return=${format(item.return)} ${videos}</div>`;
  }).join("");
  $("run-detail").innerHTML = `
    <div class="card">
      <strong>${escapeHtml(detail.run_id)}</strong> ${escapeHtml(detail.status)}
      <div class="muted">${escapeHtml(detail.directory)}</div>
      <div>tags: ${escapeHtml((detail.tags || []).join(", ") || "none")}</div>
      <div>seed: ${escapeHtml(detail.seed ?? "none")} · checkpoint: ${escapeHtml(detail.checkpoint ?? "none")} · parent: ${escapeHtml(detail.parent_run || "none")}</div>
      <div class="muted">code: ${escapeHtml(JSON.stringify(detail.code || {}))}</div>
      ${evals || "<div class='muted'>No evaluations yet.</div>"}
      <div>${notes || "<div class='muted'>No notes yet.</div>"}</div>
      <textarea id="note-text" placeholder="Add a note"></textarea>
      <button id="save-note">Save note</button>
      <button id="edit-tags">Edit tags</button>
      <button id="edit-campaign">Set campaign</button>
    </div>`;
  $("save-note").onclick = async () => {
    await api(`/api/runs/${runId}/notes`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: $("note-text").value, author: "user" }) });
    showDetail(runId);
  };
  $("edit-tags").onclick = async () => {
    const tags = prompt("Tags, comma separated", (detail.tags || []).join(","));
    if (tags == null) return;
    await api(`/api/runs/${runId}/tags`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ tags: tags.split(",") }) });
    refreshRuns();
    showDetail(runId);
  };
  $("edit-campaign").onclick = async () => {
    const campaign = prompt("Campaign", detail.campaign || "");
    if (campaign == null) return;
    await api(`/api/runs/${runId}/campaign`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ campaign }) });
    refreshRuns();
    showDetail(runId);
  };
}

async function renderCampaigns() {
  const catalog = await api("/api/campaigns");
  const groups = {};
  state.runs.forEach((run) => {
    const key = run.campaign || "(ungrouped)";
    (groups[key] ||= []).push(run);
  });
  $("campaign-list").innerHTML = Object.entries(groups).map(([name, runs]) => {
    const record = catalog[name] || {};
    const notes = (record.notes || []).map((note) => `<div>${escapeHtml(note.text)}</div>`).join("");
    const bySeed = {};
    runs.forEach((run) => {
      const seed = run.seed ?? "?";
      (bySeed[seed] ||= []).push(run);
    });
    const seeds = Object.entries(bySeed).map(([seed, items]) => {
      const values = items.map((item) => item.eval_success ?? item.return).filter((value) => typeof value === "number");
      if (!values.length) return `seed ${escapeHtml(seed)}: ${items.length} runs`;
      const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
      return `seed ${escapeHtml(seed)}: mean ${mean.toFixed(3)} range ${Math.min(...values).toFixed(3)}–${Math.max(...values).toFixed(3)}`;
    }).join("<br>");
    return `<div class="card">
      <strong>${escapeHtml(record.title || name)}</strong> <span class="muted">${runs.length} runs</span>
      <div>${escapeHtml(record.conclusion || "")}</div>
      <div>${notes}</div>
      <div>${seeds}</div>
      <div>${runs.map((run) => `${escapeHtml(run.run_id)} ${escapeHtml(run.status)} ${format(run.eval_success ?? run.return)}`).join("<br>")}</div>
    </div>`;
  }).join("");
}

async function renderViews() {
  const views = await api("/api/views");
  $("view-list").innerHTML = `<option value="">Saved views</option>` + Object.values(views).map((view) =>
    `<option value="${escapeHtml(view.id)}">${escapeHtml(view.id)}</option>`
  ).join("");
}

async function watch(runId) {
  try {
    const session = await api(`/api/runs/${runId}/watch`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    $("watch-status").innerHTML = `Watching ${escapeHtml(session.run_id)} · <a href="${escapeHtml(session.url)}" target="_blank" rel="noreferrer">${escapeHtml(session.url)}</a> · <button id="stop-watch">Stop</button>`;
    $("stop-watch").onclick = async () => {
      await api("/api/watch", { method: "DELETE" });
      $("watch-status").textContent = "";
    };
    window.open(session.url, "_blank");
  } catch (error) {
    $("watch-status").textContent = error.message;
  }
}

function onChartMove(event) {
  const canvas = event.currentTarget;
  const map = canvas._map;
  if (!map) return;
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * (map.width / rect.width);
  const y = (event.clientY - rect.top) * (map.height / rect.height);
  state.hoverX = map.xFrom(x);
  let best = null;
  let bestDist = Infinity;
  let tip = "";
  map.plotted.forEach((item) => {
    item.points.forEach((point) => {
      const dx = map.xOf(axisValue(point, map.axis)) - x;
      const dy = map.yOf(point[1]) - y;
      const dist = dx * dx + dy * dy;
      if (dist < bestDist) {
        bestDist = dist;
        best = item.runId;
        const readings = (map.axes || [map.axis]).map((name) => {
          const value = axisValue(point, name);
          return value == null ? null : `${name}=${name === "wall_time" ? formatWall(value) : value.toFixed(1)}`;
        }).filter(Boolean);
        tip = `${item.runId}  ${readings.join("  ")}  y=${point[1].toFixed(3)}`;
      }
    });
  });
  state.hoverRun = best;
  $("tooltip").textContent = tip;
  document.querySelectorAll("canvas.chart").forEach((item) => drawChart(item));
  renderLegend();
}

function onChartLeave() {
  state.hoverX = null;
  state.hoverRun = null;
  $("tooltip").textContent = "";
  document.querySelectorAll("canvas.chart").forEach((item) => drawChart(item));
  renderLegend();
}

document.querySelectorAll("nav button").forEach((button) => {
  button.onclick = () => page(button.dataset.page);
});
$("filter").oninput = renderFleet;
$("status-filter").onchange = renderFleet;
$("select-all").onclick = () => selectVisible(true);
$("deselect-all").onclick = () => {
  state.selected.clear();
  renderFleet();
  if (document.getElementById("plots").classList.contains("active")) loadPlots();
};
$("select-all-box").onchange = () => selectVisible($("select-all-box").checked);
$("delete-selected").onclick = () => deleteSelected();
$("accessibility-toggle").onclick = () => {
  $("accessibility-panel").hidden = !$("accessibility-panel").hidden;
};
["a11y-font", "a11y-line", "a11y-contrast", "a11y-colorblind", "a11y-grid"].forEach((id) => {
  $(id).onchange = () => {
    state.a11y = {
      font: Number($("a11y-font").value),
      line: Number($("a11y-line").value),
      contrast: $("a11y-contrast").checked,
      colorblind: $("a11y-colorblind").checked,
      grid: $("a11y-grid").checked,
    };
    applyAccessibility();
  };
});
$("config-diff-only").onchange = renderConfigCompare;
$("config-filter").oninput = renderConfigCompare;
$("metric-filter").oninput = () => loadSelectedSeries();
$("smooth").onchange = () => drawCharts();
document.querySelectorAll('input[name="x-axis"]').forEach((input) => {
  input.onchange = () => {
    applyAxisSelection(input);
    drawCharts();
  };
});
$("charts").onclick = (event) => {
  const pin = event.target.closest("[data-pin]");
  const section = event.target.closest("[data-section]");
  if (pin) togglePin(pin.dataset.pin);
  if (section) toggleSection(section.dataset.section);
};
$("charts").onchange = (event) => updateChartAxis(event.target);
$("charts").oninput = (event) => {
  if (event.target.matches("input[data-axis-field]")) updateChartAxis(event.target);
};

function updateChartAxis(field) {
  if (!field || !field.dataset.axisField) return;
  const metric = field.dataset.metric;
  const settings = chartSettings(metric);
  settings[field.dataset.axisField] = field.value;
  state.chartAxes[metric] = settings;
  saveChartAxes();
  const canvas = document.querySelector(`article[data-chart="${CSS.escape(metric)}"] canvas.chart`);
  if (canvas) drawChart(canvas);
}
$("save-view").onclick = async () => {
  const view = await api("/api/views", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      runs: [...state.selected],
      metrics: [...state.pinned],
      pinned: [...state.pinned],
      open_sections: [...state.openSections],
      x_axes: selectedAxes(),
      chart_axes: state.chartAxes,
      config_diff_only: $("config-diff-only").checked,
    }),
  });
  await renderViews();
  $("view-list").value = view.id;
};
$("view-list").onchange = async () => {
  const id = $("view-list").value;
  if (!id) return;
  const view = await api(`/api/views/${id}`);
  state.selected = new Set(view.runs || []);
  setSelectedAxes(view.x_axes || (view.x_axis === "2" ? ["iteration"] : ["env_frames"]));
  $("config-diff-only").checked = view.config_diff_only !== false;
  if (view.chart_axes) {
    state.chartAxes = view.chart_axes;
    saveChartAxes();
  }
  const pinned = view.pinned || view.metrics || (view.metric ? [view.metric] : ["learning/return"]);
  state.pinned = new Set(pinned);
  savePins();
  if (view.open_sections) state.openSections = new Set(view.open_sections);
  page("plots");
};
$("run-rows").onclick = async (event) => {
  const select = event.target.closest("[data-select]");
  const open = event.target.closest("[data-open]");
  const watchButton = event.target.closest("[data-watch]");
  if (select) {
    if (select.checked) state.selected.add(select.dataset.select);
    else state.selected.delete(select.dataset.select);
    renderFleet();
    if (document.getElementById("plots").classList.contains("active")) loadPlots();
  }
  if (open) {
    event.preventDefault();
    state.selected.add(open.dataset.open);
    page("plots");
    await showDetail(open.dataset.open);
  }
  if (watchButton) watch(watchButton.dataset.watch);
};

function selectVisible(checked) {
  const visible = filteredRuns();
  if (checked) visible.forEach((run) => state.selected.add(run.run_id));
  else visible.forEach((run) => state.selected.delete(run.run_id));
  renderFleet();
  if (document.getElementById("plots").classList.contains("active")) loadPlots();
}

async function deleteSelected() {
  const chosen = state.runs.filter((run) => state.selected.has(run.run_id));
  if (!chosen.length) return;
  const blocked = chosen.filter((run) => run.status === "live" || run.status === "stalled");
  const deletable = chosen.filter((run) => run.status !== "live" && run.status !== "stalled");
  if (!deletable.length) {
    alert("Stop training before deleting the selected runs.");
    return;
  }
  const bytes = deletable.reduce((sum, run) => sum + (state.storage.runs[run.run_id] || 0), 0);
  const skipped = blocked.length ? ` ${blocked.length} live or stalled run(s) will be kept.` : "";
  if (!confirm(`Delete ${deletable.length} selected run(s) (${formatBytes(bytes)}) and their evaluations?${skipped}`)) return;
  const failed = [];
  for (const run of deletable) {
    try {
      await api(`/api/runs/${run.run_id}`, { method: "DELETE" });
      state.selected.delete(run.run_id);
    } catch (error) {
      failed.push(`${run.run_id}: ${error.message}`);
    }
  }
  await refreshRuns();
  await refreshStorage(true);
  if (failed.length) alert(failed.join("\n"));
}
$("plot-legend").onmouseover = (event) => {
  const item = event.target.closest("[data-hover]");
  state.hoverRun = item ? item.dataset.hover : null;
  document.querySelectorAll("canvas.chart").forEach((canvas) => drawChart(canvas));
  renderLegend();
};

applyAccessibility();
loadFleet();
setInterval(refreshRuns, 3000);
setInterval(() => refreshStorage(false), 30000);
setInterval(() => {
  if (document.getElementById("plots").classList.contains("active") && state.selected.size) loadSelectedSeries({ quiet: true });
}, 4000);
