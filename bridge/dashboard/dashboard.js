"use strict";

const $ = (name) => document.getElementById(name);
const PALETTE = { FIFO: "#60a5fa", SPT: "#2dd4bf", EDD: "#a78bfa", PPO: "#f6ba58" };
const STATES = { Processing: "process", Setup: "setup", Down: "down", Idle: "idle" };
const METRICS = [
  ["makespan", "Makespan", ""],
  ["total_tardiness", "Total tardiness", ""],
  ["mean_flow_time", "Mean flow time", ""],
  ["mean_tardiness", "Mean tardiness", ""],
  ["overall_machine_utilization", "Overall utilization", "%"],
];
const number = (value, digits = 2) =>
  typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
const isNumber = (value) => typeof value === "number" && Number.isFinite(value);
const set = (id, value) => { $(id).textContent = value; };
const node = (tag, text, className) => {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
};
const empty = (target, message) => target.replaceChildren(node("p", message, "empty"));
const scenarioOf = (item) => item?.configuration?.scenario || {};
const scenarioName = (item) => {
  const s = scenarioOf(item);
  const flags = [];
  if (s.breakdown) flags.push("Breakdown");
  if (s.processing_time_uncertainty > 0) flags.push("Uncertainty");
  if (s.setup) flags.push("Setup");
  return flags.length ? flags.join(" + ") : "Standard";
};
const stable = (value) => {
  if (Array.isArray(value)) return value.map(stable);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(Object.keys(value).sort().map((key) => [key, stable(value[key])]));
  }
  return value;
};
// A scenario ID is a label, not a simulation parameter. Every other field must match.
const scenarioKey = (item) => {
  const { scenario_id, ...settings } = scenarioOf(item);
  return JSON.stringify(stable(settings));
};
const statusOf = (item) => item?.end_reason || item?.status || "waiting";
const eventTime = (event) => isNumber(event.time) ? event.time
  : isNumber(event.simulation_time) ? event.simulation_time : null;
const natural = (a, b) => a.localeCompare(b, undefined, { numeric: true });

let index = { sessions: [], runs: [] };
let current = null;
let selectedId = "";
let following = true;
let comparison = [];
let serverOnline = false;

function chart(canvas, series, xCaption, placeholder) {
  const bounds = canvas.getBoundingClientRect();
  const width = Math.max(180, Math.floor(bounds.width));
  const height = Math.max(100, Math.floor(bounds.height));
  const scale = window.devicePixelRatio || 1;
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  ctx.font = "11px system-ui";
  ctx.fillStyle = "#95a8bc";
  const points = series.flatMap((line) => line.points).filter((p) => isNumber(p.x) && isNumber(p.y));
  if (!points.length) {
    ctx.fillText(placeholder, 12, 24);
    return;
  }
  const pad = { left: 47, top: 16, right: 14, bottom: 36 };
  const xMin = Math.min(0, ...points.map((p) => p.x));
  const xMax = Math.max(xMin + 1, ...points.map((p) => p.x));
  const yMin = Math.min(0, ...points.map((p) => p.y));
  const yMax = Math.max(yMin + 0.001, ...points.map((p) => p.y));
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const x = (v) => pad.left + (v - xMin) / (xMax - xMin) * plotW;
  const y = (v) => pad.top + (yMax - v) / (yMax - yMin) * plotH;
  ctx.strokeStyle = "#304153";
  for (let i = 0; i <= 4; i++) {
    const value = yMin + (yMax - yMin) * i / 4;
    const at = y(value);
    ctx.beginPath(); ctx.moveTo(pad.left, at); ctx.lineTo(width - pad.right, at); ctx.stroke();
    ctx.fillStyle = "#95a8bc"; ctx.textAlign = "right";
    ctx.fillText(number(value, Math.abs(yMax - yMin) < 2 ? 3 : 1), pad.left - 6, at + 4);
    const xValue = xMin + (xMax - xMin) * i / 4;
    ctx.textAlign = "center"; ctx.fillText(number(xValue, 0), x(xValue), height - 19);
  }
  ctx.textAlign = "center"; ctx.fillText(xCaption, pad.left + plotW / 2, height - 4);
  for (const line of series) {
    const valid = line.points.filter((p) => isNumber(p.x) && isNumber(p.y));
    if (!valid.length) continue;
    ctx.strokeStyle = line.color; ctx.fillStyle = line.color; ctx.lineWidth = 2;
    ctx.beginPath();
    valid.forEach((p, i) => i ? ctx.lineTo(x(p.x), y(p.y)) : ctx.moveTo(x(p.x), y(p.y)));
    ctx.stroke();
    const last = valid[valid.length - 1];
    ctx.beginPath(); ctx.arc(x(last.x), y(last.y), 3, 0, 2 * Math.PI); ctx.fill();
  }
}

function bars(target, entries, { suffix = "", fixed = null, digits = 2 } = {}) {
  target.replaceChildren();
  const valid = entries.filter((entry) => isNumber(entry.value));
  if (!valid.length) { empty(target, "No recorded values yet."); return; }
  const max = fixed || Math.max(...valid.map((entry) => entry.value), 0.001);
  for (const entry of valid) {
    const row = node("div", undefined, "bar-row");
    const track = node("div", undefined, "bar-track");
    const fill = node("div", undefined, "bar-fill");
    fill.style.width = Math.min(100, Math.max(0, entry.value / max * 100)) + "%";
    if (entry.color) fill.style.backgroundColor = entry.color;
    track.append(fill);
    row.append(node("span", entry.label, "bar-label"), track,
      node("span", number(entry.value, digits) + suffix, "bar-value"));
    target.append(row);
  }
}

function machineTimeline(run) {
  $("machines").replaceChildren();
  $("gantt").replaceChildren();
  if (!run) { empty($("gantt"), "Waiting for a simulation run."); return; }
  if (run.trace_truncated) { empty($("gantt"), "Trace limit reached; complete timeline is unavailable."); return; }
  const states = new Map();
  const count = scenarioOf(run).machine_count || 0;
  for (let i = 1; i <= count; i++) states.set("M" + i, {
    mode: "Idle", job: "", start: 0, previous: null, spans: [],
  });
  if (!states.size) { empty($("gantt"), "No machine configuration."); return; }
  const end = Math.max(0, run.current_time || 0);
  const spanEnd = (state, time) => {
    if (time > state.start && state.mode !== "Idle") {
      state.spans.push({ start: state.start, end: time, mode: state.mode, job: state.job });
    }
  };
  const change = (state, time, mode, job = "") => {
    spanEnd(state, time);
    state.mode = mode; state.start = time; state.job = job;
  };
  let missingTimes = false;
  const events = run.events || [];
  // Preserve source ordering for events with the same timestamp.
  const ordered = events.map((event, i) => ({ event, i, time: eventTime(event) }))
    .sort((a, b) => (a.time ?? Infinity) - (b.time ?? Infinity) || a.i - b.i);
  for (const { event, time } of ordered) {
    const state = states.get(event.machine_id);
    if (!state) continue;
    if (time === null) { missingTimes = true; continue; }
    switch (event.event) {
      case "operation_started":
      case "setup_started": {
        const mode = event.event === "operation_started" ? "Processing" : "Setup";
        if (state.mode === "Down") state.previous = { mode, job: event.job_id || "" };
        else change(state, time, mode, event.job_id || "");
        break;
      }
      case "operation_completed":
      case "setup_completed":
        if (state.mode === "Down") state.previous = { mode: "Idle", job: "" };
        else change(state, time, "Idle");
        break;
      case "machine_breakdown":
      case "repair_started":
        if (state.mode !== "Down") {
          state.previous = { mode: state.mode, job: state.job };
          change(state, time, "Down");
        }
        break;
      case "repair_completed":
        if (state.mode === "Down") {
          const previous = state.previous || { mode: "Idle", job: "" };
          change(state, time, previous.mode, previous.job);
          state.previous = null;
        }
        break;
      default: break;
    }
  }
  if (missingTimes) {
    empty($("gantt"), "Some machine events have no simulation timestamp. Timeline omitted rather than estimating times.");
    return;
  }
  const duration = Math.max(1, end);
  const axis = node("div", undefined, "gantt-axis");
  const labels = node("div", undefined, "gantt-axis-labels");
  for (let i = 0; i <= 5; i++) labels.append(node("span", number(duration * i / 5, 1)));
  axis.append(node("span", "Time"), labels);
  $("gantt").append(axis);
  for (const [id, state] of states) {
    spanEnd(state, end);
    const machine = node("div", undefined, "machine");
    machine.append(node("i", undefined, "swatch " + STATES[state.mode]),
      node("strong", id), node("small", state.mode + (state.job && state.mode !== "Idle" ? " · " + state.job : "")));
    $("machines").append(machine);
    const row = node("div", undefined, "gantt-row");
    const track = node("div", undefined, "gantt-track");
    for (const span of state.spans) {
      const segment = node("div", span.mode === "Down" ? "Down" : span.job,
        "segment " + STATES[span.mode]);
      const start = Math.max(0, span.start);
      const finish = Math.min(end, span.end);
      if (finish <= start) continue;
      segment.style.left = (start / duration * 100) + "%";
      segment.style.width = ((finish - start) / duration * 100) + "%";
      segment.title = id + " · " + span.mode + " " + span.job + " · " +
        number(span.start) + " – " + number(span.end);
      track.append(segment);
    }
    row.append(node("span", id), track);
    $("gantt").append(row);
  }
}

function drawLive(run) {
  const s = scenarioOf(run);
  const m = run?.metrics || {};
  set("status", run ? statusOf(run).toUpperCase() : "—");
  set("scheduler", run?.configuration?.scheduler || "—");
  set("scenario", run ? scenarioName(run) : "—");
  set("seed", run ? s.seed + " · " + s.job_count + " × " + s.machine_count : "—");
  set("time", number(run?.current_time));
  set("steps", run?.step_count ?? "—");
  set("counts", run ? run.decision_count + " / " + run.event_count : "—");
  for (const [key, , suffix] of METRICS) {
    set(key, isNumber(m[key]) ? number(m[key], suffix ? 1 : 2) + suffix : "—");
  }
  machineTimeline(run);
  const samples = run?.samples || [];
  chart($("progress"), [
    { color: "#2dd4bf", points: samples.map((v) => ({ x: v.step, y: v.decisions })) },
    { color: "#60a5fa", points: samples.map((v) => ({ x: v.step, y: v.events })) },
  ], "Adapter step", "Waiting for progress samples.");
  const decisions = run?.decisions || [];
  const last = decisions.at(-1);
  $("agent").replaceChildren();
  $("mask").replaceChildren();
  if (last) {
    $("agent").append(node("strong", last.scheduler + " · " + last.job_id + " → " + last.machine_id),
      node("p", "Operation " + last.operation_id + " · Simulation time " + number(last.simulation_time)));
    if (last.scheduler === "PPO") {
      $("agent").append(node("p", "Action " + (last.action_index ?? "—") + " · Valid actions " +
        (last.valid_action_count ?? "—") + " · Observation size " + (last.observation_size ?? "—")),
      node("p", "Reward " + number(last.reward, 4) + " · Cumulative " + number(last.cumulative_reward, 4)));
      if (Array.isArray(last.action_mask)) last.action_mask.forEach((valid, i) => {
        const cell = node("span", String(i), i === last.action_index ? "selected" : valid ? "valid" : "");
        cell.title = i === last.action_index ? "Selected action" : valid ? "Valid action" : "Invalid action";
        $("mask").append(cell);
      });
    }
  } else empty($("agent"), "No decision yet.");
  chart($("reward"), [{ color: "#f6ba58", points: decisions.map((d, i) =>
    ({ x: i + 1, y: d.cumulative_reward })) }], "Decision", "Cumulative reward is available for PPO runs.");
  const machineEntries = Object.entries(m.machine_utilization || {}).sort(([a], [b]) => natural(a, b))
    .map(([label, value]) => ({ label, value }));
  bars($("utilization"), machineEntries, { suffix: "%", fixed: 100, digits: 1 });
  const jobEntries = Object.entries(m.completion_times || {}).sort(([a], [b]) => natural(a, b))
    .map(([label, value]) => ({ label, value, color: "#60a5fa" }));
  bars($("completions"), jobEntries);
  const events = run?.events || [];
  const eventCounts = new Map();
  for (const event of events) {
    const type = event.event || "unknown";
    eventCounts.set(type, (eventCounts.get(type) || 0) + 1);
  }
  bars($("event-distribution"), [...eventCounts.entries()].sort(([a], [b]) => a.localeCompare(b))
    .map(([label, value]) => ({ label: label.replaceAll("_", " "), value, color: "#a78bfa" })), { digits: 0 });
  $("events").replaceChildren();
  for (const event of events.slice(-20).reverse()) {
    const row = node("div", undefined, "event-entry");
    row.append(node("time", number(eventTime(event))), node("small", event.machine_id || "—"),
      node("span", (event.event || "event").replaceAll("_", " ") + (event.job_id ? " · " + event.job_id : "")));
    $("events").append(row);
  }
  if (!events.length) empty($("events"), "No factory events recorded yet.");
  $("json").disabled = !run;
}

function drawComparison(selected) {
  const base = selected || index.runs.find((r) => r.status === "completed" && r.metrics);
  const key = base ? scenarioKey(base) : null;
  const byScheduler = new Map();
  for (const run of index.runs) {
    if (run.status !== "completed" || !run.metrics || scenarioKey(run) !== key) continue;
    const sched = run.configuration.scheduler;
    if (!byScheduler.has(sched)) byScheduler.set(sched, run);
  }
  // When a completed historical run is explicitly chosen, compare that exact run.
  if (base?.status === "completed" && base.metrics) byScheduler.set(base.configuration.scheduler, base);
  comparison = ["FIFO", "SPT", "EDD", "PPO"].map((s) => byScheduler.get(s)).filter(Boolean);
  $("comparisons").replaceChildren();
  if (!comparison.length) {
    set("comparison-description", "Complete a run to compare matching scenarios.");
    empty($("comparisons"), "No completed results for this scenario.");
  } else {
    const s = scenarioOf(base);
    const ppo = byScheduler.get("PPO");
    set("comparison-description", scenarioName(base) + " · Seed " + s.seed + " · " +
      s.job_count + " × " + s.machine_count +
      " · " + comparison.length + "/4 schedulers · Latest matching runs (selected run retained)" +
      (ppo ? " · PPO: " + ppo.configuration.model_id +
        (ppo.configuration.deterministic ? " (deterministic)" : " (stochastic)") : ""));
    for (const [id, label, suffix] of METRICS) {
      const card = node("div", undefined, "comparison-chart");
      const graph = node("div");
      card.append(node("h3", label), graph);
      bars(graph, comparison.map((run) => ({
        label: run.configuration.scheduler,
        value: run.metrics[id],
        color: PALETTE[run.configuration.scheduler],
      })), { suffix, fixed: suffix ? 100 : null, digits: suffix ? 1 : 2 });
      $("comparisons").append(card);
    }
  }
  $("csv").disabled = !comparison.length;
}

function drawIndex() {
  const active = index.sessions.filter((s) => ["running", "paused"].includes(s.status));
  set("session-info", index.sessions.length + " connected simulation session(s) · " + active.length +
    " active · " + index.runs.length + " captured run(s)");
  set("storage-info", "Process-local history · up to " + index.history_limit +
    " archived runs plus current runs. Export before restarting.");
  const notice = $("notice");
  const selected = index.runs.find((run) => run.run_id === selectedId);
  if (!selected) {
    notice.hidden = false;
    notice.textContent = index.sessions.some((s) => s.status === "configured")
      ? "Scenario configured. Select Start in Unity to begin recording."
      : "Connect Unity, configure a scenario, and select Start. This dashboard observes the same server-side run.";
  } else if (selected.trace_truncated) {
    notice.hidden = false;
    notice.textContent = "Trace storage limit reached. Counters and final metrics are retained; detailed charts may be incomplete.";
  } else if (!serverOnline) {
    notice.hidden = false; notice.textContent = "Bridge offline. Showing last received data.";
  } else notice.hidden = true;
  const select = $("run-select");
  const options = index.runs.map((run) => ({
    label: run.configuration?.scheduler + " · " + scenarioName(run) + " · " +
      statusOf(run) + " · " + run.run_id.slice(0, 8),
    value: run.run_id,
  }));
  const signature = JSON.stringify(options);
  if (select.dataset.signature !== signature) {
    select.replaceChildren();
    if (!options.length) select.append(new Option("Waiting for runs", ""));
    for (const option of options) select.append(new Option(option.label, option.value));
    select.dataset.signature = signature;
  }
  if (select.value !== selectedId) select.value = selectedId;
  $("history-rows").replaceChildren();
  for (const run of index.runs) {
    const s = scenarioOf(run);
    const m = run.metrics || {};
    const tr = node("tr");
    if (run.run_id === selectedId) tr.className = "current";
    const first = node("td");
    const button = node("button", run.run_id.slice(0, 8));
    button.title = "Inspect " + run.run_id;
    button.addEventListener("click", () => choose(run.run_id));
    first.append(button); tr.append(first);
    const values = [run.configuration?.scheduler, scenarioName(run), s.seed, statusOf(run),
      number(m.makespan), number(m.total_tardiness), number(m.mean_flow_time),
      isNumber(m.overall_machine_utilization) ? number(m.overall_machine_utilization, 1) + "%" : "—"];
    for (const value of values) tr.append(node("td", String(value ?? "—")));
    $("history-rows").append(tr);
  }
  if (!index.runs.length) {
    const row = node("tr"); const cell = node("td", "No runs captured yet.", "empty");
    cell.colSpan = 9; row.append(cell); $("history-rows").append(row);
  }
  drawComparison(selected);
}

function choose(id) {
  selectedId = id;
  following = false;
  current = null;
  $("follow").setAttribute("aria-pressed", "false");
  set("follow", "Follow latest");
  drawLive(null);
  drawIndex();
}

async function fetchJson(url) {
  const response = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(5000) });
  if (!response.ok) throw new Error("HTTP " + response.status);
  return response.json();
}

async function poll() {
  try {
    index = await fetchJson("/api/v1/monitor");
    serverOnline = true;
    $("connection").classList.remove("offline");
    set("connection", "Bridge online · live");
    if (following || !index.runs.some((r) => r.run_id === selectedId)) {
      const next = index.runs.find((r) => r.connected && !r.end_reason &&
        ["running", "paused"].includes(r.status)) || index.runs[0];
      selectedId = next?.run_id || "";
    }
    const selected = index.runs.find((r) => r.run_id === selectedId);
    drawIndex();
    if (!selected) {
      current = null; drawLive(null);
    } else if (current?.run_id !== selectedId || current.revision !== selected.revision) {
      const id = selectedId;
      const detail = await fetchJson("/api/v1/monitor/runs/" + encodeURIComponent(id));
      if (id === selectedId) { current = detail; drawLive(current); }
    }
  } catch (error) {
    serverOnline = false;
    $("connection").classList.add("offline");
    set("connection", "Bridge unavailable");
    $("notice").hidden = false;
    set("notice", "Live feed interrupted. Showing last received data; reconnecting automatically.");
  } finally {
    window.setTimeout(poll, 500);
  }
}

function download(name, contents, type) {
  const url = URL.createObjectURL(new Blob([contents], { type }));
  const link = node("a"); link.href = url; link.download = name;
  document.body.append(link); link.click(); link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function escapeCsv(value) {
  let str = value === null || value === undefined ? "" : String(value);
  if (typeof value === "string" && /^[=+\-@\t\r]/.test(str)) str = "'" + str;
  return '"' + str.replaceAll('"', '""') + '"';
}
$("csv").addEventListener("click", () => {
  const columns = ["run_id", "scheduler", "model_id", "deterministic", "seed", "scenario",
    "scenario_settings", "steps", "decisions", "events", ...METRICS.map(([key]) => key)];
  const rows = comparison.map((r) => [
    r.run_id, r.configuration.scheduler, r.configuration.scheduler === "PPO" ? r.configuration.model_id : "",
    r.configuration.deterministic, scenarioOf(r).seed, scenarioName(r), JSON.stringify(scenarioOf(r)),
    r.step_count, r.decision_count, r.event_count, ...METRICS.map(([key]) => r.metrics[key]),
  ]);
  if (rows.length) download("factory-comparison.csv",
    [columns, ...rows].map((row) => row.map(escapeCsv).join(",")).join("\r\n"), "text/csv;charset=utf-8");
});
$("json").addEventListener("click", () => {
  if (current) download("factory-run-" + current.run_id + ".json", JSON.stringify(current, null, 2), "application/json");
});
$("run-select").addEventListener("change", (event) => choose(event.target.value));
$("follow").addEventListener("click", () => {
  following = !following;
  $("follow").setAttribute("aria-pressed", String(following));
  set("follow", following ? "Following latest" : "Follow latest");
});
let resizeTimer;
window.addEventListener("resize", () => {
  window.clearTimeout(resizeTimer);
  resizeTimer = window.setTimeout(() => drawLive(current), 120);
});
drawLive(null);
drawIndex();
poll();
