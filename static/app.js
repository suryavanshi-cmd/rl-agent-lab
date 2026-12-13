// RL Agent Lab frontend: vanilla JS, everything drawn by hand on <canvas>.
const $ = (id) => document.getElementById(id);
const COLORS = { dqn: "#58a6ff", reinforce: "#3fb950", qlearning: "#d29922" };
const api = async (url, opts = {}) => {
  const res = await fetch(url, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await res.json();
  if (!res.ok) throw new Error(body.detail || res.statusText);
  return body;
};
const fmt = (v, d = 1) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));

// ---------------------------------------------------------------- navigation
document.querySelectorAll("nav button").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("nav button").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.id === "page-" + b.dataset.page));
    if (b.dataset.page === "watch") refreshSources();
    if (b.dataset.page === "compare") drawCompare();
  })
);

// Canvas helper: match the backing store to CSS size * devicePixelRatio for sharp lines.
function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.height / (canvas._dpr || 1);
  canvas._dpr = dpr;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

// ---------------------------------------------------------------- line chart
// series: [{label, color, data:[y...], width, alpha, dash}]
function lineChart(canvas, series, { yMax = null, hline = null } = {}) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 48, r: 14, t: 26, b: 30 };
  ctx.clearRect(0, 0, w, h);
  const n = Math.max(1, ...series.map((s) => s.data.length));
  const top = yMax ?? Math.max(1, ...series.flatMap((s) => s.data)) * 1.05;
  const bottom = Math.min(0, ...series.flatMap((s) => s.data));
  const X = (i) => pad.l + (i / Math.max(1, n - 1)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (1 - (v - bottom) / (top - bottom)) * (h - pad.t - pad.b);
  // grid + axis labels
  ctx.font = "11px system-ui"; ctx.fillStyle = "#8b949e"; ctx.strokeStyle = "#2a3240"; ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const v = bottom + ((top - bottom) * k) / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(w - pad.r, Y(v)); ctx.stroke();
    ctx.fillText(Math.abs(v) < 10 ? v.toFixed(2) : Math.round(v), 6, Y(v) + 4);
  }
  ctx.fillText("episode " + n, w - pad.r - 70, h - 8);
  ctx.fillText("1", pad.l, h - 8);
  if (hline !== null && hline < top) {
    ctx.setLineDash([5, 5]); ctx.strokeStyle = "#d29922";
    ctx.beginPath(); ctx.moveTo(pad.l, Y(hline)); ctx.lineTo(w - pad.r, Y(hline)); ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = "#d29922"; ctx.fillText(String(hline), w - pad.r - 26, Y(hline) - 4);
  }
  // series
  series.forEach((s) => {
    if (!s.data.length) return;
    ctx.globalAlpha = s.alpha ?? 1; ctx.strokeStyle = s.color; ctx.lineWidth = s.width ?? 2;
    ctx.setLineDash(s.dash || []);
    ctx.beginPath();
    s.data.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
    ctx.stroke();
  });
  ctx.globalAlpha = 1; ctx.setLineDash([]);
  // legend
  let lx = pad.l;
  series.filter((s) => s.label).forEach((s) => {
    ctx.fillStyle = s.color; ctx.fillRect(lx, 8, 12, 4);
    ctx.fillStyle = "#e6edf3"; ctx.fillText(s.label, lx + 16, 14);
    lx += ctx.measureText(s.label).width + 34;
  });
}

const movingAvg = (xs, k = 100) => {
  let sum = 0;
  return xs.map((x, i) => { sum += x - (i >= k ? xs[i - k] : 0); return sum / Math.min(i + 1, k); });
};

// ---------------------------------------------------------------- TRAIN page
let ALGOS = {}, currentJob = null, source = null, history = [], drawPending = false;

async function initTrain() {
  ALGOS = await api("/api/algorithms");
  $("algo").innerHTML = Object.entries(ALGOS).map(([k, a]) => `<option value="${k}">${a.label}</option>`).join("");
  renderParams();
  refreshJobs();
}

function renderParams() {
  const d = ALGOS[$("algo").value].defaults;
  $("params").innerHTML = Object.entries(d).map(([k, v]) =>
    typeof v === "boolean"
      ? `<label><input type="checkbox" data-k="${k}" ${v ? "checked" : ""}> ${k}</label>`
      : `<div><label>${k}</label><input data-k="${k}" type="number" step="any" value="${v}"></div>`
  ).join("");
}
$("algo").addEventListener("change", renderParams);

$("start").addEventListener("click", async () => {
  const params = {};
  $("params").querySelectorAll("input").forEach((el) => {
    params[el.dataset.k] = el.type === "checkbox" ? el.checked : Number(el.value);
  });
  try {
    const job = await api("/api/train", { method: "POST", body: JSON.stringify({ algo: $("algo").value, params }) });
    $("train-msg").textContent = `Started job ${job.id}.`;
    follow(job);
  } catch (e) { $("train-msg").textContent = e.message; }
});

$("stop").addEventListener("click", () => currentJob && api(`/api/jobs/${currentJob.id}/stop`, { method: "POST" }));

// Subscribe to the job's Server-Sent Events stream: one message per finished episode.
function follow(job) {
  if (source) source.close();
  currentJob = job; history = []; job._t0 = Date.now() / 1000;
  $("stop").disabled = false;
  source = new EventSource(`/api/jobs/${job.id}/stream`);
  source.onmessage = (ev) => {
    const s = JSON.parse(ev.data);
    history.push(s);
    $("s-ep").textContent = s.episode; $("s-rew").textContent = fmt(s.reward, 2);
    $("s-avg").textContent = fmt(s.avg, 1); $("s-eps").textContent = fmt(s.epsilon, 3);
    $("s-loss").textContent = fmt(s.loss, 4);
    if (!drawPending) { drawPending = true; requestAnimationFrame(drawTrain); }  // throttle redraws
  };
  source.addEventListener("done", (ev) => {
    const summary = JSON.parse(ev.data);
    $("s-time").textContent = fmt(summary.elapsed, 1);
    $("train-msg").textContent = `Job ${summary.id} ${summary.status}${summary.error ? ": " + summary.error : ""}.`;
    $("stop").disabled = true; source.close(); refreshJobs();
  });
}

function drawTrain() {
  drawPending = false;
  const rewards = history.map((h) => h.reward), color = COLORS[currentJob.algo];
  lineChart($("train-chart"), [
    { label: "episode return", color, data: rewards, width: 1, alpha: 0.35 },
    { label: "moving avg (100)", color, data: history.map((h) => h.avg), width: 2.5 },
  ], { hline: currentJob.algo === "qlearning" ? null : 195 });
  $("s-time").textContent = fmt(Date.now() / 1000 - currentJob._t0, 0);
}

async function refreshJobs() {
  const jobs = await api("/api/jobs");
  $("jobs").innerHTML = jobs.slice().reverse().map((j) =>
    `<tr><td>${j.id}</td><td>${j.algo}</td><td><span class="pill ${j.status}">${j.status}</span></td>
     <td>${j.episodes_done}</td><td>${fmt(j.last.avg, 2)}</td><td>${j.elapsed}s</td></tr>`).join("");
  return jobs;
}
setInterval(() => { if (document.querySelector("#page-train.active")) refreshJobs(); }, 3000);

// ---------------------------------------------------------------- WATCH page: CartPole
async function refreshSources() {
  const jobs = await api("/api/jobs");
  const cp = jobs.filter((j) => j.algo !== "qlearning" && j.episodes_done > 0);
  $("cp-source").innerHTML = `<option value="checkpoint">Pre-trained DQN checkpoint</option>` +
    cp.map((j) => `<option value="${j.id}">Job ${j.id}: ${j.algo} (${j.episodes_done} eps, ${j.status})</option>`).join("");
  const gw = jobs.filter((j) => j.algo === "qlearning" && j.episodes_done > 0);
  $("gw-source").innerHTML = `<option value="">Fresh agent (trained on load)</option>` +
    gw.map((j) => `<option value="${j.id}">Job ${j.id} (${j.episodes_done} eps)</option>`).join("");
}

let cpTimer = null;
$("cp-run").addEventListener("click", async () => {
  try {
    const ep = await api("/api/episode", { method: "POST", body: JSON.stringify({ source: $("cp-source").value }) });
    $("cp-info").textContent = `${ep.source} | seed ${ep.seed} | return ${ep.reward}`;
    let t = 0;
    clearInterval(cpTimer);
    cpTimer = setInterval(() => {  // 20 ms per frame = the simulator's tau, so it plays in real time
      drawCartPole(ep.states[t], ep.actions[t], t);
      if (++t >= ep.states.length) clearInterval(cpTimer);
    }, 20);
  } catch (e) { $("cp-info").textContent = e.message; }
});

function drawCartPole(state, action, t) {
  const { ctx, w, h } = setupCanvas($("cp-canvas"));
  const [x, , theta] = state;
  const scale = w / 6.0;                 // world is 2 * 2.4 m wide, plus margin
  const groundY = h * 0.72, cx = w / 2 + x * scale;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "#2a3240"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(0, groundY); ctx.lineTo(w, groundY); ctx.stroke();
  ctx.strokeStyle = "#f8514966"; [-2.4, 2.4].forEach((b) => {  // termination bounds
    ctx.beginPath(); ctx.moveTo(w / 2 + b * scale, groundY - 40); ctx.lineTo(w / 2 + b * scale, groundY + 10); ctx.stroke();
  });
  ctx.fillStyle = "#58a6ff"; ctx.fillRect(cx - 30, groundY - 18, 60, 30);       // cart
  const poleLen = 2 * 0.5 * scale;                                                // full pole length = 1 m
  ctx.strokeStyle = "#d29922"; ctx.lineWidth = 8; ctx.lineCap = "round";
  ctx.beginPath(); ctx.moveTo(cx, groundY - 18);
  ctx.lineTo(cx + Math.sin(theta) * poleLen, groundY - 18 - Math.cos(theta) * poleLen); ctx.stroke();
  ctx.fillStyle = "#e6edf3"; ctx.font = "13px system-ui";
  ctx.fillText(`step ${t}   x=${x.toFixed(2)}   θ=${(theta * 180 / Math.PI).toFixed(1)}°`, 12, 20);
  if (action !== undefined) ctx.fillText(action === 1 ? "push →" : "← push", cx - 22, groundY + 32);
}

// ---------------------------------------------------------------- WATCH page: GridWorld
let grid = null, gwTimer = null;
$("gw-load").addEventListener("click", async () => {
  const id = $("gw-source").value;
  const q = id ? `job_id=${id}` : `slippery=${$("gw-slip").checked}`;
  grid = await api(`/api/gridworld?${q}`);
  $("gw-info").textContent = `${grid.source} | greedy path: ${grid.path.length - 1} steps`;
  drawGrid(null);
});
$("gw-anim").addEventListener("click", () => {
  if (!grid) return;
  let i = 0; clearInterval(gwTimer);
  gwTimer = setInterval(() => { drawGrid(grid.path[i]); if (++i >= grid.path.length) clearInterval(gwTimer); }, 180);
});

function drawGrid(agentPos) {
  const { ctx, w, h } = setupCanvas($("gw-canvas"));
  const size = Math.min(w / grid.width, h / grid.height);
  const qMax = Math.max(1e-6, ...grid.q.flat()), qMin = Math.min(0, ...grid.q.flat());
  const heat = (v) => {  // map Q to a dark-blue -> green colour
    const t = (v - qMin) / (qMax - qMin);
    return `rgb(${Math.round(20 + 30 * t)},${Math.round(30 + 160 * t)},${Math.round(60 + 40 * t)})`;
  };
  ctx.clearRect(0, 0, w, h);
  for (let r = 0; r < grid.height; r++) for (let c = 0; c < grid.width; c++) {
    const x = c * size, y = r * size, cell = grid.layout[r][c], s = r * grid.width + c;
    if (cell === "#") { ctx.fillStyle = "#30363d"; ctx.fillRect(x, y, size, size); continue; }
    // four triangles meeting at the centre: up, right, down, left
    const corners = [[x, y], [x + size, y], [x + size, y + size], [x, y + size]];
    const mid = [x + size / 2, y + size / 2];
    for (let a = 0; a < 4; a++) {
      const [p1, p2] = [corners[a], corners[(a + 1) % 4]];
      ctx.fillStyle = heat(grid.q[s][a]);
      ctx.beginPath(); ctx.moveTo(...mid); ctx.lineTo(...p1); ctx.lineTo(...p2); ctx.closePath(); ctx.fill();
    }
    ctx.strokeStyle = "#0d1117"; ctx.strokeRect(x, y, size, size);
    if (cell === "G") { ctx.fillStyle = "#3fb950"; ctx.font = `bold ${size * 0.4}px system-ui`; ctx.fillText("G", x + size * 0.36, y + size * 0.64); continue; }
    // greedy-action arrow
    const [dy, dx] = [[-1, 0], [0, 1], [1, 0], [0, -1]][grid.policy[s]];
    const L = size * 0.3;
    ctx.strokeStyle = "#e6edf3"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(mid[0] - dx * L, mid[1] - dy * L); ctx.lineTo(mid[0] + dx * L, mid[1] + dy * L); ctx.stroke();
    ctx.beginPath(); ctx.arc(mid[0] + dx * L, mid[1] + dy * L, 3, 0, 7); ctx.fillStyle = "#e6edf3"; ctx.fill();
    ctx.font = `${Math.max(9, size * 0.16)}px system-ui`; ctx.fillStyle = "#8b949e";
    ctx.fillText(Math.max(...grid.q[s]).toFixed(2), x + 3, y + size - 4);
    if (cell === "S") { ctx.fillStyle = "#58a6ff"; ctx.fillText("S", x + 3, y + 12); }
  }
  if (agentPos) {
    ctx.fillStyle = "#bc8cff";
    ctx.beginPath(); ctx.arc((agentPos[1] + 0.5) * size, (agentPos[0] + 0.5) * size, size * 0.22, 0, 7); ctx.fill();
  }
}

// ---------------------------------------------------------------- COMPARE page
let cmpIds = [], cmpTimer = null;
$("cmp-run").addEventListener("click", async () => {
  const algos = [...document.querySelectorAll(".cmp-algo:checked")].map((e) => e.value);
  try {
    const r = await api("/api/compare", { method: "POST", body: JSON.stringify({ algos, episodes: Number($("cmp-eps").value) }) });
    cmpIds = r.job_ids; $("cmp-msg").textContent = `Running jobs ${cmpIds.join(", ")}…`;
    clearInterval(cmpTimer); cmpTimer = setInterval(drawCompare, 1000);
  } catch (e) { $("cmp-msg").textContent = e.message; }
});

async function drawCompare() {
  const data = await api(`/api/compare?ids=${cmpIds.join(",")}`);
  lineChart($("cmp-chart"), data.curves.map((c) => ({ label: c.name, color: COLORS[c.algo], data: c.avg })), { hline: 195 });
  if (data.curves.length && data.curves.every((c) => c.status !== "running")) {
    clearInterval(cmpTimer); $("cmp-msg").textContent = "Comparison finished.";
  }
  const cart = data.reference.filter((r) => r.algo !== "qlearning");
  lineChart($("ref-chart"), cart.flatMap((r) => [
    { color: COLORS[r.algo], data: r.rewards, width: 1, alpha: 0.25 },
    { label: r.name + " avg(100)", color: COLORS[r.algo], data: r.avg, width: 2.5 },
  ]), { hline: 195 });
  $("ref-table").innerHTML = data.reference.map((r) => {
    const s = r.stats;
    const ev = s.eval_100_mean !== undefined ? `${s.eval_100_mean} ± ${s.eval_100_std}`
      : `greedy path ${s.greedy_path_length} steps`;
    return `<tr><td>${r.name}</td><td>${s.episodes}</td><td>${s.train_seconds}</td>
      <td>${s.first_episode_avg100_ge_195 ?? "–"}</td><td>${s.best_avg100}</td><td>${ev}</td></tr>`;
  }).join("");
}

initTrain();
