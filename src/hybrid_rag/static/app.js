// Corpus map + cited answers. Plain JS and D3, no build step.
const SECTORS = ["Communication Services", "Consumer Discretionary", "Consumer Staples",
  "Financials", "Health Care", "Industrials", "Information Technology", "Materials", "Utilities"];
const color = d3.scaleOrdinal(SECTORS,
  ["#e15759", "#f28e2b", "#edc948", "#59a14f", "#76b7b2", "#4e79a7", "#b07aa1", "#9c755f", "#bab0ac"]);
const svg = d3.select("#map");
const tip = document.getElementById("tip");
let points = [], dots, x, y, hitsById = new Map();
let session = 0;  // changes with the user, so a late reply for the previous one is dropped

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function legend(sectors) {
  document.getElementById("legend").innerHTML = sectors
    .map((s) => `<div><i style="background:${color(s)}"></i>${esc(s)}</div>`).join("");
}

function showError(message) {
  document.getElementById("answer").innerHTML = `<div class="text refused">${esc(message)}</div>`;
}

async function loadMap(user) {
  const mine = ++session;
  const r = await fetch(`/map?user=${encodeURIComponent(user)}`);
  const loaded = r.ok ? await r.json() : [];
  if (mine !== session) return;
  if (!r.ok) showError("Could not load the map. Check the server log.");
  points = loaded;
  hitsById = new Map();
  const { width, height } = svg.node().getBoundingClientRect();
  x = d3.scaleLinear(d3.extent(points, (p) => p.x), [30, width - 30]);
  y = d3.scaleLinear(d3.extent(points, (p) => p.y), [height - 30, 30]);
  svg.selectAll("*").remove();
  dots = svg.append("g").selectAll("circle").data(points, (p) => p.chunk_id).join("circle")
    .attr("cx", (p) => x(p.x)).attr("cy", (p) => y(p.y)).attr("r", 2)
    .attr("fill", (p) => color(p.sector)).attr("opacity", 0.55)
    .on("mousemove", (e, p) => {
      tip.style.display = "block";
      tip.style.left = `${e.offsetX + 12}px`; tip.style.top = `${e.offsetY + 12}px`;
      const h = hitsById.get(p.chunk_id);
      tip.innerHTML = `<b>${esc(p.doc_name)}</b><br>${esc(p.sector)}` +
        (h ? `<br>rank ${h.rank} · page ${h.page + 1}` : "");
    })
    .on("mouseleave", () => { tip.style.display = "none"; });
  svg.append("g").attr("id", "hits");
  legend([...new Set(points.map((p) => p.sector))].sort());
}

function showHits(hits, citedIds) {
  hitsById = new Map(hits.map((h, i) => [h.chunk_id, { ...h, rank: i + 1 }]));
  dots.attr("opacity", hits.length ? 0.18 : 0.55).attr("r", 2);
  const byId = new Map(points.map((p) => [p.chunk_id, p]));
  const g = svg.select("#hits");
  const data = hits.map((h, i) => ({ ...h, rank: i + 1, p: byId.get(h.chunk_id) })).filter((d) => d.p);
  g.selectAll("*").remove();
  const node = g.selectAll("g").data(data).join("g")
    .attr("transform", (d) => `translate(${x(d.p.x)},${y(d.p.y)})`);
  node.append("circle").attr("r", (d) => (citedIds.has(d.chunk_id) ? 8 : 6))
    .attr("fill", (d) => color(d.sector)).attr("stroke", (d) => (citedIds.has(d.chunk_id) ? "#fff" : "#0f1115"))
    .attr("stroke-width", 2).attr("data-id", (d) => d.chunk_id);
  node.append("text").text((d) => d.rank).attr("x", 10).attr("y", 4)
    .attr("fill", "#e6e8eb").attr("font-size", 11);
}

function render(a) {
  const box = document.getElementById("answer");
  const cited = new Map(a.citations.map((c) => [c.n, c]));
  const text = esc(a.text).replace(/\[(\d+)\]/g, (m, n) => (cited.has(+n) ? `<span class="cite" data-n="${n}">${n}</span>` : m));
  const sources = a.citations.map((c) =>
    `<li value="${c.n}"><b>${esc(c.doc_name)}</b>, page ${c.page + 1}<br>${esc(c.snippet)}…</li>`).join("");
  const gen = a.timings.generate_s ? ` · answer ${a.timings.generate_s.toFixed(1)} s` : "";
  box.innerHTML = `<div class="text ${a.refused ? "refused" : ""}">${text}</div>` +
    (sources ? `<ol class="sources">${sources}</ol>` : "") +
    `<div class="meta">${a.hits.length} chunks retrieved${gen}</div>`;
  const citedIds = new Set(a.citations.map((c) => a.hits[c.n - 1].chunk_id));
  showHits(a.hits, citedIds);
  box.querySelectorAll(".cite").forEach((el) => {
    el.addEventListener("mouseenter", () => {
      const id = a.hits[+el.dataset.n - 1].chunk_id;
      svg.selectAll(`#hits circle`).attr("stroke-width", function () { return +this.dataset.id === id ? 4 : 2; });
    });
  });
}

document.getElementById("ask").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("go");
  const mine = session;
  btn.disabled = true; btn.textContent = "Searching…";
  try {
    const body = { question: document.getElementById("question").value,
      user: document.getElementById("user").value, config: document.getElementById("config").value };
    const r = await fetch("/ask", { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify(body) });
    if (!r.ok) {
      const { detail } = await r.json().catch(() => ({}));
      throw new Error((Array.isArray(detail) ? detail[0]?.msg : detail) || r.statusText);
    }
    const reply = await r.json();
    if (mine === session) render(reply);
  } catch (err) {
    if (mine === session) showError(err.message);
  } finally { btn.disabled = false; btn.textContent = "Ask"; }
});

document.getElementById("user").addEventListener("change", (e) => {
  document.getElementById("answer").innerHTML = "";
  loadMap(e.target.value);
});
loadMap("admin");
