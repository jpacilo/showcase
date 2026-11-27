// Section 4: benchmark tables and the across-difficulty chart. Solvers run in
// two workers: one for the current puzzle (short jobs), one for the suite
// (long job, terminated and restarted when the goal or settings change).

import { ALGORITHMS } from "./search.js";
import { lineChart, legend } from "./charts.js";

const fmt = d3.format(",");
const color = (id) => `var(--s${ALGORITHMS.findIndex((a) => a.id === id) + 1})`;
const fmtMs = (v) => (v == null ? "–" : v < 0.01 ? "< 0.01 ms" : v < 0.1 ? `${v.toFixed(2)} ms` : v < 10 ? `${v.toFixed(1)} ms` : v < 1000 ? `${Math.round(v)} ms` : `${(v / 1000).toFixed(2)} s`);
const newWorker = () => new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

const METRICS = {
    expanded: { title: "States expanded (median, log scale)", fmt },
    memory: { title: "Peak memory in states (median, log scale)", fmt },
    ms: { title: "Time in ms (median, log scale)", fmt: fmtMs },
    moves: { title: "Solution length in moves (median, log scale)", fmt },
};

export class Bench {
    constructor() {
        this.nowWorker = newWorker();
        this.nowToken = 0;
        this.nowWorker.onmessage = ({ data }) => data.token === this.nowToken && this.addNow(data.row);
        this.metric = "expanded";
        this.hidden = new Set();
        this.perDepth = 5;
        this.suiteRows = [];
        this.bindSuiteControls();
        renderAlgoTable();
    }

    // -- current puzzle ----------------------------------------------------------

    runNow(start, goal, optimal) {
        this.nowToken++;
        this.nowRows = new Map();
        this.optimal = optimal;
        this.nowWorker.postMessage({ type: "puzzle", token: this.nowToken, start, goal });
        this.renderNow();
    }

    addNow(row) {
        this.nowRows.set(row.id, row);
        this.renderNow();
    }

    renderNow() {
        const tbody = document.querySelector("#bench-now tbody");
        const rows = [...this.nowRows.values()];
        const maxE = Math.max(10, ...rows.map((r) => r.expanded));
        const maxM = Math.max(10, ...rows.map((r) => r.memory));
        tbody.replaceChildren();
        for (const a of ALGORITHMS) {
            const r = this.nowRows.get(a.id);
            const tr = document.createElement("tr");
            if (!r) tr.className = "pending";
            tr.append(nameCell(a));
            const moves = td("r");
            if (r) {
                moves.textContent = r.solved ? fmt(r.moves) : "–";
                const tag = document.createElement("span");
                if (r.solved && r.moves === this.optimal) { tag.className = "tag ok"; tag.textContent = "optimal"; }
                else if (r.solved) { tag.className = "tag"; tag.textContent = `+${fmt(r.moves - this.optimal)}`; }
                moves.appendChild(tag);
            } else moves.textContent = "…";
            tr.append(moves, barCell(r?.expanded, maxE), barCell(r?.memory, maxM));
            const t = td("r");
            t.textContent = r ? fmtMs(r.ms) : "";
            tr.append(t);
            tbody.appendChild(tr);
        }
    }

    // -- suite -------------------------------------------------------------------

    bindSuiteControls() {
        for (const b of document.querySelectorAll("#suite-metric button")) {
            b.addEventListener("click", () => {
                for (const o of document.querySelectorAll("#suite-metric button")) o.setAttribute("aria-checked", String(o === b));
                this.metric = b.dataset.metric;
                this.renderSuite();
            });
        }
        document.getElementById("suite-n").addEventListener("change", (e) => { this.perDepth = Number(e.target.value); this.runSuite(); });
        document.getElementById("suite-run").addEventListener("click", () => this.runSuite());
        new ResizeObserver(() => this.suiteRows.length && this.renderSuite()).observe(document.getElementById("suite-chart"));
        // Start the suite the first time the section comes into view.
        new IntersectionObserver((entries, obs) => {
            if (entries[0].isIntersecting && this.goal != null) { obs.disconnect(); this.started = true; this.runSuite(); }
        }, { rootMargin: "200px" }).observe(document.getElementById("benchmark"));
    }

    setGoal(goal) {
        const changed = goal !== this.goal;
        this.goal = goal;
        if (changed && this.started) this.runSuite();
    }

    runSuite() {
        this.suiteWorker?.terminate();
        this.suiteWorker = newWorker();
        const token = (this.suiteToken = (this.suiteToken || 0) + 1);
        // Results are collected off-screen and drawn once the run finishes. Until
        // then the previous results (if any) stay up, dimmed.
        const rows = [];
        document.getElementById("suite-chart").classList.add("loading");
        document.getElementById("suite-desc").textContent =
            `${this.perDepth} boards at each even distance from 2 to 30 moves, sampled uniformly at that exact distance (seed 42). Lines show medians.`;
        const progress = document.getElementById("suite-progress");
        progress.textContent = "Starting…";
        this.suiteWorker.onmessage = ({ data }) => {
            if (data.token !== token) return;
            if (data.type === "suite-rows") {
                rows.push(...data.rows);
                progress.textContent = `Running ${data.done} / ${data.total} boards…`;
            } else if (data.type === "suite-done") {
                this.suiteRows = rows;
                progress.textContent = `${fmt(rows.length)} runs`;
                document.getElementById("suite-chart").classList.remove("loading");
                this.renderSuite();
            }
        };
        this.suiteWorker.postMessage({ type: "suite", token, goal: this.goal, perDepth: this.perDepth, seed: 42 });
    }

    renderSuite() {
        const rows = this.suiteRows;
        if (!rows.length) return;
        const M = METRICS[this.metric];
        const byAlgo = d3.group(rows, (r) => r.id);
        const series = ALGORITHMS.map((a) => {
            const byDepth = d3.group(byAlgo.get(a.id) || [], (r) => r.depth);
            const values = [...byDepth].map(([d, rs]) => ({ x: d, y: d3.median(rs, (r) => r[this.metric]) })).sort((p, q) => p.x - q.x);
            return { key: a.id, label: a.label, color: color(a.id), values };
        });
        const visible = series.filter((s) => !this.hidden.has(s.key));
        const ys = visible.flatMap((s) => s.values.map((v) => v.y)).filter((v) => v > 0);
        const lo = Math.max(this.metric === "ms" ? 0.001 : 1, d3.min(ys) ?? 1);
        const hi = d3.max(ys) ?? 10;

        legend(document.getElementById("suite-legend"), series.map((s) => ({ ...s, on: !this.hidden.has(s.key) })), {
            interactive: true,
            onToggle: (key, on) => { on ? this.hidden.delete(key) : this.hidden.add(key); this.renderSuite(); },
        });
        lineChart(document.getElementById("suite-chart"), {
            series: visible,
            x: { domain: [0, 30], title: "Optimal solution length (moves)" },
            y: { domain: [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))], log: true, title: M.title, format: d3.format("~s") },
            diagonal: this.metric === "moves" ? "optimal" : false,
            height: 360,
            endLabels: false,
            tipHeader: (d) => `Optimal length ${d}`,
            tipFormat: M.fmt,
        });
        this.renderSummary(byAlgo);
        this.renderData(series, M);
    }

    renderSummary(byAlgo) {
        const tbody = document.querySelector("#suite-table tbody");
        tbody.replaceChildren();
        for (const a of ALGORITHMS) {
            const rs = byAlgo.get(a.id) || [];
            const tr = document.createElement("tr");
            tr.append(nameCell(a));
            const solved = rs.filter((r) => r.solved);
            const cells = [
                rs.length ? `${Math.round((100 * solved.filter((r) => r.moves === r.optimal).length) / rs.length)}%` : "–",
                solved.length ? d3.format(",.1f")(d3.mean(solved, (r) => r.moves - r.optimal)) : "–",
                rs.length ? fmt(Math.round(d3.median(rs, (r) => r.expanded))) : "–",
                rs.length ? d3.format(".2f")(d3.median(rs, (r) => branching(r.expanded, r.optimal))) : "–",
                rs.length ? fmt(Math.round(d3.median(rs, (r) => r.memory))) : "–",
                rs.length ? fmtMs(d3.median(rs, (r) => r.ms)) : "–",
            ];
            for (const c of cells) { const t = td("r"); t.textContent = c; tr.appendChild(t); }
            tbody.appendChild(tr);
        }
    }

    renderData(series, M) {
        const table = document.getElementById("suite-data");
        table.replaceChildren();
        const thead = table.createTHead().insertRow();
        for (const h of ["Optimal length", ...series.map((s) => s.label)]) {
            const th = document.createElement("th");
            th.scope = "col";
            th.className = h === "Optimal length" ? "" : "r";
            th.textContent = h;
            thead.appendChild(th);
        }
        const tbody = table.createTBody();
        const depths = [...new Set(series.flatMap((s) => s.values.map((v) => v.x)))].sort((a, b) => a - b);
        for (const d of depths) {
            const tr = tbody.insertRow();
            const th = document.createElement("th");
            th.scope = "row";
            th.textContent = d;
            tr.appendChild(th);
            for (const s of series) {
                const v = s.values.find((p) => p.x === d)?.y;
                const c = td("r");
                c.textContent = v == null ? "–" : M.fmt(this.metric === "ms" ? v : Math.round(v));
                tr.appendChild(c);
            }
        }
    }
}

/** Effective branching factor: the b* for which a uniform tree of depth d
 *  has N + 1 nodes, i.e. N + 1 = 1 + b* + ... + b*^d. Solved by bisection. */
function branching(N, d) {
    if (!d) return NaN;
    const nodes = (b) => { let s = 1, t = 1; for (let i = 0; i < d; i++) { t *= b; s += t; } return s; };
    let lo = 1, hi = Math.max(2, N + 1);
    if (nodes(lo) >= N + 1) return 1;
    for (let k = 0; k < 60; k++) { const mid = (lo + hi) / 2; nodes(mid) < N + 1 ? (lo = mid) : (hi = mid); }
    return (lo + hi) / 2;
}

function renderAlgoTable() {
    const tbody = document.getElementById("algo-table");
    tbody.replaceChildren();
    for (const a of ALGORITHMS) {
        const tr = document.createElement("tr");
        const name = nameCell(a, false);
        const full = document.createElement("small");
        full.className = "full";
        full.textContent = a.name;
        name.append(full);
        tr.append(name);
        const cells = [[a.frontier], [a.next], [a.optimal ? "Yes" : "No", a.optimal ? "yes" : "no"], [a.memory, "mono"], [a.line, "line"]];
        for (const [text, cls] of cells) { const t = td(cls); t.textContent = text; tr.appendChild(t); }
        tbody.appendChild(tr);
    }
}

function td(cls) {
    const t = document.createElement("td");
    if (cls) t.className = cls;
    return t;
}

function nameCell(a, showFamily = true) {
    const t = td("name");
    const k = document.createElement("i");
    k.className = "key";
    k.style.background = color(a.id);
    const n = document.createElement("span");
    n.textContent = a.label;
    t.append(k, n);
    if (showFamily && a.family !== "A*") {
        const f = document.createElement("small");
        f.textContent = a.family;
        t.append(f);
    }
    return t;
}

// Inline bar on a log scale so 10 and 100,000 are both readable.
function barCell(v, max) {
    const t = td();
    const wrap = document.createElement("div");
    wrap.className = "cellbar";
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = v ? `${Math.max(2, (100 * Math.log10(Math.max(1, v))) / Math.log10(max))}%` : "0";
    track.appendChild(fill);
    const s = document.createElement("span");
    s.textContent = v == null ? "" : fmt(v);
    wrap.append(track, s);
    t.appendChild(wrap);
    return t;
}
