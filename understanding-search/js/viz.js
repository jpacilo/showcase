// Step-through visualiser for the graph-search solvers.
//
// The solver records one event per expansion. To show step k we replay
// events 0..k-1, which rebuilds OPEN, CLOSED and every parent pointer
// exactly as they were. Replay is linear in the number of events and fast
// enough to run on every frame, so scrubbing backwards is free.
//
// The search tree is drawn on a canvas (thousands of nodes for weak
// heuristics) and tweened between layouts so new children grow out of their
// parent and re-parented subtrees slide to their new place.

import { solve, ALGORITHMS, byId } from "./search.js";
import { staticBoard } from "./board.js";

const MAX_EXPAND = 3000;
const fmt = d3.format(",");

export class SearchViz {
    constructor(root) {
        this.root = root;
        this.$ = (id) => root.querySelector(`#${id}`);
        this.canvas = this.$("tree");
        this.ctx = this.canvas.getContext("2d");
        this.tip = this.$("tree-tip");
        this.algo = "astar-h2";
        this.k = 0;
        this.playing = false;
        this.speed = 2;
        this.pos = new Map(); // drawn positions
        this.zoom = d3.zoomIdentity;
        this.autoplayed = false;
        this.readColors();
        this.bindControls();
        this.bindCanvas();
        new ResizeObserver(() => this.resize()).observe(this.canvas);
        const recolor = () => { this.readColors(); this.draw(); };
        matchMedia("(prefers-color-scheme: dark)").addEventListener("change", recolor);
        new MutationObserver(recolor).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
        new IntersectionObserver((entries) => {
            if (entries[0].isIntersecting && !this.autoplayed && this.trace) {
                this.autoplayed = true;
                this.play();
            }
        }, { threshold: 0.5 }).observe(this.canvas);
    }

    readColors() {
        const cs = getComputedStyle(document.documentElement);
        const v = (n) => cs.getPropertyValue(n).trim();
        this.c = { ink: v("--ink"), ink2: v("--ink-2"), muted: v("--muted"), grid: v("--grid"), axis: v("--axis"),
            surface: v("--surface"), accent: v("--accent"), path: v("--path") };
    }

    bindControls() {
        const sel = this.$("viz-algo");
        for (const a of ALGORITHMS.filter((a) => a.id !== "idastar")) {
            const o = document.createElement("option");
            o.value = a.id;
            o.textContent = a.label;
            o.selected = a.id === this.algo;
            sel.appendChild(o);
        }
        sel.addEventListener("change", () => { this.algo = sel.value; this.load(); this.play(); });
        this.$("viz-play").addEventListener("click", () => (this.playing ? this.pause() : this.play()));
        this.$("viz-fwd").addEventListener("click", () => { this.pause(); this.go(this.k + 1); });
        this.$("viz-back").addEventListener("click", () => { this.pause(); this.go(this.k - 1); });
        this.$("viz-first").addEventListener("click", () => { this.pause(); this.go(0); });
        this.$("viz-last").addEventListener("click", () => { this.pause(); this.go(this.trace.events.length, false); });
        this.$("viz-speed").addEventListener("change", (e) => (this.speed = Number(e.target.value)));
        const scrub = this.$("viz-scrub");
        scrub.addEventListener("input", () => { this.pause(); this.go(Number(scrub.value), false); });
        document.addEventListener("keydown", (e) => {
            if (e.target.closest("input, select, textarea, .board")) return;
            const r = this.root.getBoundingClientRect();
            if (r.bottom < 0 || r.top > innerHeight) return;
            if (e.key === " ") { e.preventDefault(); this.playing ? this.pause() : this.play(); }
            else if (e.key === ".") { this.pause(); this.go(this.k + 1); }
            else if (e.key === ",") { this.pause(); this.go(this.k - 1); }
        });
    }

    bindCanvas() {
        // Pan by dragging; zoom with pinch or ctrl/cmd + wheel so ordinary
        // scrolling still scrolls the page.
        this.zoomer = d3.zoom()
            .scaleExtent([1, 40])
            .filter((e) => (e.type === "wheel" ? e.ctrlKey || e.metaKey : !e.button))
            .on("zoom", (e) => { this.zoom = e.transform; this.draw(1); });
        d3.select(this.canvas).call(this.zoomer).on("dblclick.zoom", () =>
            d3.select(this.canvas).transition().duration(300).call(this.zoomer.transform, d3.zoomIdentity));

        this.canvas.addEventListener("pointermove", (e) => {
            if (!this.quad) return;
            const r = this.canvas.getBoundingClientRect();
            const [x, y] = this.zoom.invert([e.clientX - r.left, e.clientY - r.top]);
            const n = this.quad.find(x, y, 14 / this.zoom.k);
            this.hover = n?.data.s ?? null;
            this.showTip(n, e.clientX - r.left, e.clientY - r.top);
        });
        this.canvas.addEventListener("pointerleave", () => { this.hover = null; this.tip.hidden = true; });
    }

    // -- data -----------------------------------------------------------------

    setPuzzle(start, goal) {
        this.start = start;
        this.goal = goal;
        this.load();
    }

    load() {
        this.pause();
        this.trace = solve(this.algo, this.start, this.goal, { trace: true, maxExpand: MAX_EXPAND });
        this.order = this.algo === "bfs" ? "fifo" : this.algo === "dfs" ? "lifo" : "best";
        this.pos.clear();
        this.tree = null; // nothing to draw until the new layout exists
        this.hover = null;
        this.zoom = d3.zoomIdentity;
        d3.select(this.canvas).call(this.zoomer.transform, d3.zoomIdentity);
        const scrub = this.$("viz-scrub");
        scrub.max = this.trace.events.length;
        const a = byId[this.algo];
        let cap = a.blurb;
        if (this.trace.truncated) cap += ` Showing the first ${fmt(MAX_EXPAND)} expansions; the full run is in the benchmark below.`;
        this.$("viz-caption").textContent = `${cap} Drag to pan, pinch or ⌘/Ctrl-scroll to zoom, double-click to reset.`;
        this.go(0, false);
    }

    replay(k) {
        const ev = this.trace.events;
        const nodes = new Map();
        let seq = 0;
        const h0 = ev.length ? ev[0].h : 0;
        nodes.set(this.start, { s: this.start, g: 0, h: h0, f: this.order === "best" ? ev[0]?.f ?? h0 : 0, parent: null, status: "open", seq: seq++ });
        for (let i = 0; i < k; i++) {
            const e = ev[i];
            nodes.get(e.s).status = "closed";
            for (const kid of e.kids) {
                let n = nodes.get(kid.s);
                if (!n) nodes.set(kid.s, (n = { s: kid.s }));
                Object.assign(n, { g: kid.g, h: kid.h, f: kid.f, parent: e.s, status: "open", seq: seq++, kind: kid.kind });
            }
        }
        return nodes;
    }

    // -- playback ---------------------------------------------------------------

    play() {
        if (!this.trace) return;
        if (this.k >= this.trace.events.length) this.go(0, false);
        this.playing = true;
        this.$("viz-play").textContent = "❚❚";
        this.$("viz-play").setAttribute("aria-label", "Pause");
        let last = performance.now(), acc = 0;
        const tick = (now) => {
            if (!this.playing) return;
            acc += ((now - last) / 1000) * this.speed;
            last = now;
            if (acc >= 1) {
                const n = Math.floor(acc);
                acc -= n;
                this.go(Math.min(this.k + n, this.trace.events.length), this.speed <= 30);
                if (this.k >= this.trace.events.length) return this.pause();
            }
            this.raf = requestAnimationFrame(tick);
        };
        this.raf = requestAnimationFrame(tick);
    }

    pause() {
        this.playing = false;
        cancelAnimationFrame(this.raf);
        const b = this.$("viz-play");
        b.textContent = "▶";
        b.setAttribute("aria-label", "Play");
    }

    go(k, animate = true) {
        const E = this.trace.events.length;
        this.k = Math.max(0, Math.min(E, k));
        this.nodes = this.replay(this.k);
        this.done = this.k === E && this.trace.solved;
        this.current = this.k > 0 ? this.trace.events[this.k - 1].s : null;
        this.path = new Set();
        if (this.done) for (let s = this.goal; s != null; s = this.nodes.get(s)?.parent) this.path.add(s);
        this.layout(animate);
        this.updateSide();
        this.$("viz-scrub").value = this.k;
        this.$("viz-step").textContent = this.done
            ? `Solved · ${fmt(this.path.size - 1)} moves`
            : this.trace.truncated && this.k === E ? `Stopped at ${fmt(E)}` : `Step ${fmt(this.k)} of ${fmt(E)}`;
    }

    // -- layout & drawing ----------------------------------------------------

    resize() {
        const dpr = devicePixelRatio || 1;
        const { width, height } = this.canvas.getBoundingClientRect();
        if (!width) return;
        this.W = width; this.H = height;
        this.canvas.width = Math.round(width * dpr);
        this.canvas.height = Math.round(height * dpr);
        this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        if (this.nodes) this.layout(false);
    }

    layout(animate) {
        if (!this.W) return;
        const kids = new Map();
        for (const n of this.nodes.values()) {
            if (n.parent == null) continue;
            if (!kids.has(n.parent)) kids.set(n.parent, []);
            kids.get(n.parent).push(n);
        }
        for (const list of kids.values()) list.sort((a, b) => a.seq - b.seq);
        const root = d3.hierarchy(this.nodes.get(this.start), (n) => kids.get(n.s));
        const m = { l: 44, r: 12, t: 16, b: 16 };
        const iw = this.W - m.l - m.r, ih = this.H - m.t - m.b;
        d3.tree().size([iw, 1])(root);
        const depth = Math.max(1, root.height);
        this.dy = Math.min(40, ih / depth);
        this.depth = root.height;
        this.m = m;
        root.each((d) => { d.x += m.l; d.y = m.t + d.depth * this.dy; });

        // Tween from what is on screen now to the new layout.
        const from = new Map();
        const t = this.tweenT ?? 1;
        for (const [s, p] of this.pos) from.set(s, { x: p.x0 + (p.x1 - p.x0) * t, y: p.y0 + (p.y1 - p.y0) * t });
        this.pos = new Map();
        root.each((d) => {
            const prev = from.get(d.data.s) || (d.parent && from.get(d.parent.data.s)) || { x: d.x, y: d.y };
            this.pos.set(d.data.s, { x0: animate ? prev.x : d.x, y0: animate ? prev.y : d.y, x1: d.x, y1: d.y });
        });
        this.tree = root;
        this.quad = d3.quadtree(root.descendants(), (d) => d.x, (d) => d.y);

        cancelAnimationFrame(this.tweenRaf);
        if (!animate) { this.tweenT = 1; return this.draw(1); }
        const dur = Math.min(320, 900 / this.speed);
        const t0 = performance.now();
        const step = (now) => {
            const u = Math.min(1, (now - t0) / dur);
            this.tweenT = d3.easeCubicOut(u);
            this.draw(this.tweenT);
            if (u < 1) this.tweenRaf = requestAnimationFrame(step);
        };
        this.tweenT = 0;
        this.tweenRaf = requestAnimationFrame(step);
    }

    draw(t = this.tweenT ?? 1) {
        if (!this.tree || !this.W) return;
        const { ctx, c, W, H } = this;
        const z = this.zoom;
        ctx.clearRect(0, 0, W, H);
        const P = (s) => {
            const p = this.pos.get(s);
            return [z.applyX(p.x0 + (p.x1 - p.x0) * t), z.applyY(p.y0 + (p.y1 - p.y0) * t)];
        };
        const n = this.nodes.size;
        const r = (n < 150 ? 4 : n < 800 ? 3 : n < 2500 ? 2.2 : 1.6) * Math.min(2, Math.sqrt(z.k));

        // Depth guides
        ctx.font = "11px system-ui, sans-serif";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        const every = Math.max(1, Math.ceil(18 / (this.dy * z.k)));
        const tickStep = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].find((v) => v >= every) || 1000;
        for (let d = 0; d <= this.depth; d += tickStep) {
            const y = z.applyY(this.m.t + d * this.dy);
            if (y < -10 || y > H + 10) continue;
            ctx.fillStyle = c.muted;
            ctx.fillText(d === 0 ? "g = 0" : d, 34, y);
            ctx.strokeStyle = c.grid;
            ctx.lineWidth = 1;
            ctx.beginPath(); ctx.moveTo(40, Math.round(y) + 0.5); ctx.lineTo(W, Math.round(y) + 0.5); ctx.stroke();
        }

        const links = this.tree.links();
        ctx.strokeStyle = c.axis;
        ctx.lineWidth = n > 1500 ? 0.6 : 1;
        ctx.beginPath();
        for (const l of links) {
            const [x0, y0] = P(l.source.data.s), [x1, y1] = P(l.target.data.s);
            const my = (y0 + y1) / 2;
            ctx.moveTo(x0, y0);
            ctx.bezierCurveTo(x0, my, x1, my, x1, y1);
        }
        ctx.stroke();

        // Closed nodes, then open rings.
        ctx.fillStyle = c.ink2;
        ctx.beginPath();
        for (const d of this.nodes.values()) {
            if (d.status !== "closed") continue;
            const [x, y] = P(d.s);
            ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, 2 * Math.PI);
        }
        ctx.fill();
        ctx.fillStyle = c.surface;
        ctx.strokeStyle = c.accent;
        ctx.lineWidth = r > 2 ? 1.5 : 1;
        ctx.beginPath();
        for (const d of this.nodes.values()) {
            if (d.status !== "open") continue;
            const [x, y] = P(d.s);
            ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, 2 * Math.PI);
        }
        ctx.fill(); ctx.stroke();

        if (this.done) {
            ctx.strokeStyle = c.path;
            ctx.lineWidth = 2.5;
            ctx.lineCap = "round";
            ctx.beginPath();
            for (const l of links) {
                if (!this.path.has(l.target.data.s)) continue;
                const [x0, y0] = P(l.source.data.s), [x1, y1] = P(l.target.data.s);
                const my = (y0 + y1) / 2;
                ctx.moveTo(x0, y0); ctx.bezierCurveTo(x0, my, x1, my, x1, y1);
            }
            ctx.stroke();
            ctx.fillStyle = c.path;
            ctx.beginPath();
            for (const s of this.path) { const [x, y] = P(s); ctx.moveTo(x + r + 1, y); ctx.arc(x, y, r + 1, 0, 2 * Math.PI); }
            ctx.fill();
        }

        const ring = (s, fill, rr) => {
            if (s == null || !this.pos.has(s)) return;
            const [x, y] = P(s);
            ctx.beginPath(); ctx.arc(x, y, rr + 2, 0, 2 * Math.PI); ctx.fillStyle = c.surface; ctx.fill();
            ctx.beginPath(); ctx.arc(x, y, rr, 0, 2 * Math.PI); ctx.fillStyle = fill; ctx.fill();
        };
        if (!this.done) ring(this.current, c.accent, Math.max(4.5, r + 2));
        if (this.hover != null && this.pos.has(this.hover)) {
            const [x, y] = P(this.hover);
            ctx.beginPath(); ctx.arc(x, y, Math.max(6, r + 3), 0, 2 * Math.PI);
            ctx.strokeStyle = c.ink; ctx.lineWidth = 1.5; ctx.stroke();
        }
    }

    showTip(d, mx, my) {
        if (!d) { this.tip.hidden = true; this.draw(); return; }
        const n = d.data;
        this.tip.replaceChildren();
        const wrap = document.createElement("div");
        wrap.className = "tip-board";
        wrap.appendChild(staticBoard(n.s, "sm"));
        const dl = valueList(n, this.order);
        wrap.appendChild(dl);
        const status = document.createElement("div");
        status.className = "title";
        status.textContent = this.path.has(n.s) ? "On solution path" : n.s === this.current ? "Expanding" : n.status === "closed" ? "Closed" : "Open";
        this.tip.append(status, wrap);
        this.tip.hidden = false;
        const tw = this.tip.offsetWidth, th = this.tip.offsetHeight;
        this.tip.style.left = `${Math.min(mx + 14, this.W - tw - 4)}px`;
        this.tip.style.top = `${Math.max(0, this.canvas.offsetTop + my - th - 12)}px`;
        this.draw();
    }

    // -- side panel ----------------------------------------------------------

    updateSide() {
        const focus = this.done ? this.goal : this.current ?? this.start;
        const nf = this.nodes.get(focus);
        this.$("viz-now-title").textContent = this.done ? "Goal reached" : this.current == null ? "Start" : "Expanding";
        const nb = this.$("viz-now-board");
        nb.replaceWith(Object.assign(staticBoard(focus, "sm"), { id: "viz-now-board" }));
        this.$("viz-now-vals").replaceWith(Object.assign(valueList(nf, this.order), { id: "viz-now-vals" }));

        const open = [...this.nodes.values()].filter((n) => n.status === "open");
        const cmp = this.order === "fifo" ? (a, b) => a.seq - b.seq
            : this.order === "lifo" ? (a, b) => b.seq - a.seq
            : (a, b) => a.f - b.f || a.h - b.h || a.seq - b.seq;
        open.sort(cmp);
        this.$("viz-open-title").textContent = this.order === "best" ? "Next on OPEN (lowest f first)"
            : this.order === "fifo" ? "Next in queue" : "Top of stack";
        const ol = this.$("viz-open");
        ol.replaceChildren();
        if (this.done || !open.length) {
            const li = document.createElement("li");
            li.className = "empty";
            li.textContent = this.done ? "Search finished." : "Empty.";
            ol.appendChild(li);
        }
        if (!this.done) for (const n of open.slice(0, 5)) {
            const li = document.createElement("li");
            li.appendChild(staticBoard(n.s, "xs"));
            const span = document.createElement("span");
            if (this.order === "best") {
                const b = document.createElement("b");
                b.textContent = n.f;
                span.append("f = ", b, ` = ${n.g} + ${n.h}`);
                if (this.algo === "greedy") span.lastChild.textContent = `  (g = ${n.g})`;
            } else {
                span.append("g = ");
                const b = document.createElement("b");
                b.textContent = n.g;
                span.appendChild(b);
            }
            li.appendChild(span);
            ol.appendChild(li);
        }

        const closed = this.nodes.size - open.length;
        const stats = [["Closed", closed], ["On OPEN", open.length], ["Stored", this.nodes.size]];
        if (this.done) stats.push(["Solution", `${this.path.size - 1} moves`]);
        const dl = this.$("viz-stats");
        dl.replaceChildren();
        for (const [k, v] of stats) {
            const dt = document.createElement("dt"); dt.textContent = k;
            const dd = document.createElement("dd"); dd.textContent = typeof v === "number" ? fmt(v) : v;
            dl.append(dt, dd);
        }
    }
}

function valueList(n, order) {
    const dl = document.createElement("dl");
    dl.className = "vals";
    const rows = order === "best" ? [["g", n.g], ["h", n.h], ["f", n.f]] : [["g", n.g]];
    for (const [k, v] of rows) {
        const dt = document.createElement("dt"); dt.textContent = k;
        const dd = document.createElement("dd"); dd.textContent = v;
        dl.append(dt, dd);
    }
    return dl;
}
