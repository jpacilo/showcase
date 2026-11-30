// D3 chart helpers. The browser only draws: every value comes from data/*.json,
// which the Python experiments produce. Same anatomy as the 8-puzzle page:
// hairline grid, 2px lines, ringed markers, one crosshair tooltip, selective end labels.

const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

export function lineChart(el, {
    series,                 // [{ key, label, color, values: [{x, y}], dots, width, muted }]
    x: xOpt, y: yOpt,       // { domain, title, log, format, ticks }
    height = 300,
    refs = [],              // [{ axis: "x" | "y", value, label, anchor }]
    marks = [],             // [{ x, y, color, label, dy }]
    hidden = new Set(),
    endLabels = true,
    tipHeader = (x) => x,
    tipFormat = (v) => v,
    tipExtra = () => null,
}) {
    const W = el.clientWidth || 600;
    const narrow = W < 520;
    const shown = series.filter((s) => !hidden.has(s.key));
    // Reserve exactly enough room on the right for the longest end label.
    const endTexts = endLabels && !narrow ? shown.filter((s) => !s.muted && s.label).map((s) => s.endLabel || s.label) : [];
    const m = { t: 14, r: endTexts.length ? Math.ceil(d3.max(endTexts, (t) => textWidth(t))) + 14 : 16, b: 46, l: 52 };
    const iw = W - m.l - m.r, ih = height - m.t - m.b;

    const x = (xOpt.log ? d3.scaleLog() : d3.scaleLinear()).domain(xOpt.domain).range([0, iw]);
    const y = (yOpt.log ? d3.scaleLog() : d3.scaleLinear()).domain(yOpt.domain).range([ih, 0]);
    if (!yOpt.log && yOpt.nice !== false) y.nice();

    const svg = d3.select(el).selectAll("svg").data([0]).join("svg").attr("viewBox", `0 0 ${W} ${height}`).attr("height", height);
    svg.selectAll("*").remove();
    svg.attr("role", "img").attr("aria-label", `${yOpt.title} against ${xOpt.title}`);
    const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);

    const yTicks = yOpt.ticks || (yOpt.log ? logTicks(y) : y.ticks(5));
    g.append("g").attr("class", "grid").selectAll("line").data(yTicks).join("line")
        .attr("x1", 0).attr("x2", iw).attr("y1", (d) => y(d) + 0.5).attr("y2", (d) => y(d) + 0.5);
    const xAxis = d3.axisBottom(x).tickSizeOuter(0).tickPadding(8);
    if (xOpt.ticks) xAxis.tickValues(xOpt.ticks);
    else if (xOpt.log) xAxis.tickValues(logTicks(x));
    else xAxis.ticks(narrow ? 5 : 8);
    if (xOpt.format) xAxis.tickFormat(xOpt.format);
    else if (xOpt.log) xAxis.tickFormat(d3.format("~s"));
    g.append("g").attr("transform", `translate(0,${ih})`).call(xAxis);
    g.append("g").call(d3.axisLeft(y).tickValues(yTicks).tickFormat(yOpt.format || d3.format("~s")).tickSize(0).tickPadding(8))
        .call((a) => a.select(".domain").remove());
    g.append("text").attr("class", "axis-title").attr("x", iw / 2).attr("y", ih + 40).attr("text-anchor", "middle").text(xOpt.title);
    g.append("text").attr("class", "axis-title").attr("transform", `translate(${-m.l + 12},${ih / 2}) rotate(-90)`)
        .attr("text-anchor", "middle").text(yOpt.title);

    for (const r of refs) {
        if (r.axis === "y") {
            const yy = y(r.value);
            g.append("line").attr("class", "ref").attr("x1", 0).attr("x2", iw).attr("y1", yy).attr("y2", yy);
            if (r.label) g.append("text").attr("class", "ref-label").attr("x", r.anchor === "start" ? 4 : iw - 4).attr("y", yy - 6)
                .attr("text-anchor", r.anchor === "start" ? "start" : "end").text(r.label);
        } else {
            const xx = x(r.value);
            g.append("line").attr("class", r.faint ? "ref faint" : "ref").attr("x1", xx).attr("x2", xx).attr("y1", 0).attr("y2", ih);
            if (r.label) g.append("text").attr("class", "ref-label").attr("x", xx + 6).attr("y", r.top ? 10 : ih - 8).text(r.label);
        }
    }

    const ok = (d) => d.y != null && Number.isFinite(d.y) && (!yOpt.log || d.y > 0);
    const line = d3.line().x((d) => x(d.x)).y((d) => y(d.y)).defined(ok);
    const lines = g.append("g").attr("fill", "none").attr("stroke-linejoin", "round").attr("stroke-linecap", "round");
    for (const s of shown) {
        lines.append("path").datum(s.values).attr("stroke", s.color).attr("stroke-width", s.width || 2)
            .attr("opacity", s.muted ? 0.35 : 1).attr("d", line);
    }
    const dots = g.append("g");
    for (const s of shown) {
        const showDots = s.dots ?? s.values.length <= 24;
        if (!showDots) continue;
        dots.selectAll(null).data(s.values.filter(ok)).join("circle")
            .attr("cx", (d) => x(d.x)).attr("cy", (d) => y(d.y)).attr("r", 3.5)
            .attr("fill", s.color).attr("stroke", "var(--surface)").attr("stroke-width", 1.5).attr("opacity", s.muted ? 0.35 : 1);
    }
    for (const mk of marks) {
        g.append("circle").attr("cx", x(mk.x)).attr("cy", y(mk.y)).attr("r", 5)
            .attr("fill", mk.color || "var(--ink)").attr("stroke", "var(--surface)").attr("stroke-width", 2);
        if (!mk.label) continue;
        if (mk.dy != null) {
            g.append("text").attr("class", "annot").attr("x", x(mk.x)).attr("y", y(mk.y) + mk.dy)
                .attr("text-anchor", mk.anchor || "middle").text(mk.label);
            continue;
        }
        // No fixed offset: try spots around the marker and keep the first whose box no line crosses
        // (or, failing that, the one crossed least).
        const cx = x(mk.x), cy = y(mk.y), w = textWidth(mk.label, 11), h = 12;
        const spots = [
            { dx: 0, dy: -12, anchor: "middle" }, { dx: 0, dy: 20, anchor: "middle" },
            { dx: 10, dy: -10, anchor: "start" }, { dx: -10, dy: -10, anchor: "end" },
            { dx: 10, dy: 18, anchor: "start" }, { dx: -10, dy: 18, anchor: "end" },
            { dx: 0, dy: -22, anchor: "middle" }, { dx: 0, dy: 30, anchor: "middle" },
        ];
        const box = (sp) => {
            const x0 = sp.anchor === "middle" ? cx + sp.dx - w / 2 : sp.anchor === "start" ? cx + sp.dx : cx + sp.dx - w;
            return { x0: x0 - 4, x1: x0 + w + 4, y0: cy + sp.dy - h - 1, y1: cy + sp.dy + 5 };
        };
        const hits = (b) => {
            if (b.x0 < 0 || b.x1 > iw + m.r || b.y0 < 0 || b.y1 > ih) return Infinity;
            let n = 0;
            for (const sr of shown) {
                const pts = sr.values.filter(ok).map((d) => [x(d.x), y(d.y)]);
                for (let i = 1; i < pts.length; i++) {
                    const [ax, ay] = pts[i - 1], [bx, by] = pts[i];
                    if (Math.max(ax, bx) < b.x0 || Math.min(ax, bx) > b.x1) continue;
                    for (let t = 0; t <= 1; t += 0.05) {
                        const px = ax + t * (bx - ax), py = ay + t * (by - ay);
                        if (px >= b.x0 && px <= b.x1 && py >= b.y0 && py <= b.y1) { n++; break; }
                    }
                }
            }
            return n;
        };
        const best = spots.map((sp) => ({ sp, n: hits(box(sp)) })).reduce((a, c) => (c.n < a.n ? c : a));
        g.append("text").attr("class", "annot").attr("x", cx + best.sp.dx).attr("y", cy + best.sp.dy)
            .attr("text-anchor", best.sp.anchor).text(mk.label);
    }

    if (endLabels && !narrow) {
        // Stack labels 13px apart in value order, then pull any that fall below the plot back up,
        // so they never spill onto the x-axis.
        const ends = shown.filter((s) => !s.muted && s.label).map((s) => ({ s, last: [...s.values].reverse().find(ok) }))
            .filter((e) => e.last).sort((a, b) => y(a.last.y) - y(b.last.y));
        const ys = ends.map((e) => y(e.last.y));
        for (let i = 1; i < ys.length; i++) ys[i] = Math.max(ys[i], ys[i - 1] + 13);
        for (let i = ys.length - 1; i >= 0; i--) ys[i] = Math.min(ys[i], i === ys.length - 1 ? ih : ys[i + 1] - 13);
        ends.forEach(({ s, last }, i) => g.append("text").attr("class", "label").attr("x", x(last.x) + 8).attr("y", ys[i])
            .attr("dy", "0.32em").text(s.endLabel || s.label));
    }

    // Crosshair + one tooltip listing every visible series at the hovered x.
    const xs = [...new Set(shown.flatMap((s) => s.values.filter(ok).map((d) => d.x)))].sort((a, b) => a - b);
    const cross = g.append("line").attr("y1", 0).attr("y2", ih).attr("stroke", "var(--axis)").attr("opacity", 0);
    const hl = g.append("g");
    const tip = d3.select(el).selectAll(".tooltip").data([0]).join("div").attr("class", "tooltip").attr("hidden", true);
    g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "transparent")
        .on("pointermove", (e) => {
            const [px] = d3.pointer(e);
            const xv = xs[d3.minIndex(xs, (v) => Math.abs(x(v) - px))];
            if (xv == null) return;
            cross.attr("x1", x(xv)).attr("x2", x(xv)).attr("opacity", 1);
            const rows = shown.map((s) => ({ s, d: nearest(s.values.filter(ok), xv) }))
                .filter((r) => r.d && Math.abs(x(r.d.x) - x(xv)) < 6).sort((a, b) => b.d.y - a.d.y);
            hl.selectAll("circle").data(rows).join("circle").attr("cx", (r) => x(r.d.x)).attr("cy", (r) => y(r.d.y))
                .attr("r", 4).attr("fill", (r) => r.s.color).attr("stroke", "var(--surface)").attr("stroke-width", 2);
            const node = tip.node();
            node.replaceChildren(div("title", tipHeader(xv)));
            for (const { s, d } of rows) {
                const r = div("row");
                const name = document.createElement("span");
                const key = document.createElement("i");
                key.className = "key";
                key.style.background = s.color;
                name.append(key, s.label);
                const v = document.createElement("b");
                v.textContent = tipFormat(d.y, s, d);
                r.append(name, v);
                node.appendChild(r);
            }
            const extra = tipExtra(xv, rows);
            if (extra) node.appendChild(div("extra", extra));
            tip.attr("hidden", null);
            const tw = node.offsetWidth;
            const left = m.l + x(xv) + 14 + tw > W ? m.l + x(xv) - tw - 14 : m.l + x(xv) + 14;
            tip.style("left", `${Math.max(0, left)}px`).style("top", `${m.t}px`);
        })
        .on("pointerleave", () => { cross.attr("opacity", 0); hl.selectAll("*").remove(); tip.attr("hidden", true); });
}

function nearest(values, xv) {
    let best = null;
    for (const d of values) if (!best || Math.abs(d.x - xv) < Math.abs(best.x - xv)) best = d;
    return best;
}

function div(cls, text) {
    const d = document.createElement("div");
    d.className = cls;
    if (text != null) d.textContent = text;
    return d;
}

function logTicks(s) {
    const [lo, hi] = s.domain();
    const out = [];
    for (let p = Math.ceil(Math.log10(lo) - 1e-9); p <= Math.floor(Math.log10(hi) + 1e-9); p++) out.push(10 ** p);
    if (out.length < 3) {  // short ranges: add 2x and 5x
        const more = [];
        for (let p = Math.floor(Math.log10(lo)); p <= Math.ceil(Math.log10(hi)); p++)
            for (const k of [1, 2, 5]) { const v = k * 10 ** p; if (v >= lo && v <= hi) more.push(v); }
        return more;
    }
    return out;
}

export function legend(el, items, { interactive = false, onToggle, kind = "line" } = {}) {
    el.replaceChildren();
    for (const it of items) {
        const b = document.createElement(interactive ? "button" : "span");
        const k = document.createElement("i");
        k.className = kind;
        k.style.background = it.color;
        b.append(k, it.label);
        if (interactive) {
            b.type = "button";
            b.setAttribute("aria-pressed", String(it.on !== false));
            b.addEventListener("click", () => {
                const on = b.getAttribute("aria-pressed") !== "true";
                b.setAttribute("aria-pressed", String(on));
                onToggle?.(it.key, on);
            });
        }
        el.appendChild(b);
    }
}

// Confusion matrix: rows are true classes, columns predictions; one-hue sequential scale.
function rowDiv(name, value) {
    const r = div("row");
    const a = document.createElement("span");
    a.textContent = name;
    const b = document.createElement("b");
    b.textContent = value;
    r.append(a, b);
    return r;
}

// Draw raw RGB bytes (base64) onto a canvas, one canvas pixel per image pixel.
export function drawRGB(canvas, b64, w, h) {
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(w, h);
    for (let i = 0, j = 0; i < w * h; i++, j += 3) {
        img.data[4 * i] = bytes[j];
        img.data[4 * i + 1] = bytes[j + 1];
        img.data[4 * i + 2] = bytes[j + 2];
        img.data[4 * i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
}

// Re-draw charts when the width or theme changes.
const redraws = [];
export function onRedraw(fn) { redraws.push(fn); fn(); }
let rt;
let lastW = window.innerWidth;
window.addEventListener("resize", () => {
    if (window.innerWidth === lastW) return;
    lastW = window.innerWidth;
    clearTimeout(rt);
    rt = setTimeout(() => redraws.forEach((f) => f()), 150);
});
new MutationObserver(() => redraws.forEach((f) => f())).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => redraws.forEach((f) => f()));

// Width of chart text (weight 500 in the page font), measured off-screen.
let measureCtx;
function textWidth(str, size = 12) {
    measureCtx ||= document.createElement("canvas").getContext("2d");
    measureCtx.font = `500 ${size}px ${getComputedStyle(document.body).fontFamily}`;
    return measureCtx.measureText(str).width;
}
