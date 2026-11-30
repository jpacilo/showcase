// Small D3 line-chart helper shared by the heuristic and benchmark charts:
// hairline grid, 2px lines, ringed markers, crosshair + one tooltip listing
// every series at the hovered x, and selective end labels.

export function lineChart(el, {
    series,              // [{ key, label, color, values: [{x, y}] }]
    x: xOpt, y: yOpt,    // { domain, title, log, format }
    height = 300,
    marks = [],          // extra dots: [{ x, y, color, title }]
    diagonal = false,    // draw y = x reference
    endLabels = true,
    tipHeader = (x) => x,
    tipExtra = () => null,
    tipFormat = (v) => v,
}) {
    const W = el.clientWidth || 600;
    const narrow = W < 520;
    const m = { t: 12, r: endLabels && !narrow ? 76 : 16, b: 48, l: 52 };
    const iw = W - m.l - m.r, ih = height - m.t - m.b;

    const x = d3.scaleLinear().domain(xOpt.domain).range([0, iw]);
    const y = (yOpt.log ? d3.scaleLog() : d3.scaleLinear()).domain(yOpt.domain).range([ih, 0]);
    if (!yOpt.log) y.nice();

    const svg = d3.select(el).selectAll("svg").data([0]).join("svg").attr("viewBox", `0 0 ${W} ${height}`).attr("height", height);
    svg.selectAll("*").remove();
    const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);

    const yTicks = yOpt.log ? logTicks(y) : y.ticks(5);
    g.append("g").attr("class", "grid").selectAll("line").data(yTicks).join("line")
        .attr("x1", 0).attr("x2", iw).attr("y1", (d) => y(d) + 0.5).attr("y2", (d) => y(d) + 0.5);
    g.append("g").attr("transform", `translate(0,${ih})`)
        .call(d3.axisBottom(x).ticks(narrow ? 5 : 10).tickSizeOuter(0).tickPadding(8));
    g.append("g").call(d3.axisLeft(y).tickValues(yTicks).tickFormat(yOpt.format || d3.format("~s")).tickSize(0).tickPadding(8))
        .call((a) => a.select(".domain").remove());
    g.append("text").attr("class", "axis-title").attr("x", iw / 2).attr("y", ih + 42).attr("text-anchor", "middle").text(xOpt.title);
    g.append("text").attr("class", "axis-title").attr("transform", `translate(${-m.l + 12},${ih / 2}) rotate(-90)`)
        .attr("text-anchor", "middle").text(yOpt.title);

    if (diagonal) {
        const [x0, x1] = x.domain();
        const top = Math.min(x1, y.domain()[1]);
        const lo = Math.max(x0, yOpt.log ? y.domain()[0] : x0);
        g.append("line").attr("x1", x(lo)).attr("y1", y(lo)).attr("x2", x(top)).attr("y2", y(top))
            .attr("stroke", "var(--muted)").attr("stroke-width", 1).attr("opacity", 0.7);
        const lx = top * 0.88;
        g.append("text").attr("class", "label").attr("x", x(lx)).attr("y", y(lx) - 8)
            .attr("text-anchor", "end").style("fill", "var(--muted)").style("font-weight", 400).text(diagonal === true ? "h = h*" : diagonal);
    }

    const line = d3.line().x((d) => x(d.x)).y((d) => y(d.y)).defined((d) => d.y != null && (!yOpt.log || d.y > 0));
    const lines = g.append("g").attr("fill", "none").attr("stroke-width", 2).attr("stroke-linejoin", "round").attr("stroke-linecap", "round");
    for (const s of series) lines.append("path").datum(s.values).attr("stroke", s.color).attr("d", line).attr("data-key", s.key);

    const dots = g.append("g");
    for (const s of series) {
        dots.selectAll(null).data(s.values.filter((d) => d.y != null && (!yOpt.log || d.y > 0))).join("circle")
            .attr("cx", (d) => x(d.x)).attr("cy", (d) => y(d.y)).attr("r", s.values.length > 20 ? 0 : 3)
            .attr("fill", s.color).attr("stroke", "var(--surface)").attr("stroke-width", 1.5);
    }
    for (const mk of marks) {
        g.append("circle").attr("cx", x(mk.x)).attr("cy", y(mk.y)).attr("r", 5)
            .attr("fill", mk.color).attr("stroke", "var(--surface)").attr("stroke-width", 2);
    }

    // End labels: keep a label only if it doesn't collide with one already placed.
    if (endLabels && !narrow) {
        const placed = [];
        const ends = series.map((s) => ({ s, last: [...s.values].reverse().find((d) => d.y != null) }))
            .filter((e) => e.last).sort((a, b) => y(a.last.y) - y(b.last.y));
        for (const { s, last } of ends) {
            const yy = y(last.y);
            if (placed.some((p) => Math.abs(p - yy) < 13)) continue;
            placed.push(yy);
            g.append("text").attr("class", "label").attr("x", x(last.x) + 8).attr("y", yy).attr("dy", "0.32em").text(s.label);
        }
    }

    // Crosshair + tooltip.
    const xs = [...new Set(series.flatMap((s) => s.values.map((d) => d.x)))].sort((a, b) => a - b);
    const cross = g.append("line").attr("y1", 0).attr("y2", ih).attr("stroke", "var(--axis)").attr("opacity", 0);
    const tip = d3.select(el).selectAll(".tooltip").data([0]).join("div").attr("class", "tooltip").attr("hidden", true);
    g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "transparent")
        .on("pointermove", (e) => {
            const [px] = d3.pointer(e);
            const xv = xs[d3.minIndex(xs, (v) => Math.abs(x(v) - px))];
            if (xv == null) return;
            cross.attr("x1", x(xv)).attr("x2", x(xv)).attr("opacity", 1);
            const rows = series.map((s) => ({ s, d: s.values.find((v) => v.x === xv) }))
                .filter((r) => r.d && r.d.y != null).sort((a, b) => b.d.y - a.d.y);
            const node = tip.node();
            node.replaceChildren();
            const head = document.createElement("div");
            head.className = "title";
            head.textContent = tipHeader(xv);
            node.appendChild(head);
            for (const { s, d } of rows) {
                const r = document.createElement("div");
                r.className = "row";
                const name = document.createElement("span");
                const key = document.createElement("i");
                key.className = "key";
                key.style.background = s.color;
                name.append(key, s.label);
                const v = document.createElement("b");
                v.textContent = tipFormat(d.y);
                r.append(name, v);
                node.appendChild(r);
            }
            const extra = tipExtra(xv);
            if (extra) {
                const ex = document.createElement("div");
                ex.style.marginTop = "6px";
                ex.textContent = extra;
                node.appendChild(ex);
            }
            tip.attr("hidden", null);
            const tw = node.offsetWidth;
            const left = m.l + x(xv) + 14 + tw > W ? m.l + x(xv) - tw - 14 : m.l + x(xv) + 14;
            tip.style("left", `${left}px`).style("top", `${m.t}px`);
        })
        .on("pointerleave", () => { cross.attr("opacity", 0); tip.attr("hidden", true); });
}

function logTicks(y) {
    const [lo, hi] = y.domain();
    const out = [];
    for (let p = Math.ceil(Math.log10(lo)); p <= Math.floor(Math.log10(hi)); p++) out.push(10 ** p);
    return out;
}

export function legend(el, items, { interactive = false, onToggle } = {}) {
    el.replaceChildren();
    for (const it of items) {
        const b = document.createElement(interactive ? "button" : "span");
        const k = document.createElement("i");
        k.className = "line";
        k.style.background = it.color;
        b.append(k, it.label);
        if (interactive) {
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
