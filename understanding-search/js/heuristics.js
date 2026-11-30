// Section 3: per-tile breakdown of each heuristic on the start board, and the
// mean-heuristic-vs-true-distance chart.

import { makeHeuristics } from "./puzzle.js";
import { staticBoard } from "./board.js";
import { lineChart, legend } from "./charts.js";

// Colours follow the A* variant that uses each heuristic in the benchmark.
export const HEUR = [
    { key: "misplaced", label: "h₁", name: "Misplaced tiles", color: "var(--s4)" },
    { key: "manhattan", label: "h₂", name: "Manhattan distance", color: "var(--s5)" },
    { key: "linearConflict", label: "LC", name: "Linear conflict", color: "var(--s7)" },
    { key: "nilsson", label: "h₃", name: "Nilsson sequence", color: "var(--s6)" },
];

export function renderCards(el, start, goal, hstar) {
    const H = makeHeuristics(goal);
    const ex = H.explain(start);
    const h2 = H.manhattan(start);
    const lcTiles = new Set(ex.conflicts.pairs.flat());
    const seqCells = new Set(ex.sequence.flagged);

    const cards = [
        {
            ...HEUR[0], value: H.misplaced(start),
            how: "Tiles that are not on their goal cell. Each needs at least one move.",
            calc: `${ex.misplaced.filter(Boolean).length} tiles`,
            deco: (d, t, i) => d.classList.add(ex.misplaced[i] ? "hl" : "dim"),
        },
        {
            ...HEUR[1], value: h2,
            how: "Grid distance from each tile to its goal cell, summed. A tile moves one cell per move.",
            calc: ex.dist.filter((v) => v > 0).join(" + ") || "0",
            deco: (d, t, i) => {
                if (!ex.dist[i]) return d.classList.add("dim");
                d.classList.add("hl");
                badge(d, ex.dist[i]);
            },
        },
        {
            ...HEUR[2], value: H.linearConflict(start),
            how: "Manhattan distance, plus 2 moves for each tile that has to step out of its goal row or column to let a reversed tile pass.",
            calc: `${h2} + 2 × ${ex.conflicts.extra}`,
            deco: (d, t) => d.classList.add(lcTiles.has(t) ? "ring" : "dim"),
        },
        {
            ...HEUR[3], value: H.nilsson(start),
            how: "Manhattan distance plus 3 × a sequence score: 2 for each border tile not followed clockwise by its goal successor, 1 if the centre is wrong.",
            calc: `${h2} + 3 × ${ex.sequence.S}`,
            deco: (d, t, i) => {
                if (seqCells.has(i)) { d.classList.add("hl"); badge(d, 2); }
                else if (i === 4 && ex.centerScored) { d.classList.add("hl"); badge(d, 1); }
                else d.classList.add("dim");
            },
        },
    ];

    el.replaceChildren();
    for (const c of cards) {
        const card = document.createElement("article");
        card.className = "hcard";
        const head = document.createElement("header");
        const key = document.createElement("i");
        key.className = "line";
        key.style.background = c.color;
        const h4 = document.createElement("h4");
        h4.textContent = `${c.label} · ${c.name}`;
        head.append(key, h4);
        const value = document.createElement("div");
        value.className = "value";
        value.textContent = c.value;
        const small = document.createElement("small");
        const over = c.value > hstar;
        small.textContent = over ? `> h* = ${hstar}` : `≤ h* = ${hstar}`;
        value.appendChild(small);
        const calc = document.createElement("div");
        calc.className = "calc";
        calc.textContent = c.calc;
        const how = document.createElement("p");
        how.className = "how";
        how.textContent = c.how;
        card.append(head, staticBoard(start, "sm", c.deco), value, calc, how);
        el.appendChild(card);
    }
}

function badge(tile, n) {
    const b = document.createElement("span");
    b.className = "badge";
    b.textContent = n;
    tile.appendChild(b);
}

export function renderProfile(chartEl, legendEl, rows, start, goal, hstar) {
    if (!rows) return;
    const H = makeHeuristics(goal);
    const maxD = rows.length - 1;
    legend(legendEl, HEUR.map((h) => ({ ...h, label: `${h.label} ${h.name.toLowerCase()}` })));
    const series = HEUR.map((h) => ({ ...h, values: rows.map((r) => ({ x: r.d, y: r[h.key] })) }));
    const marks = hstar == null ? [] : HEUR.map((h) => ({ x: hstar, y: H[h.key](start), color: h.color }));
    const yMax = Math.max(d3.max(rows, (r) => r.nilsson), ...marks.map((m) => m.y));
    lineChart(chartEl, {
        series,
        marks,
        x: { domain: [0, maxD], title: "True distance h* (moves to goal)" },
        y: { domain: [0, yMax], title: "Mean heuristic value", format: d3.format("d") },
        diagonal: true,
        height: 320,
        tipHeader: (d) => `h* = ${d}`,
        tipFormat: d3.format(".1f"),
        tipExtra: (d) => `${d3.format(",")(rows[d].n)} boards at this distance`,
    });
}
