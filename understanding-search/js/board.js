// Board rendering. Tiles are absolutely positioned and placed with CSS
// variables (--r, --c), so a move is a transform transition.

import { decode, blankOf, ADJ } from "./puzzle.js";

export function createBoard(el, { interactive = false, onMove } = {}) {
    const tiles = new Map();
    for (let t = 1; t <= 8; t++) {
        const d = document.createElement("div");
        d.className = "tile";
        d.textContent = t;
        d.dataset.tile = t;
        el.appendChild(d);
        tiles.set(t, d);
    }
    let state = null;
    if (interactive) {
        el.classList.add("interactive");
        el.addEventListener("click", (e) => {
            const d = e.target.closest(".tile");
            if (!d || !state) return;
            const cells = decode(state);
            const q = cells.indexOf(Number(d.dataset.tile));
            const b = blankOf(state);
            if (ADJ[b].includes(q)) onMove?.(b, q);
        });
        // Arrow keys move the tile that sits on that side of the gap into it.
        el.addEventListener("keydown", (e) => {
            if (!state) return;
            const b = blankOf(state);
            const off = { ArrowLeft: 1, ArrowRight: -1, ArrowUp: 3, ArrowDown: -3 }[e.key];
            if (off === undefined) return;
            e.preventDefault();
            const q = b + off;
            if (ADJ[b].includes(q)) onMove?.(b, q);
        });
    }

    function set(s, { solved = false, goal = null } = {}) {
        state = s;
        const cells = decode(s);
        const b = blankOf(s);
        const home = goal == null ? null : decode(goal);
        cells.forEach((t, i) => {
            if (t === 0) return;
            const d = tiles.get(t);
            d.classList.toggle("home", !!home && home[i] === t);
            d.style.setProperty("--r", Math.floor(i / 3));
            d.style.setProperty("--c", i % 3);
            d.classList.toggle("movable", interactive && ADJ[b].includes(i));
        });
        el.classList.toggle("solved", solved);
        el.setAttribute("aria-label", `${el.getAttribute("aria-label")?.split(":")[0] || "Board"}: ${rows(s)}`);
    }

    return { set, get state() { return state; } };
}

/** Static board for lists, tooltips and cards. decorate(tileEl, tile, cell) may add classes. */
export function staticBoard(s, size = "sm", decorate) {
    const el = document.createElement("div");
    el.className = `board board-${size}`;
    el.setAttribute("role", "img");
    el.setAttribute("aria-label", rows(s));
    decode(s).forEach((t, i) => {
        if (t === 0) return;
        const d = document.createElement("div");
        d.className = "tile";
        d.textContent = t;
        d.style.setProperty("--r", Math.floor(i / 3));
        d.style.setProperty("--c", i % 3);
        decorate?.(d, t, i);
        el.appendChild(d);
    });
    return el;
}

export const rows = (s) => {
    const c = Array.from(decode(s), (t) => (t === 0 ? "_" : t));
    return [c.slice(0, 3), c.slice(3, 6), c.slice(6)].map((r) => r.join(" ")).join(" / ");
};
