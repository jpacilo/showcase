// Search algorithms over the 8-puzzle state graph.
//
// Every solver returns the same record:
//   { solved, path, expanded, generated, memory, ms }
// expanded  - states removed from the frontier and expanded
// generated - successor states produced (including duplicates that were discarded)
// memory    - peak number of states held at once (frontier + explored set for
//             graph search; the current path for IDA*)
//
// With { trace: true } the graph-search solvers also return `events`, one per
// expansion, which the visualiser replays to rebuild OPEN/CLOSED at any step.

import { successors, makeHeuristics } from "./puzzle.js";

export const ALGORITHMS = [
    { id: "bfs", name: "Breadth-first search", label: "BFS", family: "Uninformed", h: null,
        frontier: "FIFO queue", next: "Oldest board", optimal: true, memory: "O(bᵈ)",
        line: "Explores level by level. Optimal with unit costs, but stores every level.",
        blurb: "Expands boards in the order they were discovered. Optimal for unit-cost moves, but the frontier grows with every level." },
    { id: "dfs", name: "Depth-first search", label: "DFS", family: "Uninformed", h: null,
        frontier: "LIFO stack", next: "Newest board", optimal: false, memory: "O(bᵈ)",
        line: "Follows one branch as deep as it goes. Finds a solution, rarely a short one.",
        blurb: "Always follows the newest board. Finds a solution, rarely a short one." },
    { id: "greedy", name: "Greedy best-first search", label: "Greedy · h₂", family: "Informed", h: "manhattan",
        frontier: "Priority queue", next: "Min h", optimal: false, memory: "O(bᵈ)",
        line: "Chases the board that looks closest and ignores the moves already spent.",
        blurb: "Orders OPEN by h alone and ignores the cost already paid. Fast, not optimal." },
    { id: "astar-h1", name: "A* search", label: "A* · h₁", family: "A*", h: "misplaced",
        frontier: "Priority queue", next: "Min g + h", optimal: true, memory: "O(bᵈ)",
        line: "Counts misplaced tiles. Admissible, but a weak estimate.",
        blurb: "A* with the misplaced-tiles count." },
    { id: "astar-h2", name: "A* search", label: "A* · h₂", family: "A*", h: "manhattan",
        frontier: "Priority queue", next: "Min g + h", optimal: true, memory: "O(bᵈ)",
        line: "Sums each tile's grid distance to its goal cell.",
        blurb: "A* with summed Manhattan distance." },
    { id: "astar-h3", name: "A* search", label: "A* · h₃", family: "A*", h: "nilsson",
        frontier: "Priority queue", next: "Min g + h", optimal: false, memory: "O(bᵈ)",
        line: "Nilsson's sequence score. Overestimates, so it is fast but can return longer paths.",
        blurb: "A* with Nilsson's sequence score. Inadmissible, so CLOSED boards may be reopened." },
    { id: "astar-lc", name: "A* search", label: "A* · LC", family: "A*", h: "linearConflict",
        frontier: "Priority queue", next: "Min g + h", optimal: true, memory: "O(bᵈ)",
        line: "Manhattan distance plus 2 for each tile that must leave a reversed row or column.",
        blurb: "A* with Manhattan distance plus linear conflicts." },
    { id: "idastar", name: "Iterative-deepening A*", label: "IDA* · LC", family: "Memory-bounded", h: "linearConflict",
        frontier: "Path stack", next: "Depth-first, f ≤ bound", optimal: true, memory: "O(d)",
        line: "Repeated depth-first passes under a rising f bound. Tiny memory, some repeated work.",
        blurb: "Depth-first search under a rising f-bound. Re-expands boards, but memory is just the current path." },
];

export const HEURISTICS = {
    misplaced: { label: "h₁ · misplaced tiles", short: "h₁" },
    manhattan: { label: "h₂ · Manhattan distance", short: "h₂" },
    nilsson: { label: "h₃ · Nilsson sequence score", short: "h₃" },
    linearConflict: { label: "LC · linear conflict", short: "LC" },
};

export const byId = Object.fromEntries(ALGORITHMS.map((a) => [a.id, a]));

export function solve(id, start, goal, opts = {}) {
    const algo = byId[id];
    const H = makeHeuristics(goal);
    const h = algo.h ? H[algo.h] : H.zero;
    const t0 = performance.now();
    let res;
    switch (id) {
        case "bfs": res = blind(start, goal, "fifo", opts); break;
        case "dfs": res = blind(start, goal, "lifo", opts); break;
        case "greedy": res = bestFirst(start, goal, h, { ...opts, greedy: true }); break;
        case "idastar": res = idaStar(start, goal, h, opts); break;
        default: res = bestFirst(start, goal, h, opts);
    }
    res.ms = performance.now() - t0;
    res.id = id;
    return res;
}

function tracePath(parent, s) {
    const path = [];
    for (let n = s; n !== undefined; n = parent.get(n)) path.push(n);
    return path.reverse();
}

// ---------------------------------------------------------------------------
// BFS / DFS. Graph search with a discovered set; the goal test happens when a
// state is generated, which is the standard (and cheapest) form for both.

function blind(start, goal, order, { trace = false, maxExpand = Infinity } = {}) {
    const parent = new Map([[start, undefined]]);
    const depth = new Map([[start, 0]]);
    const frontier = [start];
    let head = 0, expanded = 0, generated = 0, memory = 1;
    const events = trace ? [] : null;

    if (start === goal) return { solved: true, path: [start], expanded, generated, memory, events };

    while (head < frontier.length) {
        if (expanded >= maxExpand) return { solved: false, truncated: true, path: [], expanded, generated, memory, events };
        const s = order === "fifo" ? frontier[head++] : frontier.pop();
        expanded++;
        const g = depth.get(s);
        const kids = trace ? [] : null;
        let found = false;
        const succ = successors(s);
        // DFS pushes in reverse so the first move order is explored first.
        if (order === "lifo") succ.reverse();
        for (const t of succ) {
            generated++;
            if (parent.has(t)) continue;
            parent.set(t, s);
            depth.set(t, g + 1);
            frontier.push(t);
            if (trace) kids.push({ s: t, g: g + 1, h: 0, f: g + 1, kind: "new" });
            if (t === goal) { found = true; break; }
        }
        memory = Math.max(memory, parent.size);
        if (trace) events.push({ s, g, h: 0, f: g, kids });
        if (found) return { solved: true, path: tracePath(parent, goal), expanded, generated, memory, events };
    }
    return { solved: false, path: [], expanded, generated, memory, events };
}

// ---------------------------------------------------------------------------
// Best-first search with OPEN and CLOSED, following Nilsson's (1980)
// formulation:
//  - pop the OPEN state with the smallest f (ties: smaller h, then FIFO)
//  - a successor seen before keeps the smaller g; its pointer is redirected,
//    and if it was already on CLOSED it is moved back to OPEN (step 7).
// With greedy: true, f = h and states are never revisited.
//
// OPEN is a binary heap with lazy deletion: an improved state is pushed again
// and the stale entry is skipped when it surfaces.

class Heap {
    constructor() { this.a = []; }
    get size() { return this.a.length; }
    less(x, y) { return x.f !== y.f ? x.f < y.f : x.h !== y.h ? x.h < y.h : x.seq < y.seq; }
    push(e) {
        const a = this.a;
        a.push(e);
        let i = a.length - 1;
        while (i > 0) {
            const p = (i - 1) >> 1;
            if (!this.less(a[i], a[p])) break;
            [a[i], a[p]] = [a[p], a[i]];
            i = p;
        }
    }
    pop() {
        const a = this.a, top = a[0], last = a.pop();
        if (a.length) {
            a[0] = last;
            let i = 0;
            for (;;) {
                const l = 2 * i + 1, r = l + 1;
                let m = i;
                if (l < a.length && this.less(a[l], a[m])) m = l;
                if (r < a.length && this.less(a[r], a[m])) m = r;
                if (m === i) break;
                [a[i], a[m]] = [a[m], a[i]];
                i = m;
            }
        }
        return top;
    }
}

function bestFirst(start, goal, h, { trace = false, greedy = false, maxExpand = Infinity } = {}) {
    const gBest = new Map([[start, 0]]);
    const parent = new Map([[start, undefined]]);
    const closed = new Set();
    const open = new Heap();
    const events = trace ? [] : null;
    let seq = 0, expanded = 0, generated = 0, memory = 1;

    const h0 = h(start);
    open.push({ s: start, g: 0, h: h0, f: h0, seq: seq++ });

    while (open.size) {
        if (expanded >= maxExpand) return { solved: false, truncated: true, path: [], expanded, generated, memory, events };
        const e = open.pop();
        if (closed.has(e.s) || e.g !== gBest.get(e.s)) continue; // stale entry
        closed.add(e.s);
        expanded++;

        if (e.s === goal) {
            if (trace) events.push({ s: e.s, g: e.g, h: e.h, f: e.f, kids: [] });
            return { solved: true, path: tracePath(parent, goal), expanded, generated, memory, events };
        }

        const kids = trace ? [] : null;
        for (const t of successors(e.s)) {
            generated++;
            const g = e.g + 1;
            const old = gBest.get(t);
            let kind;
            if (old === undefined) kind = "new";
            else if (!greedy && g < old) kind = closed.has(t) ? "reopen" : "better";
            else continue;
            if (kind === "reopen") closed.delete(t);
            gBest.set(t, g);
            parent.set(t, e.s);
            const ht = h(t);
            const f = greedy ? ht : g + ht;
            open.push({ s: t, g, h: ht, f, seq: seq++ });
            if (trace) kids.push({ s: t, g, h: ht, f, kind });
        }
        memory = Math.max(memory, gBest.size);
        if (trace) events.push({ s: e.s, g: e.g, h: e.h, f: e.f, kids });
    }
    return { solved: false, path: [], expanded, generated, memory, events };
}

// ---------------------------------------------------------------------------
// IDA*: repeated depth-first passes, each pruning at f > bound; the next bound
// is the smallest f that was pruned. No explored set, so memory is O(depth).

function idaStar(start, goal, h, { limit = 2e7 } = {}) {
    const path = [start];
    const onPath = new Set([start]);
    let expanded = 0, generated = 0, memory = 1, aborted = false;
    const FOUND = -1;

    function search(s, g, bound) {
        const f = g + h(s);
        if (f > bound) return f;
        if (s === goal) return FOUND;
        if (++expanded > limit) { aborted = true; return Infinity; }
        let min = Infinity;
        for (const t of successors(s)) {
            generated++;
            if (onPath.has(t)) continue;
            path.push(t); onPath.add(t);
            memory = Math.max(memory, path.length);
            const r = search(t, g + 1, bound);
            if (r === FOUND) return FOUND;
            if (r < min) min = r;
            path.pop(); onPath.delete(t);
        }
        return min;
    }

    let bound = h(start);
    for (;;) {
        const r = search(start, 0, bound);
        if (r === FOUND) return { solved: true, path: path.slice(), expanded, generated, memory };
        if (r === Infinity || aborted) return { solved: false, path: [], expanded, generated, memory };
        bound = r;
    }
}
