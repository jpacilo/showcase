// Runs solvers off the main thread so the page stays responsive and timings
// are not polluted by rendering.

import { distanceTable, makeHeuristics, rng, successors } from "./puzzle.js";
import { solve, ALGORITHMS } from "./search.js";

// Browsers coarsen performance.now() (to 0.1 ms or worse in workers), so a
// run shorter than the budget is repeated and the mean time reported.
function timed(id, s, goal, budget) {
    const r = solve(id, s, goal);
    if (r.ms >= budget) return r;
    let reps = 1, total = r.ms;
    const t0 = performance.now();
    while (performance.now() - t0 < budget && reps < 200) { solve(id, s, goal); reps++; }
    r.ms = (performance.now() - t0 + total) / reps;
    return r;
}

const summary = (r) => ({ id: r.id, solved: r.solved, moves: r.solved ? r.path.length - 1 : null,
    expanded: r.expanded, generated: r.generated, memory: r.memory, ms: r.ms });

let warmed = false;
function warmup(goal) {
    if (warmed) return;
    const T = distanceTable(goal);
    for (const a of ALGORITHMS) for (const s of T.byDepth[12].slice(0, 3)) solve(a.id, s, goal);
    warmed = true;
}

self.onmessage = ({ data: msg }) => {
    const { type, token, goal } = msg;

    if (type === "puzzle") {
        warmup(goal);
        for (const a of ALGORITHMS) {
            self.postMessage({ type: "puzzle-row", token, row: summary(timed(a.id, msg.start, goal, 20)) });
        }
    }

    if (type === "profile") {
        // Mean of each heuristic over every board at each exact distance.
        const T = distanceTable(goal);
        const H = makeHeuristics(goal);
        const keys = ["misplaced", "manhattan", "linearConflict", "nilsson"];
        const rows = T.byDepth.map((states, d) => {
            const row = { d, n: states.length };
            for (const k of keys) {
                let sum = 0;
                for (const s of states) sum += H[k](s);
                row[k] = sum / states.length;
            }
            return row;
        });
        // Where Nilsson's h3 breaks consistency and admissibility, for the prose.
        let h3Inconsistent = 0, h3NotOver = 0;
        for (const s of T.states) {
            const hs = H.nilsson(s);
            if (hs <= T.dist.get(s)) h3NotOver++;
            if (successors(s).some((t) => hs > 1 + H.nilsson(t))) h3Inconsistent++;
        }
        self.postMessage({ type: "profile", token, goal, rows, stats: { h3Inconsistent, h3NotOver } });
    }

    if (type === "suite") {
        const T = distanceTable(goal);
        warmup(goal);
        const rand = rng(msg.seed);
        const depths = [];
        for (let d = 2; d <= Math.min(30, T.maxDepth); d += 2) depths.push(d);
        const total = depths.length * msg.perDepth;
        let done = 0;
        for (const d of depths) {
            const pool = T.byDepth[d];
            for (let i = 0; i < msg.perDepth; i++) {
                const s = pool[Math.floor(rand() * pool.length)];
                const rows = ALGORITHMS.map((a) => ({ ...summary(timed(a.id, s, goal, 2)), depth: d, optimal: d }));
                done++;
                self.postMessage({ type: "suite-rows", token, rows, done, total });
            }
        }
        self.postMessage({ type: "suite-done", token });
    }
};
