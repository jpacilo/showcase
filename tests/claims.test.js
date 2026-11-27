// Checks every number the page states, plus solver correctness, against an
// exhaustive enumeration of the state space. Run with `npm test` (Node 18+).

import test from "node:test";
import assert from "node:assert/strict";
import { GOALS, distanceTable, makeHeuristics, successors, solvable, rng } from "../js/puzzle.js";
import { solve, ALGORITHMS } from "../js/search.js";

const OPTIMAL = ALGORITHMS.filter((a) => a.optimal).map((a) => a.id);

for (const [key, goal] of Object.entries(GOALS)) {
    const T = distanceTable(goal);
    const H = makeHeuristics(goal);

    test(`${key}: 181,440 reachable boards, all with the goal's parity`, () => {
        assert.equal(T.states.length, 181440);
        for (const s of T.states) assert.ok(solvable(s, goal));
    });

    test(`${key}: h1 <= h2 <= LC <= h* on every board`, () => {
        for (const s of T.states) {
            const d = T.dist.get(s), h1 = H.misplaced(s), h2 = H.manhattan(s), lc = H.linearConflict(s);
            assert.ok(h1 <= h2 && h2 <= lc && lc <= d, `board ${s}`);
        }
    });

    test(`${key}: h1, h2 and LC are consistent`, () => {
        for (const k of ["misplaced", "manhattan", "linearConflict"])
            for (const s of T.states)
                for (const t of successors(s)) assert.ok(H[k](s) <= 1 + H[k](t), `${k} on ${s} -> ${t}`);
    });

    test(`${key}: optimal solvers return shortest paths (seeded sample)`, () => {
        const rand = rng(7);
        for (let i = 0; i < 150; i++) {
            const s = T.states[Math.floor(rand() * T.states.length)];
            for (const id of OPTIMAL) {
                const r = solve(id, s, goal);
                assert.equal(r.path.length - 1, T.dist.get(s), `${id} on ${s}`);
                r.path.slice(1).forEach((b, j) => assert.ok(successors(r.path[j]).includes(b), `${id}: illegal move`));
            }
        }
    });
}

test("hardest board: 30 moves for the spiral goal, 31 for row-major", () => {
    assert.equal(distanceTable(GOALS.spiral).maxDepth, 30);
    assert.equal(distanceTable(GOALS.rowmajor).maxDepth, 31);
});

test("spiral goal: h3 is inconsistent on 63,356 boards and <= h* on only 4", () => {
    const goal = GOALS.spiral, T = distanceTable(goal), H = makeHeuristics(goal);
    let inconsistent = 0, notOver = 0;
    for (const s of T.states) {
        const hs = H.nilsson(s);
        if (hs <= T.dist.get(s)) notOver++;
        if (successors(s).some((t) => hs > 1 + H.nilsson(t))) inconsistent++;
    }
    assert.equal(inconsistent, 63356);
    assert.equal(notOver, 4);
});

test("examples: optimal lengths and the Example 1 expansion counts quoted on the page", () => {
    assert.equal(distanceTable(GOALS.spiral).dist.get(216408753), 18);
    assert.equal(distanceTable(GOALS.spiral).dist.get(283164705), 5);
    assert.equal(distanceTable(GOALS.rowmajor).dist.get(123450678), 13);
    assert.equal(solve("astar-h1", 216408753, GOALS.spiral).expanded, 1109);
    assert.equal(solve("astar-lc", 216408753, GOALS.spiral).expanded, 78);
});
