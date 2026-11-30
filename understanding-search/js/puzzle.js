// 8-puzzle primitives.
//
// A state is packed into a single integer: the nine decimal digits are the
// tiles in row-major order and 0 is the blank. 216408753 is
//   2 1 6
//   4 _ 8
//   7 5 3
// Integers make hashing, equality and Map lookups cheap, and a move is two
// additions: sliding tile t from cell q into the blank at cell b adds
// t*10^(8-b) and subtracts t*10^(8-q).

export const SIZE = 9;
export const SIDE = 3;
const POW = Array.from({ length: SIZE }, (_, i) => 10 ** (SIZE - 1 - i));

// Neighbours of each cell, in the order blank moves are tried: left, right,
// up, down.
export const ADJ = Array.from({ length: SIZE }, (_, b) => {
    const r = Math.floor(b / SIDE), c = b % SIDE, out = [];
    if (c > 0) out.push(b - 1);
    if (c < SIDE - 1) out.push(b + 1);
    if (r > 0) out.push(b - SIDE);
    if (r < SIDE - 1) out.push(b + SIDE);
    return out;
});

export const GOALS = {
    spiral: 123804765, // 1 2 3 / 8 _ 4 / 7 6 5  (Nilsson's goal)
    rowmajor: 123456780, // 1 2 3 / 4 5 6 / 7 8 _
};

export const encode = (tiles) => tiles.reduce((s, t) => s * 10 + t, 0);

export function decode(s, out = new Uint8Array(SIZE)) {
    for (let i = SIZE - 1; i >= 0; i--) {
        const t = s % 10;
        out[i] = t;
        s = (s - t) / 10;
    }
    return out;
}

export const tileAt = (s, i) => Math.floor(s / POW[i]) % 10;

export function blankOf(s) {
    for (let i = SIZE - 1; i >= 0; i--) {
        if (s % 10 === 0) return i;
        s = (s - (s % 10)) / 10;
    }
    return -1;
}

/** State reached by sliding the tile at cell q into the blank at cell b. */
export function slide(s, b, q) {
    const t = tileAt(s, q);
    return s + t * POW[b] - t * POW[q];
}

/** Successor states in move order. */
export function successors(s) {
    const b = blankOf(s);
    return ADJ[b].map((q) => slide(s, b, q));
}

export function inversions(s) {
    const t = Array.from(decode(s)).filter((x) => x !== 0);
    let n = 0;
    for (let i = 0; i < t.length; i++)
        for (let j = i + 1; j < t.length; j++) if (t[i] > t[j]) n++;
    return n;
}

/** On a 3x3 board a move never changes inversion parity, so only states with
 *  the goal's parity are reachable: 9!/2 = 181,440 of them. */
export const solvable = (s, goal) => inversions(s) % 2 === inversions(goal) % 2;

export const parse = (text) => {
    const digits = text.replace(/[*_.]/g, "0").replace(/[^0-8]/g, "");
    return digits.length === SIZE ? Number(digits) : null;
};

// ---------------------------------------------------------------------------
// Heuristics. Each one takes a state and returns an estimate of the number of
// moves left. explain() returns the per-tile breakdown the page draws.

const RING = [0, 1, 2, 5, 8, 7, 6, 3]; // clockwise border cells
const CENTER = 4;

export function makeHeuristics(goal) {
    const g = decode(goal);
    const goalPos = new Int8Array(SIZE);
    for (let i = 0; i < SIZE; i++) goalPos[g[i]] = i;
    // Tile that follows each tile clockwise in the goal (-1 if not on the ring).
    const goalNext = new Int8Array(SIZE).fill(-1);
    for (let k = 0; k < RING.length; k++) goalNext[g[RING[k]]] = g[RING[(k + 1) % RING.length]];

    const buf = new Uint8Array(SIZE);

    // h1: tiles not on their goal cell. The blank is not a tile, so it is not
    // counted (counting it can overestimate by one and breaks admissibility).
    function misplaced(s) {
        decode(s, buf);
        let h = 0;
        for (let i = 0; i < SIZE; i++) if (buf[i] !== 0 && buf[i] !== g[i]) h++;
        return h;
    }

    // h2: sum over tiles of |row - goalRow| + |col - goalCol|.
    function manhattan(s) {
        decode(s, buf);
        let h = 0;
        for (let i = 0; i < SIZE; i++) {
            const t = buf[i];
            if (t === 0) continue;
            const j = goalPos[t];
            h += Math.abs(((i / 3) | 0) - ((j / 3) | 0)) + Math.abs((i % 3) - (j % 3));
        }
        return h;
    }

    // Tiles that must leave a line so the rest are in goal order: two tiles in
    // their goal row (or column) but reversed must pass each other, which costs
    // at least two extra moves on top of Manhattan distance. Removing the fewest
    // tiles = line length minus its longest increasing subsequence.
    function lineConflicts(s) {
        decode(s, buf);
        let extra = 0;
        const pairs = [];
        for (let line = 0; line < 3; line++) {
            for (const axis of [0, 1]) {
                const seq = []; // goal coordinate along the line, in current order
                const tiles = [];
                for (let k = 0; k < 3; k++) {
                    const i = axis === 0 ? line * 3 + k : k * 3 + line;
                    const t = buf[i];
                    if (t === 0) continue;
                    const j = goalPos[t];
                    const goalLine = axis === 0 ? (j / 3) | 0 : j % 3;
                    if (goalLine !== line) continue;
                    seq.push(axis === 0 ? j % 3 : (j / 3) | 0);
                    tiles.push(t);
                }
                for (let a = 0; a < seq.length; a++)
                    for (let b = a + 1; b < seq.length; b++) if (seq[a] > seq[b]) pairs.push([tiles[a], tiles[b]]);
                extra += seq.length - lis(seq);
            }
        }
        return { extra, pairs };
    }

    const linearConflict = (s) => manhattan(s) + 2 * lineConflicts(s).extra;

    // h3: Nilsson's sequence score, h = P + 3S. P is Manhattan distance; S
    // scores 1 if the centre cell differs from the goal's, and 2 for each
    // border tile whose clockwise neighbour is not its goal successor. Not
    // admissible: it trades optimality for a much sharper gradient.
    function sequence(s) {
        decode(s, buf);
        const flagged = [];
        let S = buf[CENTER] !== g[CENTER] ? 1 : 0;
        for (let k = 0; k < RING.length; k++) {
            const a = buf[RING[k]], b = buf[RING[(k + 1) % RING.length]];
            if (a !== 0 && goalNext[a] !== b) {
                S += 2;
                flagged.push(RING[k]);
            }
        }
        return { S, flagged };
    }

    const nilsson = (s) => manhattan(s) + 3 * sequence(s).S;

    function explain(s) {
        const tiles = Array.from(decode(s));
        const dist = tiles.map((t, i) => {
            if (t === 0) return 0;
            const j = goalPos[t];
            return Math.abs(((i / 3) | 0) - ((j / 3) | 0)) + Math.abs((i % 3) - (j % 3));
        });
        return {
            tiles,
            misplaced: tiles.map((t, i) => t !== 0 && t !== g[i]),
            dist,
            conflicts: lineConflicts(s),
            sequence: sequence(s),
            centerScored: tiles[CENTER] !== g[CENTER],
        };
    }

    return { misplaced, manhattan, linearConflict, nilsson, explain, zero: () => 0 };
}

function lis(seq) {
    const best = seq.map(() => 1);
    for (let i = 0; i < seq.length; i++)
        for (let j = 0; j < i; j++) if (seq[j] < seq[i]) best[i] = Math.max(best[i], best[j] + 1);
    return seq.length ? Math.max(...best) : 0;
}

// ---------------------------------------------------------------------------
// Exact distances. The reachable space is small enough to enumerate with one
// breadth-first sweep from the goal, which gives h*(n) for every state. The
// page uses it for difficulty-controlled shuffles, optimality checks and the
// heuristic-accuracy chart.

const tableCache = new Map();

export function distanceTable(goal) {
    if (tableCache.has(goal)) return tableCache.get(goal);
    const dist = new Map([[goal, 0]]);
    const queue = new Int32Array(181440);
    let head = 0, tail = 0;
    queue[tail++] = goal;
    while (head < tail) {
        const s = queue[head++];
        const d = dist.get(s) + 1;
        for (const t of successors(s)) {
            if (!dist.has(t)) {
                dist.set(t, d);
                queue[tail++] = t;
            }
        }
    }
    const byDepth = [];
    for (let i = 0; i < tail; i++) {
        const s = queue[i], d = dist.get(s);
        (byDepth[d] ||= []).push(s);
    }
    const table = { dist, byDepth, states: queue.subarray(0, tail), maxDepth: byDepth.length - 1 };
    tableCache.set(goal, table);
    return table;
}

/** Small seeded PRNG so benchmark instances are reproducible. */
export function rng(seed = 42) {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}
