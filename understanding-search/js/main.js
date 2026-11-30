import { GOALS, distanceTable, slide, solvable } from "./puzzle.js";
import { solve } from "./search.js";
import { createBoard } from "./board.js";
import { SearchViz } from "./viz.js";
import { renderCards, renderProfile } from "./heuristics.js";
import { Bench } from "./bench.js";

const $ = (id) => document.getElementById(id);
const fmt = d3.format(",");
const trim = (v) => v.toFixed(1).replace(/\.0$/, "");

// -- theme -------------------------------------------------------------------------

const themeBtn = $("theme-toggle");
const systemDark = matchMedia("(prefers-color-scheme: dark)");
const isDark = () => (document.documentElement.dataset.theme || (systemDark.matches ? "dark" : "light")) === "dark";
function syncThemeButton() {
    themeBtn.classList.toggle("is-dark", isDark());
    themeBtn.setAttribute("aria-label", isDark() ? "Switch to light mode" : "Switch to dark mode");
}
themeBtn.addEventListener("click", () => {
    const next = isDark() ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (e) { /* storage unavailable: theme lasts this visit */ }
    syncThemeButton();
});
systemDark.addEventListener("change", syncThemeButton);
syncThemeButton();

// -- app state ------------------------------------------------------------------------

const app = {
    goalKey: "spiral",
    start: 216408753, // Example 1
    get goal() { return GOALS[this.goalKey]; },
    get table() { return distanceTable(this.goal); },
};

const startBoard = createBoard($("start-board"), {
    interactive: true,
    onMove: (b, q) => {
        // Moving a tile mid-playback adopts the board on screen as the new start.
        if (playback.state !== "idle") { app.start = startBoard.state; stopPlayback(); }
        setStart(slide(app.start, b, q), { debounce: true });
    },
});
const goalBoard = createBoard($("goal-board"));
const viz = new SearchViz($("viz"));
const bench = new Bench();
const profileWorker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let profile = null;
profileWorker.onmessage = ({ data }) => {
    if (data.type !== "profile" || data.goal !== app.goal) return;
    profile = data.rows;
    showGoalStats(data.rows, data.stats);
    drawProfile();
};

// Prose figures that depend on the goal (the HTML ships the spiral-goal values).
function showGoalStats(rows, stats) {
    const ratios = rows.slice(1).map((r) => r.nilsson / r.d);
    const text = {
        "h3-inconsistent": fmt(stats.h3Inconsistent),
        "h3-under": fmt(stats.h3NotOver),
        "h3-ratio": `${trim(Math.min(...ratios))}× to ${trim(Math.max(...ratios))}×`,
    };
    for (const el of document.querySelectorAll("[data-stat]")) el.textContent = text[el.dataset.stat];
}

let refreshTimer;
function setStart(s, { debounce = false } = {}) {
    app.start = s;
    showBoard(s);
    renderLink();
    syncPlaybackUI();
    // Sliding tiles around shouldn't re-run every solver on every click.
    clearTimeout(refreshTimer);
    refreshTimer = setTimeout(refresh, debounce ? 350 : 0);
}

function showBoard(s) {
    startBoard.set(s, { solved: s === app.goal, goal: app.goal });
}

function refresh() {
    const opt = app.table.dist.get(app.start);
    viz.setPuzzle(app.start, app.goal);
    renderCards($("hcards"), app.start, app.goal, opt);
    drawProfile();
    bench.runNow(app.start, app.goal, opt);
}

function drawProfile() {
    if (!profile) return;
    renderProfile($("hchart"), $("hchart-legend"), profile, app.start, app.goal, app.table.dist.get(app.start));
}

function setGoal(key) {
    app.goalKey = key;
    for (const b of document.querySelectorAll("[data-goal]")) b.setAttribute("aria-checked", String(b.dataset.goal === key));
    goalBoard.set(app.goal);
    const slider = $("difficulty");
    slider.max = app.table.maxDepth;
    $("stat-hardest").textContent = app.table.maxDepth;
    profile = null;
    // Keep the board if it can still reach the new goal; otherwise reshuffle.
    if (!solvable(app.start, app.goal)) app.start = pick(Number(slider.value));
    profileWorker.postMessage({ type: "profile", goal: app.goal });
    bench.setGoal(app.goal);
    setStart(app.start);
}

function pick(d) {
    const pool = app.table.byDepth[Math.min(d, app.table.maxDepth)];
    let s;
    do s = pool[Math.floor(Math.random() * pool.length)]; while (pool.length > 1 && s === app.start);
    return s;
}

// -- the arrow between start and goal ------------------------------------------------

function renderLink(progress = null) {
    const link = $("link"), label = $("link-label"), sub = $("link-sub");
    const d = app.table.dist.get(app.start);
    label.replaceChildren();
    const b = document.createElement("b");
    if (progress) {
        const { i, n } = progress;
        b.textContent = i;
        label.append(b, `of ${n} moves`);
        sub.textContent = i === n ? "Solved along a shortest path." : "Following a shortest path.";
        link.style.setProperty("--p", i / n);
        link.classList.toggle("full", i === n);
        return;
    }
    link.style.setProperty("--p", d === 0 ? 1 : 0);
    link.classList.toggle("full", d === 0);
    if (d === 0) {
        label.textContent = "Solved";
        sub.textContent = "Pick a new board below.";
        return;
    }
    b.textContent = d;
    label.append(b, d === 1 ? "move" : "moves");
    sub.textContent = `Shortest path. ${fmt(app.table.byDepth[d].length)} boards are this far from the goal.`;
}

// -- solution playback ----------------------------------------------------------------
// idle → playing ⇄ paused → done. The start board itself never changes during
// playback; Reset (or any change to the puzzle) returns to it.

const playback = { state: "idle", path: [], i: 0, timer: null };
const playBtn = $("play-solution"), resetBtn = $("reset-solution");
const PLAY_ICON = '<path d="M4.5 3.2v9.6a.6.6 0 0 0 .9.5l7.6-4.8a.6.6 0 0 0 0-1L5.4 2.7a.6.6 0 0 0-.9.5Z" fill="currentColor"/>';
const PAUSE_ICON = '<rect x="4" y="3" width="2.6" height="10" rx=".8" fill="currentColor"/><rect x="9.4" y="3" width="2.6" height="10" rx=".8" fill="currentColor"/>';

function setPlayButton(text, icon) {
    playBtn.querySelector("span").textContent = text;
    playBtn.querySelector("svg").innerHTML = icon;
}

function syncPlaybackUI() {
    const { state } = playback;
    const solved = app.table.dist.get(app.start) === 0;
    playBtn.disabled = solved && state === "idle";
    if (state === "playing") setPlayButton("Pause", PAUSE_ICON);
    else if (state === "paused") setPlayButton("Resume", PLAY_ICON);
    else if (state === "done") setPlayButton("Replay", PLAY_ICON);
    else setPlayButton("Play solution", PLAY_ICON);
    resetBtn.hidden = state === "idle";
}

function tick() {
    const { path } = playback;
    playback.i++;
    showBoard(path[playback.i]);
    renderLink({ i: playback.i, n: path.length - 1 });
    if (playback.i === path.length - 1) {
        clearInterval(playback.timer);
        playback.state = "done";
        syncPlaybackUI();
    }
}

function play() {
    if (playback.state === "idle" || playback.state === "done") {
        playback.path = solve("astar-lc", app.start, app.goal).path;
        playback.i = 0;
        if (playback.path.length < 2) return;
        showBoard(app.start);
        renderLink({ i: 0, n: playback.path.length - 1 });
    }
    playback.state = "playing";
    clearInterval(playback.timer);
    playback.timer = setInterval(tick, 340);
    syncPlaybackUI();
}

function pausePlayback() {
    clearInterval(playback.timer);
    playback.state = "paused";
    syncPlaybackUI();
}

function stopPlayback() {
    clearInterval(playback.timer);
    playback.state = "idle";
    showBoard(app.start);
    renderLink();
    syncPlaybackUI();
}

playBtn.addEventListener("click", () => (playback.state === "playing" ? pausePlayback() : play()));
resetBtn.addEventListener("click", stopPlayback);

// -- new boards -------------------------------------------------------------------------

const slider = $("difficulty"), sliderOut = $("difficulty-out");
const showDifficulty = () => (sliderOut.textContent = `${slider.value} ${slider.value === "1" ? "move" : "moves"}`);
slider.addEventListener("input", showDifficulty);
// Releasing the slider deals a board at that distance straight away.
slider.addEventListener("change", () => { stopPlayback(); setStart(pick(Number(slider.value))); });
$("shuffle").addEventListener("click", () => { stopPlayback(); setStart(pick(Number(slider.value))); });
$("preset").addEventListener("change", (e) => {
    if (!e.target.value) return;
    const [s, g] = e.target.value.split("|");
    e.target.value = "";
    stopPlayback();
    app.start = Number(s);
    setGoal(g);
});
for (const b of document.querySelectorAll("[data-goal]")) {
    b.addEventListener("click", () => { stopPlayback(); setGoal(b.dataset.goal); });
}

showDifficulty();
setGoal(app.goalKey);
