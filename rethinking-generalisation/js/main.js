import { onRedraw } from "./charts.js";
import { renderArchitecture } from "./arch.js";
import { renderRandStrip, renderPreprocessing, renderExplorer } from "./images.js";
import * as F from "./figures.js";

const $ = (id) => document.getElementById(id);

// -- theme ---------------------------------------------------------------------------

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

// -- data -----------------------------------------------------------------------------

async function load(name) {
    try {
        const r = await fetch(`data/${name}.json`);
        return r.ok ? await r.json() : null;
    } catch (e) {
        return null;
    }
}

function guard(name, fn) {
    try { fn(); } catch (e) { console.error(`[${name}]`, e); }
}

const names = ["architecture", "preprocessing", "runs", "mlp_corruption", "theorem1", "kernel", "explorer"];
const D = Object.fromEntries(await Promise.all(names.map(async (n) => [n, await load(n)])));

if (D.preprocessing) guard("strip", () => renderRandStrip(D.preprocessing, $("rand-strip")));

if (D.architecture) guard("arch", () => {
    const a = renderArchitecture(D.architecture, { svgEl: $("arch-svg"), detailEl: $("arch-detail"), tableEl: $("arch-table") });
    onRedraw(a.draw);
});

if (D.preprocessing) guard("pre", () => {
    renderPreprocessing(D.preprocessing, { thumbsEl: $("pre-thumbs"), stagesEl: $("pre-stages") });
});

if (D.runs) {
    guard("fig1a", () => onRedraw(F.fig1a(D.runs, { chartEl: $("fig1a"), legendEl: $("fig1a-legend") })));
    guard("fig1bc", () => onRedraw(F.fig1bc(D.runs, D.mlp_corruption, { bEl: $("fig1b"), cEl: $("fig1c"), legendB: $("fig1-legend"), legendC: $("fig1c-legend") })));
    guard("runs", () => F.runsTable(D.runs, $("runs-table")));
    guard("mem", () => onRedraw(F.memorisation(D.runs, { segEl: $("mem-p"), chartEl: $("mem-chart"), legendEl: $("mem-legend"), captionEl: $("mem-caption") })));
    guard("reg", () => F.regTable(D.runs, $("reg-table")));
}

if (D.explorer) guard("explorer", () => renderExplorer(D.explorer, {
    gridEl: $("ex-grid"), detailEl: $("ex-detail"), setEl: $("ex-set"), legendEl: $("ex-legend"), captionEl: $("ex-caption"),
}));

if (D.theorem1) guard("thm", () => onRedraw(F.theorem(D.theorem1, {
    chartEl: $("thm-chart"), nEl: $("thm-n"), nOut: $("thm-n-out"), newBtn: $("thm-new"), captionEl: $("thm-caption"), tableEl: $("thm-table"),
})));


if (D.kernel) guard("kernel", () => onRedraw(F.kernel(D.kernel, { accEl: $("kernel-acc"), legendEl: $("kernel-legend") })));
