// The experiment figures. Each function takes the exported JSON and draws one figure.

import { lineChart, legend } from "./charts.js";

const fmt = d3.format(",");
const pc = (v, d = 1) => (v == null ? "–" : `${v.toFixed(d)}%`);
const ks = (v) => `${(v / 1000).toFixed(1)}k`;
const CORR = [0, 0.2, 0.4, 0.6, 0.8, 1];
export const runName = (p) => (p === 0 ? "true" : p === 1 ? "random_labels" : `corrupt_${p}`);
const MLP_STEPS_PER_EPOCH = Math.ceil(50000 / 128);

const SETTINGS = [
    { key: "true", label: "True labels", color: "var(--s1)" },
    { key: "random_labels", label: "Random labels", color: "var(--s2)" },
    { key: "shuffled_pixels", label: "Shuffled pixels", color: "var(--s3)" },
    { key: "random_pixels", label: "Random pixels", color: "var(--s4)" },
    { key: "gaussian", label: "Gaussian", color: "var(--s5)" },
];

// -- Figure 1a: loss curves ----------------------------------------------------------

export function fig1a(runs, { chartEl, legendEl }) {
    const hidden = new Set();
    const avail = SETTINGS.filter((s) => runs[s.key]);
    const draw = () => {
        const maxStep = d3.max(avail, (s) => runs[s.key].loss_curve.at(-1)?.[0] ?? 0);
        lineChart(chartEl, {
            series: avail.map((s) => ({ ...s, values: runs[s.key].loss_curve.map(([x, y]) => ({ x: x / 1000, y })), dots: false })),
            x: { domain: [0, maxStep / 1000], title: "Thousand training steps (128 images each)" },
            y: { domain: [0, Math.max(2.5, d3.max(avail, (s) => d3.max(runs[s.key].loss_curve, (d) => d[1])))], title: "Training loss", format: d3.format(".1f") },
            refs: [{ axis: "y", value: Math.log(10), label: "chance: log 10", anchor: "end" }],
            hidden, height: 320, endLabels: false, // every curve ends near 0, so end labels would pile up; the legend names them
            tipHeader: (x) => `Step ${fmt(Math.round(x * 1000))} · epoch ${Math.ceil((x * 1000) / 391)}`,
            tipFormat: (v) => v.toFixed(3),
        });
    };
    legend(legendEl, avail, { interactive: true, onToggle: (k, on) => { on ? hidden.delete(k) : hidden.add(k); draw(); } });
    return draw;
}

// -- Figures 1b, 1c: corruption sweeps --------------------------------------------------

function mlpFitStep(run, at = 99) {
    const e = run.epochs.find((r) => r.train_acc >= at);
    return e ? e.epoch * MLP_STEPS_PER_EPOCH : null;
}

export function fig1bc(runs, mlp, { bEl, cEl, legendB, legendC }) {
    const g = CORR.map((p) => ({ p, r: runs[runName(p)] })).filter((d) => d.r);
    const base = runs.true?.fit_step;
    const goog = { key: "goog", label: "MiniGoogLeNet", color: "var(--s1)" };
    const mlpS = { key: "mlp", label: "MLP 1×512", color: "var(--s2)" };
    const m = mlp ? mlp.runs : [];
    const mBase = m.length ? mlpFitStep(m[0]) : null;
    const items = [goog, ...(m.length ? [mlpS] : [])];
    legend(legendB, items);
    legend(legendC, [...items, { label: "Random guessing", color: "var(--muted)" }]);
    return () => {
        lineChart(bEl, {
            series: [
                { ...goog, values: g.map(({ p, r }) => ({ x: p, y: r.fit_step && base ? r.fit_step / base : null, steps: r.fit_step })) },
                ...(m.length ? [{ ...mlpS, values: m.map((r) => ({ x: r.corruption, y: mlpFitStep(r) && mBase ? mlpFitStep(r) / mBase : null })) }] : []),
            ],
            x: { domain: [0, 1], title: "Label corruption p", format: d3.format(".1f") },
            y: { domain: [0, null].map((v, i) => (i ? Math.max(4, ...g.map(({ r }) => (r.fit_step && base ? r.fit_step / base : 0))) : v)), title: "Steps to fit ÷ true labels", format: (v) => `${v}×` },
            height: 260, endLabels: false,
            tipHeader: (x) => `p = ${x}`, tipFormat: (v) => `${v.toFixed(2)}×`,
        });
        lineChart(cEl, {
            series: [
                { ...goog, values: g.map(({ p, r }) => ({ x: p, y: 100 - r.final.test_acc })) },
                ...(m.length ? [{ ...mlpS, values: m.map((r) => ({ x: r.corruption, y: 100 - r.test_acc })) }] : []),
            ],
            x: { domain: [0, 1], title: "Label corruption p", format: d3.format(".1f") },
            y: { domain: [0, 100], title: "Test error", format: (v) => `${v}%` },
            refs: [{ axis: "y", value: 90, label: "chance, 90%", anchor: "start" }],
            height: 260, endLabels: false,
            tipHeader: (x) => `p = ${x}`, tipFormat: (v) => pc(v),
        });
    };
}

export function runsTable(runs, el) {
    const rows = [
        ...SETTINGS.map((s) => [s.key, s.label]),
        ...[0.2, 0.4, 0.6, 0.8].map((p) => [runName(p), `Labels corrupted, p = ${p}`]),
    ].filter(([k]) => runs[k]);
    el.replaceChildren();
    const head = el.createTHead().insertRow();
    for (const [t, r] of [["Setting", 0], ["Epochs", 1], ["Steps to 99% train", 1], ["Train acc.", 1], ["Test acc.", 1], ["Best test acc.", 1], ["Minutes", 1]]) {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = t;
        if (r) th.className = "r";
        head.appendChild(th);
    }
    const tb = el.createTBody();
    for (const [k, label] of rows) {
        const r = runs[k];
        const tr = tb.insertRow();
        tr.insertCell().textContent = label;
        for (const v of [r.final.epochs, r.fit_step ? fmt(r.fit_step) : "–", pc(r.final.train_eval_acc, 2), pc(r.final.test_acc, 2),
            `${pc(r.final.best_test_acc, 2)} (ep. ${r.final.best_test_epoch})`, (r.final.seconds / 60).toFixed(1)]) {
            const td = tr.insertCell();
            td.className = "r";
            td.textContent = v;
        }
    }
    const cap = el.createCaption();
    cap.textContent = "Training accuracy is measured in evaluation mode over the whole (randomised) training set after the last epoch.";
    cap.className = "caption";
    cap.style.captionSide = "bottom";
}

// -- Memorisation dynamics ------------------------------------------------------------------

export function memorisation(runs, { segEl, chartEl, legendEl, captionEl }) {
    const ps = [0.2, 0.4, 0.6, 0.8].filter((p) => runs[runName(p)]);
    let p = ps.includes(0.4) ? 0.4 : ps[0];
    const S = [
        { key: "clean", label: "Train, clean examples", color: "var(--s1)" },
        { key: "corrupt", label: "Train, corrupted examples", color: "var(--s2)" },
        { key: "test", label: "Test", color: "var(--s3)" },
    ];
    legend(legendEl, S);
    segEl.replaceChildren();
    for (const v of ps) {
        const b = document.createElement("button");
        b.setAttribute("role", "radio");
        b.type = "button";
        b.textContent = String(v);
        b.setAttribute("aria-checked", String(v === p));
        b.addEventListener("click", () => { p = v; [...segEl.children].forEach((x) => x.setAttribute("aria-checked", String(x === b))); draw(); });
        segEl.appendChild(b);
    }
    function draw() {
        if (!p) return;
        const r = runs[runName(p)];
        const E = r.epochs;
        const peak = E.reduce((a, b) => (b.test_acc > a.test_acc ? b : a));
        const last = E.at(-1);
        lineChart(chartEl, {
            series: [
                { ...S[0], values: E.map((e) => ({ x: e.epoch, y: e.train_acc_clean })) },
                { ...S[1], values: E.map((e) => ({ x: e.epoch, y: e.train_acc_corrupted })) },
                { ...S[2], values: E.map((e) => ({ x: e.epoch, y: e.test_acc })) },
            ],
            x: { domain: [1, E.length], title: "Epoch" },
            y: { domain: [0, 100], title: "Accuracy", format: (v) => `${v}%` },
            marks: [{ x: peak.epoch, y: peak.test_acc, color: "var(--s3)", label: `peak ${pc(peak.test_acc)}` }],
            height: 320,
            tipHeader: (x) => `Epoch ${x}`, tipFormat: (v) => pc(v),
        });
        captionEl.textContent = `p = ${p}: ${fmt(r.n_corrupted)} of 50,000 labels actually changed (a random class can equal the true one). `
            + `Test accuracy peaked at ${pc(peak.test_acc)} in epoch ${peak.epoch} and finished at ${pc(last.test_acc)} after ${E.length} epochs. `
            + `Accuracies on the training set are running averages during each epoch.`;
    }
    return draw;
}

// -- Theorem 1 ------------------------------------------------------------------------------------

export function theorem(t, { chartEl, nEl, nOut, newBtn, captionEl, tableEl }) {
    let n = +nEl.value, seed = 0;
    const seeds = d3.max(t.toy, (d) => d.seed) + 1;
    function draw() {
        const c = t.toy.find((d) => d.n === n && d.seed === seed);
        if (!c) return;
        const ys = [...c.c, ...c.y, 0, 9];
        lineChart(chartEl, {
            series: [{ key: "c", label: "c(x)", color: "var(--s1)", values: c.knots.map((x, i) => ({ x, y: c.c[i] })), dots: false }],
            x: { domain: [c.knots[0], c.knots.at(-1)], title: "Projection ⟨a, x⟩", format: d3.format(".2f") },
            y: { domain: [Math.min(...ys) - 0.5, Math.max(...ys) + 0.5], title: "Network output", format: d3.format("d") },
            marks: c.x.map((x, i) => ({ x, y: c.y[i], color: "var(--ink)" })),
            refs: c.b.map((b) => ({ axis: "x", value: b, faint: true })),
            height: 300, endLabels: false,
            tipHeader: (x) => `⟨a, x⟩ = ${x.toFixed(3)}`, tipFormat: (v) => v.toFixed(3),
        });
        captionEl.textContent = `${n} random points in the plane (d = 2) with random labels 0–9 (dots). The network has 2n + d = ${c.weights} weights. `
            + `Faint vertical lines are the ReLU kinks b_j, one before each point. The largest error on the ${n} points: ${c.max_error.toExponential(1)}. `
            + `Between the points the output swings far outside 0–9, because nothing in the construction asks it to behave there.`;
    }
    nEl.addEventListener("input", () => { n = +nEl.value; nOut.textContent = n; draw(); });
    newBtn.addEventListener("click", () => { seed = (seed + 1) % seeds; draw(); });

    tableEl.replaceChildren();
    const head = tableEl.createTHead().insertRow();
    for (const [h, r] of [["Images n", 1], ["Labels", 0], ["Weights", 1], ["Train acc.", 1], ["Test acc.", 1]]) {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = h;
        if (r) th.className = "r";
        head.appendChild(th);
    }
    const tb = tableEl.createTBody();
    for (const r of t.cifar) {
        const tr = tb.insertRow();
        const cells = [[fmt(r.n), 1], [r.labels, 0], [fmt(r.weights), 1], [pc(r.train_acc), 1], [pc(r.test_acc), 1]];
        for (const [v, right] of cells) {
            const td = tr.insertCell();
            td.textContent = v;
            if (right) td.className = "r";
        }
    }
    return draw;
}

// -- Regularisers table --------------------------------------------------------------------------

const PAPER = { true: 85.75, wd: 86.03, crop: 89.31, random_labels: 9.78, random_labels_wd: null };

export function regTable(runs, el) {
    const rows = [
        ["true", "None", "true"], ["wd", "Weight decay", "true"], ["crop", "Random crop", "true"],
        ["random_labels", "None", "random"], ["random_labels_wd", "Weight decay", "random"],
    ].filter(([k]) => runs[k]);
    const head = el.createTHead().insertRow();
    for (const [t, r] of [["Regularisation", 0], ["Labels", 0], ["Crop", 1], ["Weight decay", 1], ["Epochs", 1], ["Train acc.", 1], ["Test acc.", 1], ["Paper test", 1]]) {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = t;
        if (r) th.className = "r";
        head.appendChild(th);
    }
    const tb = el.createTBody();
    rows.forEach(([k, label, labels], i) => {
        const r = runs[k], c = r.config;
        const tr = tb.insertRow();
        if (i > 0 && labels !== rows[i - 1][2]) tr.className = "sep";
        tr.insertCell().textContent = label;
        tr.insertCell().textContent = labels;
        for (const on of [c.random_crop, c.weight_decay > 0]) {
            const td = tr.insertCell();
            td.className = `r ${on ? "yes" : "no"}`;
            td.setAttribute("aria-label", on ? "yes" : "no");
        }
        const vals = [r.final.epochs + (r.diverged ? " (diverged)" : ""), pc(r.final.train_eval_acc, 2), pc(r.final.test_acc, 2), PAPER[k] != null ? pc(PAPER[k], 2) : "–"];
        vals.forEach((v, j) => {
            const td = tr.insertCell();
            td.className = j === 3 ? "r muted" : "r";
            td.textContent = v;
        });
    });
}

// -- Kernel interpolation ----------------------------------------------------------------------------

export function kernel(kd, { accEl, legendEl }) {
    // p = 0 gets the strongest step of the ramp in either theme
    const S = kd.corruption.map((p, i) => ({ key: String(p), label: `p = ${p}`, color: `var(--q${kd.corruption.length - 1 - i})` }));
    legend(legendEl, S);
    const get = (p, f) => kd.runs.filter((r) => r.corruption === p).map((r) => ({ x: r.n, y: r[f] }));
    return () => {
        const xo = { domain: [d3.min(kd.sizes), d3.max(kd.sizes)], title: "Training images n", log: true, ticks: kd.sizes, format: d3.format("~s") };
        lineChart(accEl, {
            series: S.map((s, i) => ({ ...s, values: get(kd.corruption[i], "test_acc") })),
            x: xo, y: { domain: [0, 55], title: "Test accuracy", format: (v) => `${v}%` },
            refs: [{ axis: "y", value: 10, label: "chance", anchor: "end" }],
            height: 280, tipHeader: (x) => `n = ${fmt(x)}`, tipFormat: (v) => pc(v, 2),
        });
    };
}
