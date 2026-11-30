// Pixel views: the randomisation strip, the preprocessing stages and the
// true-label vs random-label explorer. Images arrive as base64 RGB bytes.

import { drawRGB, legend } from "./charts.js";

const pct = (v) => `${(100 * v).toFixed(v >= 0.995 || v < 0.001 ? 0 : 1)}%`;

function canvas(b64, w, h, size, cls = "px", label) {
    const c = document.createElement("canvas");
    c.className = cls;
    if (label) { c.setAttribute("role", "img"); c.setAttribute("aria-label", label); }
    drawRGB(c, b64, w, h);
    if (size) { c.style.width = `${size}px`; c.style.height = `${size}px`; }
    return c;
}

export function renderRandStrip(pre, el) {
    const cards = [
        ["true", "True image", `The original ${pre.variant_label}. Label randomisation keeps this picture and swaps “${pre.variant_label}” for a random class.`],
        ["shuffled", "Shuffled pixels", "One fixed permutation of pixel positions, shared by every image."],
        ["random", "Random pixels", "A different permutation for each image. Only the colours survive."],
        ["gaussian", "Gaussian noise", "Fresh noise with the dataset’s mean and spread. No signal at all."],
    ];
    el.replaceChildren();
    for (const [key, title, sub] of cards) {
        const f = document.createElement("figure");
        f.appendChild(canvas(pre.variants[key], 32, 32, null, "px", `${title}: ${pre.variant_label} test image`));
        const cap = document.createElement("figcaption");
        cap.textContent = title;
        const s = document.createElement("span");
        s.textContent = sub;
        cap.appendChild(s);
        f.appendChild(cap);
        el.appendChild(f);
    }
}

export function renderPreprocessing(pre, { thumbsEl, stagesEl }) {
    let current = 3;
    thumbsEl.replaceChildren();
    pre.items.forEach((it, i) => {
        const b = document.createElement("button");
        b.type = "button";
        b.setAttribute("aria-pressed", String(i === current));
        b.setAttribute("aria-label", it.label);
        b.title = it.label;
        b.appendChild(canvas(it.raw, 32, 32));
        b.addEventListener("click", () => { current = i; sync(); });
        thumbsEl.appendChild(b);
    });

    function stage(b64, w, title, sub) {
        const f = document.createElement("figure");
        const c0 = canvas(b64, w, w, null, "px", `${title}: ${sub}`);
        c0.style.width = `${(100 * w) / 32}%`;  // keep the crop's true size relative to the 32×32 original
        f.appendChild(c0);
        const c = document.createElement("figcaption");
        const t = document.createElement("b");
        t.textContent = title;
        c.append(t, sub);
        f.appendChild(c);
        return f;
    }
    function arrow() {
        const s = document.createElement("span");
        s.className = "arrow";
        s.textContent = "→";
        s.setAttribute("aria-hidden", "true");
        return s;
    }
    function sync() {
        [...thumbsEl.children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === current)));
        const it = pre.items[current];
        stagesEl.replaceChildren(
            stage(it.raw, 32, "Original, 32×32", `${it.label}, test image #${it.index}`),
            arrow(),
            stage(it.crop, 28, "Centre crop, 28×28", `μ = ${it.mean.toFixed(3)}, σ = ${it.sd.toFixed(3)}`),
            arrow(),
            stage(it.std, 28, "Standardised", `range ${it.std_min} to ${it.std_max} (shown rescaled)`),
        );
    }
    sync();
}

export function renderExplorer(ex, { gridEl, detailEl, setEl, legendEl, captionEl }) {
    const L = ex.labels;
    let set = "train", sel = 0;
    legend(legendEl, [
        { label: "Network trained on true labels", color: "var(--s1)" },
        { label: "Network trained on random labels", color: "var(--s2)" },
    ], { kind: "dot" });

    const argmax = (a) => a.indexOf(Math.max(...a));
    const target = (it) => (set === "train" ? it.random_label : it.label);  // what the random-label net is graded against

    function grid() {
        gridEl.replaceChildren();
        for (const name of L) {
            const h = document.createElement("div");
            h.className = "colhead";
            h.textContent = name;
            h.setAttribute("aria-hidden", "true");
            gridEl.appendChild(h);
        }
        const items = ex.sets[set];
        // items are grouped by class (4 per class); lay out column-wise by class
        const per = items.length / 10;
        for (let r = 0; r < per; r++) {
            for (let c = 0; c < 10; c++) {
                const i = c * per + r;
                const it = items[i];
                const b = document.createElement("button");
                b.type = "button";
                b.setAttribute("aria-pressed", String(i === sel));
                const okT = argmax(it.p_true) === it.label, okR = argmax(it.p_random) === target(it);
                b.setAttribute("aria-label", `${L[it.label]}: true-label network ${okT ? "right" : "wrong"}, random-label network ${okR ? "right" : "wrong"}`);
                b.appendChild(canvas(it.img, 32, 32));
                const marks = document.createElement("span");
                marks.className = "marks";
                for (const [ok, col] of [[okT, "var(--s1)"], [okR, "var(--s2)"]]) {
                    const d = document.createElement("i");
                    d.style.background = col;
                    if (!ok) d.className = "miss";
                    marks.appendChild(d);
                }
                b.appendChild(marks);
                b.addEventListener("click", () => { sel = i; [...gridEl.querySelectorAll("button")].forEach((x) => x.setAttribute("aria-pressed", "false")); b.setAttribute("aria-pressed", "true"); detail(); });
                gridEl.appendChild(b);
            }
        }
        const s = ex.summary;
        captionEl.textContent = set === "train"
            ? `Filled dot: the network’s top class matches the label it was trained on. Over all 50k training images, the random-label network reproduces its random labels ${s.random_on_its_train_labels}% of the time, and agrees with the true labels only ${s.random_on_true_train_labels}% of the time.`
            : `Filled dot: the network’s top class is the true class. Over all 10k test images: true-label network ${s.true_on_test}%, random-label network ${s.random_on_test}%. `
                + `The random-label network is not unsure, it is confidently wrong: on average it puts ${s.random_test_confidence}% on its top class (true-label network: ${s.true_test_confidence}%).`;
    }

    function probs(title, color, p, it) {
        const wrap = document.createElement("div");
        const h = document.createElement("h4");
        const k = document.createElement("i");
        k.style.background = color;
        h.append(k, title);
        wrap.appendChild(h);
        const order = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
        for (const [v, i] of order) {
            const r = document.createElement("div");
            r.className = "prow";
            if (i === it.label) r.classList.add("truth");
            const name = document.createElement("span");
            name.textContent = L[i];
            const tr = document.createElement("span");
            tr.className = "track";
            const f = document.createElement("span");
            f.className = "fill";
            f.style.width = `${100 * v}%`;
            f.style.background = color;
            tr.appendChild(f);
            const val = document.createElement("span");
            val.className = "v";
            val.textContent = pct(v);
            r.append(name, tr, val);
            wrap.appendChild(r);
        }
        return wrap;
    }

    function detail() {
        const it = ex.sets[set][sel];
        detailEl.replaceChildren();
        const top = document.createElement("div");
        top.className = "ex-top";
        top.appendChild(canvas(it.img, 32, 32, null, "px", `${L[it.label]}, ${set === "train" ? "training" : "test"} image #${it.index}`));
        const dl = document.createElement("dl");
        const add = (k, v) => { const dt = document.createElement("dt"); dt.textContent = k; const dd = document.createElement("dd"); dd.textContent = v; dl.append(dt, dd); };
        add("True class", L[it.label]);
        if (set === "train") add("Random label it was trained on", L[it.random_label]);
        add("Image", `${set === "train" ? "training" : "test"} #${it.index}`);
        top.appendChild(dl);
        const pr = document.createElement("div");
        pr.className = "probs";
        pr.append(probs("True-label network", "var(--s1)", it.p_true, it), probs("Random-label network", "var(--s2)", it.p_random, it));
        const note = document.createElement("p");
        note.className = "note";
        note.style.margin = "0";
        note.textContent = "Bold marks the true class. The probabilities are the softmax of each network’s outputs.";
        detailEl.append(top, pr, note);
    }

    setEl.addEventListener("click", (e) => {
        const b = e.target.closest("button[data-set]");
        if (!b) return;
        set = b.dataset.set;
        [...setEl.children].forEach((x) => x.setAttribute("aria-checked", String(x === b)));
        sel = Math.min(sel, ex.sets[set].length - 1);
        grid();
        detail();
    });
    grid();
    detail();
}
