// MiniGoogLeNet as a strip of blocks. Block height follows the feature map's side,
// block width its channel count; the bar underneath is the block's share of parameters.

const fmt = d3.format(",");
const shape = (s) => `${s[0]}×${s[1]}×${s[2]}`;
const KIND = { conv: "conv", maxpool: "max pool" };

export function renderArchitecture(arch, { svgEl, detailEl, tableEl }) {
    const blocks = [{ name: "input", label: "Input image", type: "input", in: arch.input, out: arch.input, params: 0, branches: [] }, ...arch.layers];
    let selected = "inception1";

    function draw() {
        const avail = Math.max(0, (svgEl.parentElement.clientWidth || 800) - 8);  // minus the scroller's padding
        const narrow = avail < 640;
        const unit = narrow ? 3.2 : 3.6;             // px per spatial pixel (height)
        const cw0 = (c) => 12 + Math.sqrt(c) * 2.3;  // px width per channel count, at the minimum scale
        const gap0 = narrow ? 8 : 10, left = 16;     // left: room for the centred "input" label
        const natural = left + d3.sum(blocks, (b) => cw0(b.out[2]) + gap0) - gap0 + 2;
        const k = Math.max(1, (avail - left - 2) / (natural - left - 2));  // stretch to fill the row; scroll when it cannot fit
        const cw = (c) => cw0(c) * k, gap = gap0 * k;
        const top = 22, maxH = 28 * unit, barH = 40;
        const xs = [];
        let x = left;
        for (const b of blocks) { xs.push(x); x += cw(b.out[2]) + gap; }
        const W = Math.max(x - gap + 2, avail);
        svgEl.parentElement.style.overflowX = x - gap + 2 > avail + 1 ? "auto" : "hidden";  // no idle scrollbar when it fits
        const H = top + maxH + 64 + barH;
        const maxP = d3.max(blocks, (b) => b.params);
        const svg = d3.select(svgEl).attr("viewBox", `0 0 ${W} ${H}`).attr("width", W).attr("height", H);
        svg.selectAll("*").remove();

        // stage brackets by spatial size
        const stages = d3.groups(blocks.map((b, i) => ({ b, i })), (d) => d.b.out[0]);
        for (const [side, members] of stages) {
            if (members.length === 1 && members[0].b.type === "input") continue;  // too narrow to label
            const a = xs[members[0].i], z = xs[members.at(-1).i] + cw(members.at(-1).b.out[2]);
            svg.append("line").attr("x1", a).attr("x2", z).attr("y1", 8).attr("y2", 8).attr("stroke", "var(--axis)");
            svg.append("text").attr("class", "stage").attr("x", a).attr("y", 4).attr("dy", "-0.1em")
                .text(side === 1 ? "1×1" : `${side}×${side}`).attr("y", 18);
        }

        const g = svg.selectAll("g.blk").data(blocks).join("g").attr("class", "blk")
            .classed("sel", (b) => b.name === selected)
            .attr("transform", (_, i) => `translate(${xs[i]},0)`)
            .attr("tabindex", 0).attr("role", "button")
            .attr("aria-label", (b) => `${b.label}: output ${shape(b.out)}, ${fmt(b.params)} parameters`)
            .on("click", (_, b) => select(b.name))
            .on("keydown", (e, b) => {
                if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(b.name); }
                if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
                    e.preventDefault();
                    const i = blocks.indexOf(b) + (e.key === "ArrowRight" ? 1 : -1);
                    if (blocks[i]) { select(blocks[i].name); svgEl.querySelectorAll("g.blk")[i]?.focus(); }
                }
            });
        g.append("rect").attr("class", "body").attr("rx", 4)
            .attr("y", (b) => top + (maxH - Math.max(b.out[0] * unit, 6)) / 2)
            .attr("width", (b) => cw(b.out[2])).attr("height", (b) => Math.max(b.out[0] * unit, 6));
        g.append("text").attr("class", "name").attr("x", (b) => cw(b.out[2]) / 2).attr("y", top + maxH + 16)
            .attr("text-anchor", "middle").text((b) => short(b.name));
        g.append("text").attr("x", (b) => cw(b.out[2]) / 2).attr("y", top + maxH + 30).attr("text-anchor", "middle")
            .text((b) => b.out[2]);
        const by = top + maxH + 42;
        g.append("rect").attr("class", "pbar").attr("x", 0).attr("rx", 1.5)
            .attr("width", (b) => cw(b.out[2]))
            .attr("y", (b) => by + barH - Math.max(1, (b.params / maxP) * barH))
            .attr("height", (b) => (b.params ? Math.max(1, (b.params / maxP) * barH) : 0));
        svg.append("text").attr("class", "stage").attr("x", 0).attr("y", H - 1)
            .text("Block height: feature-map side · width: channels (number under the name) · bar: share of parameters");
    }

    function select(name) {
        selected = name;
        d3.select(svgEl).selectAll("g.blk").classed("sel", (b) => b.name === selected);
        renderDetail(blocks.find((b) => b.name === name));
    }

    function renderDetail(b) {
        detailEl.replaceChildren();
        const left = document.createElement("div");
        const h = document.createElement("h4");
        h.textContent = b.label;
        const p = document.createElement("p");
        p.textContent = b.type === "input"
            ? "A 32×32 CIFAR-10 image after the centre crop to 28×28, with three colour channels."
            : `${shape(b.in)} in, ${shape(b.out)} out. ${fmt(b.params)} parameters (${(100 * b.params / arch.params).toFixed(1)}% of the network).`;
        left.append(h, p);
        const note = document.createElement("p");
        note.className = "note";
        note.textContent = {
            inception: "Both branches keep the spatial size, so their channels stack: the output depth is the sum of the two filter counts.",
            downsample: "The convolution and the pool both use a 3×3 window at stride 2 with no padding, so both roughly halve the map (26 → 12, then 12 → 5). The pool keeps every input channel.",
            conv: "The stem: 96 filters of size 3×3 at stride 1 with no padding, so the image loses a one-pixel border.",
            pool: "Averages each of the 336 channels over the whole 5×5 map, leaving one number per channel. The paper’s Figure 3 labels this pool 7×7; with 28×28 inputs and unpadded downsampling the map is 5×5 by here.",
            fc: "A linear layer from the 336 pooled features to ten class scores. Dropout, when used, acts on its input.",
            input: "Every value is standardised per image before it reaches the network.",
        }[b.type];
        left.appendChild(note);
        const right = document.createElement("div");
        for (const br of b.branches) {
            const d = document.createElement("div");
            d.className = "branch";
            const t = document.createElement("b");
            t.textContent = `${br.k}×${br.k} ${KIND[br.kind]}`;
            d.append(t, br.kind === "maxpool" ? `, stride ${br.s}, pad ${br.p}` : `, ${br.filters} filters, stride ${br.s}, pad ${br.p}`);
            const f = document.createElement("span");
            f.className = "f";
            f.textContent = `${br.formula}  →  ${shape(br.out)}`;
            d.appendChild(f);
            if (br.params) d.append(`${fmt(br.params)} parameters`);
            right.appendChild(d);
        }
        if (b.branches.length > 1) {
            const d = document.createElement("div");
            d.className = "branch";
            const t = document.createElement("b");
            t.textContent = "Concatenate";
            d.append(t, ` ${b.branches.map((x) => x.out[2]).join(" + ")} = ${b.out[2]} channels`);
            right.appendChild(d);
        }
        if (b.type === "fc") {
            const d = document.createElement("div");
            d.className = "branch";
            d.textContent = `336 × 10 weights + 10 biases = ${fmt(b.params)}`;
            right.appendChild(d);
        }
        detailEl.append(left, right);
    }

    // full table
    tableEl.replaceChildren();
    const thead = tableEl.createTHead().insertRow();
    for (const [t, r] of [["Block", 0], ["Branches", 0], ["Input", 1], ["Output", 1], ["Parameters", 1]]) {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = t;
        if (r) th.className = "r";
        thead.appendChild(th);
    }
    const tb = tableEl.createTBody();
    for (const b of arch.layers) {
        const tr = tb.insertRow();
        tr.insertCell().textContent = b.label;
        tr.insertCell().textContent = b.branches.map((br) => br.kind === "maxpool" ? `${br.k}×${br.k} max pool /${br.s}` : `${br.filters} × ${br.k}×${br.k} /${br.s} p${br.p}`).join(" ‖ ") || "–";
        for (const v of [shape(b.in), shape(b.out), fmt(b.params)]) {
            const td = tr.insertCell();
            td.className = "r";
            td.textContent = v;
        }
    }
    const tf = tableEl.createTFoot().insertRow();
    tf.insertCell().textContent = "Total";
    tf.insertCell().textContent = `${fmt(arch.params_no_bn)} without batch norm`;
    tf.insertCell();
    tf.insertCell();
    const td = tf.insertCell();
    td.className = "r";
    td.textContent = fmt(arch.params);

    return { draw: () => { draw(); select(selected); } };
}

function short(name) {
    return name.replace("inception", "inc").replace("downsample", "down").replace("global_avg_pool", "pool").replace("conv1", "conv");
}
