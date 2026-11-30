// README.md and index.html must link to the accounts in config/site.yaml.

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadConfig, links, apply } from "../scripts/config.js";

const cfg = loadConfig();

test("config/site.yaml has every field", () => {
    for (const v of [cfg.author, cfg.github?.user, cfg.github?.repo, cfg.github?.path, cfg.huggingface?.user, cfg.huggingface?.space])
        assert.ok(v, "missing field");
});

for (const f of ["README.md", "index.html"]) {
    test(`${f} links match config/site.yaml (run \`npm run config\` to fix)`, () => {
        const text = readFileSync(new URL(`../${f}`, import.meta.url), "utf8");
        assert.equal(apply(text, cfg), text);
    });
}

test("the page links to the GitHub repo and the README to the Space", () => {
    const L = links(cfg);
    assert.ok(readFileSync(new URL("../index.html", import.meta.url), "utf8").includes(L.github));
    assert.ok(readFileSync(new URL("../README.md", import.meta.url), "utf8").includes(L.space));
});
