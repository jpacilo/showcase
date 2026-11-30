// Reads config/site.yaml and writes its links into README.md and index.html.
// Usage: node scripts/config.js          rewrite the files
//        node scripts/config.js --check  exit 1 if any file is out of date

import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const FILES = ["README.md", "index.html"];

/** Minimal YAML reader for this file's shape: comments, scalars, one level of nesting. */
export function loadConfig(path = `${root}config/site.yaml`) {
    const out = {};
    let section = null;
    for (const raw of readFileSync(path, "utf8").split("\n")) {
        const line = raw.replace(/\s+#.*$|^\s*#.*$/, "");
        if (!line.trim()) continue;
        const m = line.match(/^(\s*)([\w-]+):\s*(.*)$/);
        if (!m) throw new Error(`config/site.yaml: cannot parse "${raw}"`);
        const [, indent, key, value] = m;
        const v = value.replace(/^["']|["']$/g, "");
        if (!indent) {
            if (v) { out[key] = v; section = null; } else section = out[key] = {};
        } else if (section) section[key] = v;
        else throw new Error(`config/site.yaml: unexpected indent on "${raw}"`);
    }
    return out;
}

export function links(cfg) {
    return {
        github: `https://github.com/${cfg.github.user}/${cfg.github.repo}/tree/main/${cfg.github.path}`,
        space: `https://huggingface.co/spaces/${cfg.huggingface.user}/${cfg.huggingface.space}`,
    };
}

export function apply(text, cfg) {
    const L = links(cfg);
    return text
        .replace(/https:\/\/github\.com\/[\w.-]+\/[\w.-]+(\/tree\/main\/[\w.-]+)?/g, L.github)
        .replace(/https:\/\/huggingface\.co\/spaces\/[\w.-]+\/[\w.-]+/g, L.space);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
    const cfg = loadConfig();
    const check = process.argv.includes("--check");
    let stale = 0;
    for (const f of FILES) {
        const path = `${root}${f}`, before = readFileSync(path, "utf8"), after = apply(before, cfg);
        if (before === after) continue;
        stale++;
        if (check) console.error(`${f} is out of date with config/site.yaml`);
        else { writeFileSync(path, after); console.log(`updated ${f}`); }
    }
    if (check && stale) process.exit(1);
    if (!stale) console.log("links already match config/site.yaml");
}
