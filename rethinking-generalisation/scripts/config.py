"""Write the links in config/site.yaml into README.md and index.html.

    python -m scripts.config          # rewrite the files
    python -m scripts.config --check  # exit 1 if any file is out of date
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["README.md", "index.html"]


def load_config(path=ROOT / "config" / "site.yaml"):
    """Minimal reader for this file's shape: comments, scalars, one level of nesting."""
    out, section = {}, None
    for raw in Path(path).read_text().splitlines():
        line = re.sub(r"\s+#.*$|^\s*#.*$", "", raw)
        if not line.strip():
            continue
        m = re.match(r"^(\s*)([\w-]+):\s*(.*)$", line)
        if not m:
            raise ValueError(f"config/site.yaml: cannot parse {raw!r}")
        indent, key, value = m.groups()
        value = value.strip("\"'")
        if not indent:
            if value:
                out[key], section = value, None
            else:
                section = out[key] = {}
        elif section is not None:
            section[key] = value
        else:
            raise ValueError(f"config/site.yaml: unexpected indent on {raw!r}")
    return out


def links(cfg):
    return {
        "github": f"https://github.com/{cfg['github']['user']}/{cfg['github']['repo']}/tree/main/{cfg['github']['path']}",
        "space": f"https://huggingface.co/spaces/{cfg['huggingface']['user']}/{cfg['huggingface']['space']}",
    }


def apply(text, cfg):
    L = links(cfg)
    # profile links (github.com/user) stay; repo links (github.com/user/repo) follow the config
    text = re.sub(r"https://github\.com/[\w.-]+/[\w.-]+(/tree/main/[\w.-]+)?", L["github"], text)
    return re.sub(r"https://huggingface\.co/spaces/[\w.-]+/[\w.-]+", L["space"], text)


def main(argv):
    cfg, stale = load_config(), 0
    for f in FILES:
        p = ROOT / f
        before = p.read_text()
        after = apply(before, cfg)
        if before == after:
            continue
        stale += 1
        if "--check" in argv:
            print(f"{f} is out of date with config/site.yaml")
        else:
            p.write_text(after)
            print(f"updated {f}")
    if not stale:
        print("links already match config/site.yaml")
    return 1 if stale and "--check" in argv else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
