"""Every number quoted in the page's prose, computed from data/*.json.

    python -m scripts.claims          # write the values into index.html
    python -m scripts.claims --check  # exit 1 if index.html disagrees with the data

index.html marks each quoted number as <span data-claim="key">value</span>
(or <dd data-claim="key">). The tests run --check, so the text cannot drift
from the experiment logs.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PAGE = ROOT / "index.html"
SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def load(name):
    p = DATA / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def pct(v, d=1):
    return f"{v:.{d}f}%"


def sci(v):
    m, e = f"{v:.1e}".split("e")
    return f"{m} × 10{str(int(e)).translate(SUPERSCRIPT)}"


def compute():
    c = {}
    arch, runs, mlp_c = load("architecture"), load("runs"), load("mlp_corruption")
    thm, drop, kern = load("theorem1"), load("dropout"), load("kernel")

    if arch:
        c["params_bn"] = f"{arch['params']:,}"
        c["params_no_bn"] = f"{arch['params_no_bn']:,}"
        c["bn_extra"] = f"{arch['params'] - arch['params_no_bn']:,}"

    if runs:
        def final(k, f):
            return runs[k]["final"][f] if k in runs else None
        if "true" in runs:
            c["true_test"] = pct(final("true", "test_acc"))
            c["true_fit_k"] = f"{runs['true']['fit_step'] / 1000:.1f}k"
        if "random_labels" in runs:
            c["rand_train"] = pct(final("random_labels", "train_eval_acc"), 2)
            c["rand_train_eval"] = pct(final("random_labels", "train_eval_acc"), 2)
            c["rand_test"] = pct(final("random_labels", "test_acc"))
            fs, base = runs["random_labels"]["fit_step"], runs.get("true", {}).get("fit_step")
            if fs and base:
                c["rand_fit_k"] = f"{fs / 1000:.1f}k steps"
                c["rand_fit_ratio"] = f"{fs / base:.1f}×"
        for key, run in [("shuffled_test", "shuffled_pixels"), ("randpix_test", "random_pixels"), ("gauss_test", "gaussian")]:
            if run in runs:
                c[key] = pct(final(run, "test_acc"))
        if "gaussian" in runs:
            c["gauss_train_eval"] = pct(final("gaussian", "train_eval_acc"), 2)
        if "random_labels_wd" in runs:
            rw = runs["random_labels_wd"]
            c["randwd_train"] = pct(rw["final"]["train_eval_acc"], 2)
            for key, run in [("randwd_onset", "random_labels_wd"), ("rand_onset", "random_labels")]:
                if run in runs:  # first epoch with training accuracy above 20% (chance is 10%)
                    c[key] = str(next(e["epoch"] for e in runs[run]["epochs"] if e["train_acc"] > 20))
            if rw["fit_step"] and "random_labels" in runs:
                c["randwd_fit_ratio"] = f"{rw['fit_step'] / runs['random_labels']['fit_step']:.1f}×"
        for key, run in [("wd_test", "wd"), ("crop_test", "crop")]:
            if run in runs:
                c[key] = pct(final(run, "test_acc"))
        if "corrupt_0.4" in runs:
            E = runs["corrupt_0.4"]["epochs"]
            peak = max(E, key=lambda e: e["test_acc"])
            c["c40_peak"] = pct(peak["test_acc"])
            c["c40_peak_epoch"] = str(peak["epoch"])
            c["c40_final"] = pct(E[-1]["test_acc"])

    if mlp_c:
        by_p = {r["corruption"]: r for r in mlp_c["runs"]}
        if 0.0 in by_p:
            c["mlp_true_test"] = pct(by_p[0.0]["test_acc"])
        if 1.0 in by_p:
            c["mlp_rand_train"] = pct(by_p[1.0]["train_acc"])

    n_nets = len(runs or {}) + len((drop or {}).get("runs", [])) + len((mlp_c or {}).get("runs", []))
    c["n_networks"] = str(n_nets)

    if thm:
        c["thm_max_w"] = sci(max(r["max_abs_w"] for r in thm["cifar"]))

    if drop:
        R = drop["runs"]
        c["d00"] = pct(R[0]["accuracy"], 2)
        c["d09"] = pct(R[-1]["accuracy"], 2)

    if kern:
        n = max(kern["sizes"])
        at = {r["corruption"]: r for r in kern["runs"] if r["n"] == n}
        c["kernel_20k"] = pct(at[0.0]["test_acc"])
        c["kernel_n_max"] = f"{n:,}"
        c["kernel_norm_ratio"] = f"{at[1.0]['norm'] / at[0.0]['norm']:.2f}×"

    return c


PATTERN = re.compile(r'(data-claim="([\w.]+)"[^>]*>)([^<]*)(<)')


def apply(html, claims):
    missing = set()

    def sub(m):
        key = m.group(2)
        if key not in claims:
            missing.add(key)
            return m.group(0)
        return m.group(1) + claims[key] + m.group(4)

    return PATTERN.sub(sub, html), missing


def main(argv):
    claims = compute()
    html = PAGE.read_text()
    new, missing = apply(html, claims)
    if "--check" in argv:
        bad = [m.group(2) for m in PATTERN.finditer(html) if m.group(2) in claims and m.group(3) != claims[m.group(2)]]
        if bad or missing:
            print(f"out of date: {sorted(set(bad))}; no data for: {sorted(missing)}")
            return 1
        print(f"all {len(PATTERN.findall(html))} claims match the data")
        return 0
    if new != html:
        PAGE.write_text(new)
    print(f"wrote {len(claims)} claims; no data yet for: {sorted(missing) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
