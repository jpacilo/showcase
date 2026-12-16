---
title: Re-thinking generalisation in deep learning
emoji: 🎲
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Replicating random-label experiments on CIFAR-10
---

# Re-thinking generalisation in deep learning

An interactive replication of Zhang et al. (2017), *Understanding deep learning requires rethinking generalization*. A small Inception network, MiniGoogLeNet, learns CIFAR-10 to about 86% test accuracy, and the same network, unchanged, memorises random labels, shuffled pixels and pure Gaussian noise. The page walks through what that does to the classical explanations of generalisation, and backs each step with an experiment.

**Live website:** https://huggingface.co/spaces/jpacilo/rethinking-generalisation

The page has eight parts:

1. **The question.** The generalisation gap, the capacity-based explanation for it, and the randomisation test.
2. **The network and its inputs.** MiniGoogLeNet block by block, with every feature-map size worked out from kernel, stride and padding, and the per-image preprocessing.
3. **Networks fit random labels.** Training curves for true labels and four randomisations, time to fit and test error against label corruption (MiniGoogLeNet against an MLP), and a side-by-side of what the true-label and random-label networks predict.
4. **Signal first, noise later.** Training accuracy split into clean and corrupted examples, showing patterns are learnt before noise is memorised.
5. **Why capacity can't be the explanation.** The argument in plain words, and an interactive version of the paper's Theorem 1 (any labels on n points with 2n + d weights), also built on real CIFAR-10 images.
6. **Regularisation.** Weight decay and augmentation switched on and off, plus the headline result of the original dropout study.
7. **Implicit regularisation in linear models.** Exact minimum-norm kernel interpolation on CIFAR-10.
8. **What it adds up to.** Four takeaways, with pointers to later work.

A glossary explains every term in plain words, and the references list the papers behind each idea.

## How it is built

All computation is Python. The page is static HTML that draws the experiment logs with D3, so it needs no server.

| Experiment | Code | Output | Compute |
|---|---|---|---|
| MiniGoogLeNet under 12 settings | `experiments/run_all.py` | `results/runs/*.json` | about 5.5 h, Apple M3 Pro (MPS) |
| MLP 1×512 under label corruption | `experiments/mlp.py corruption` | `results/mlp_corruption.json` | about 7 min, CPU |
| Kernel interpolation, Theorem 1 | `experiments/linear.py` | `results/*.json` | about 10 min, CPU |
| Original dropout study (6 runs) | earlier notebook | `data/dropout.json` | 2 h, M3 Pro |

`scripts/export.py` turns the results into the compact files in `data/` that the page reads. `scripts/claims.py` computes every number quoted in the prose from those files and writes it into `index.html`. The tests fail if the two ever disagree, or if a figure the page quotes from the paper does not match the paper.

```
rethink/        model, data and preprocessing, training loop, Theorem 1, linear models
experiments/    scripts that produce results/
scripts/        export to data/, claim checking, link config
data/           what the page reads
tests/          pytest: model and preprocessing correctness, every claim on the page, every figure quoted from the paper
```

## Reproduce

Run these from this project's folder (`rethinking-generalisation/` if you cloned the showcase repo):

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m scripts.fetch_data      # CIFAR-10 into .cifar/ (or set CIFAR_DIR)
python -m experiments.run_all
python -m experiments.mlp corruption
python -m experiments.linear kernel theorem
python -m scripts.export && python -m scripts.claims
pytest
python -m http.server 8000   # then open http://localhost:8000
```

`config/site.yaml` holds the GitHub and Hugging Face accounts. After changing it, run `python -m scripts.config`.

## Changes from the original project

The original was a single notebook: MiniGoogLeNet, the preprocessing and a dropout study. Its model and preprocessing are kept, with these changes:

- TensorFlow is no longer needed. `per_image_standardization` is reimplemented in NumPy and tested against its definition.
- The architecture is defined once as data, and the layer table on the page is generated from it and checked against a real forward pass. This also fixes a swapped label in the old shape appendix: the second downsample's convolution has 96 filters and its pool keeps 144 channels.
- Training follows the paper's CIFAR-10 setup (momentum 0.9, learning rate 0.1, ×0.95 per epoch), with batch size 128, which the paper does not specify. The dropout study keeps its own settings, which are stated on the page.
- Final training accuracy is measured in evaluation mode, so "fits the training set" does not rest on running averages taken with dropout active.

## License

MIT. See [LICENSE](LICENSE).
