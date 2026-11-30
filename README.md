# Showcase

Technical reports and explainers on AI, algorithms and related topics by Joshua Paolo Acilo. Each folder is a self-contained project, published as its own Hugging Face Space.

| Project | What it is | Live page |
|---|---|---|
| [understanding-search](understanding-search/) | Interactive explainer and benchmark of heuristic search on the 8-puzzle | [Space](https://huggingface.co/spaces/jpacilo/understanding-search) |
| [rethinking-generalisation](rethinking-generalisation/) | Replication of Zhang et al. (2017) on CIFAR-10 | [Space](https://huggingface.co/spaces/jpacilo/rethinking-generalisation) |

## Deploying

`./deploy.sh <project>` pushes one project's committed files to the Space named in its `config/site.yaml`. Each Space receives only that project's folder.
