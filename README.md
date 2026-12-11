<div align="center">

# AnchorPT

### Biological States as Correspondence Primitives<br>for Unpaired Single-Cell Multi-Omics Integration

State-level population transport for cross-modal correspondence.

[![License: MIT](https://img.shields.io/badge/License-MIT-0F766E.svg)](LICENSE)
[![Framework: PyTorch](https://img.shields.io/badge/Framework-PyTorch-334155.svg)](requirements.txt)
[![Data: AnnData](https://img.shields.io/badge/Data-AnnData-334155.svg)](docs/preprocessing.md)

**[Get started](docs/quickstart.md)** · **[Installation](docs/installation.md)** · **[Data preparation](docs/preprocessing.md)** · **[Configuration](docs/configuration.md)** · **[Reproducibility](docs/reproducibility.md)**

</div>

<p align="center">
  <a href="experiment/figures/figure2.pdf">
    <img src="docs/assets/framework.png" alt="AnchorPT Framework Overview" width="96%" />
  </a>
</p>
<p align="center">
  <em>Overview of AnchorPT: disentangled latent factor modeling, dynamic state-anchor population transport, and manifold geometry preservation.</em>
</p>

## Overview

AnchorPT studies correspondence between biological populations in **unpaired single-cell multi-omics data**. It learns shared and modality-specific representations, summarizes populations through soft state assignments, and refines the shared representation using transport between state anchors.

The code release includes preprocessing, two-stage training, and embedding evaluation for RNA–ATAC and RNA–protein workflows, together with an extended runner for two or three modalities.

- **Population-level correspondence.** State anchors provide an intermediate resolution between individual cells and whole-assay distributions.
- **Shared and specific factors.** Separate latent factors represent common cellular organization and modality-specific variation.
- **Transport-guided refinement.** Soft correspondence targets refine the representation while preserving its reference geometry.
- **Recorded run settings.** Training exports the integrated AnnData object and effective parameters.

## Start with your data

| Your input | Preparation | Training entry point |
| :--- | :--- | :--- |
| RNA and ATAC: count matrices or AnnData files | [Map ATAC to gene space](docs/preprocessing.md#rnaatac-from-matrix-market) and [prepare AnnData inputs](docs/preprocessing.md#rnaatac-from-anndata) | `code/rna_atac/main_anchorpt.py` |
| RNA and protein AnnData files | [HGNC-based feature mapping](docs/preprocessing.md#rnaprotein) | `code/multimodal/main_anchorpt.py` |
| An assembled three-modality AnnData object | [Input contract and feature masks](docs/preprocessing.md#training-input-contract) | `code/multimodal/main_anchorpt.py` |

Matrix Market count files and AnnData (`.h5ad`) objects are alternative input formats for the same RNA–ATAC workflow. Both preprocessing routes produce a common training AnnData object.

### Quickstart (RNA–ATAC)

```bash
# 1. Install dependencies (CUDA 12.1 PyTorch; see docs/installation.md for CPU/macOS)
git clone https://github.com/yangongjiyu805-arch/anchorpt-multiomics.git
cd anchorpt-multiomics
PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 python -m pip install -r requirements.txt

# 2. Point to your Matrix Market assay directories and matching GTF annotation
export RNA_DIR=/absolute/path/to/rna
export ATAC_DIR=/absolute/path/to/atac
export GTF_FILE=/absolute/path/to/annotation.gtf

# 3. Preprocess, train two-stage AnchorPT (100 / 80 epochs), and evaluate
bash experiment/rna_atac/preprocess.sh
bash experiment/rna_atac/train.sh
bash experiment/rna_atac/evaluate.sh
```

Outputs are written to `results/rna-atac/` (`result.h5ad`, `params.json`, `metrics.tsv`). See the [RNA–ATAC quickstart](docs/quickstart.md), [installation notes](docs/installation.md), and [configuration guide](docs/configuration.md) for AnnData inputs, RNA–protein, and three-modality runs.

## What a run produces

| Artifact | Purpose |
| :--- | :--- |
| `result.h5ad` | Input annotations and learned embeddings |
| `obsm["latent_shared"]` | Primary integration embedding |
| `obsm["latent_specific"]` | Modality-specific latent factors |
| `params.json` | Effective model, optimization, input, and seed settings |
| `metrics.tsv` | Evaluation scores, when the evaluator is run |

The examples use these filenames; output paths are configurable. Diagnostic embeddings and benchmark aggregation are explained in the [reproducibility guide](docs/reproducibility.md).

## Repository map

```text
anchorpt-multiomics/
├── README.md
├── LICENSE
├── requirements.txt
├── code/                           # Implementation and executable entry points
│   ├── README.md                   # Workflow selection
│   ├── preprocessing/              # Matrix/AnnData preparation and splitting
│   ├── rna_atac/                   # RNA–ATAC workflow
│   │   ├── main_anchorpt.py
│   │   ├── evaluate_metrics.py
│   │   └── anchorpt/               # Model, objectives, training, and runner
│   └── multimodal/                 # RNA–protein and three-modality workflow
│       ├── main_anchorpt.py
│       ├── evaluate_metrics.py
│       └── anchorpt/
├── experiment/                     # Executable examples and paper figures
│   ├── rna_atac/                   # Configuration, preprocessing, training, evaluation
│   └── figures/                    # figure1.pdf through figure6.pdf
├── docs/                           # Installation, tutorials, and experiment protocol
│   ├── assets/                     # README framework figure
│   ├── installation.md
│   ├── quickstart.md
│   ├── preprocessing.md
│   ├── configuration.md
│   └── reproducibility.md
└── .github/ISSUE_TEMPLATE/          # Structured issue reporting
```

Method implementations live under [`code/`](code/README.md), and runnable examples under [`experiment/`](experiment/). The two implementation directories each bundle their own `anchorpt` package. Select the runner explicitly as described in [configuration](docs/configuration.md#selecting-the-runner).

Paper figure PDFs are available in [`experiment/figures/`](experiment/figures/).

## Reproducing experiments

This repository contains source code and preprocessing utilities; benchmark datasets, annotation files, checkpoints, and numerical result tables are not bundled.

The [reproducibility guide](docs/reproducibility.md) records the training defaults, output conventions, and evaluation protocol. Both training entry points default to **80 refinement epochs**. Use the corresponding dataset splits and complete experiment configurations when reproducing paper results.

## Questions and contributions

For installation problems or reproducibility questions, [open an issue](https://github.com/yangongjiyu805-arch/anchorpt-multiomics/issues). Include the commit, runner, effective configuration, environment, and traceback. See [CONTRIBUTING.md](CONTRIBUTING.md) for a concise reporting checklist.

## License

Code is released under the [MIT License](LICENSE). Obtain datasets and reference annotations from their respective providers under their applicable terms.
