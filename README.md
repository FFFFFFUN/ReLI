<div align="center">

# ReLI: Reconstructive Late Interaction

**Efficient yet Effective: Visual Document Retrieval via Plug-and-Play Reconstructive Late Interaction**

Song-Liang Pan, Chun Yang, Chao Dong, Da-Han Wang, Xiaobin Zhu, and Xu-Cheng Yin

*AAAI Conference on Artificial Intelligence (AAAI-27), Main Track*

<!-- Uncomment once the arXiv version is public:
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
-->
[![AAAI-27](https://img.shields.io/badge/AAAI-2027-1f5fa8.svg)](#citation)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f.svg)](LICENSE)

</div>

ReLI is a plug-and-play retrieval framework for **frozen** multi-vector visual
document retrieval (VDR) backbones. Instead of storing dense page-token
embeddings, it stores sparse SAE codes, retrieves candidate pages through a
page-level sparse inverted index, and reconstructs dense page tokens **only
for the candidates** before MaxSim reranking with the original dense query
tokens.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="ReLI framework: offline sparse indexing and online two-stage retrieval">
</p>

## Highlights

- **Plug-and-play.** The VDR backbone stays frozen. ReLI adds one sparse
  autoencoder (SAE) per backbone and works with ColQwen2.5, Argus-9B,
  Nemotron-4B, and Nemotron-8B.
- **Sparse access, dense ranking.** Sparse codes are enough to find
  candidates; decoding the same codes before MaxSim recovers ranking quality.
  Reconstruction and dense MaxSim are limited to the candidate set.
- **Recovery-oriented SAE training.** Boundary-adaptive supervision and an
  evidence-guided reconstruction loss target the sparsity budgets used at
  inference and the page tokens that matter for query–page matching.

<p align="center">
  <img src="assets/motivation.png" width="100%" alt="Direct sparse matching versus decoded matching">
</p>
<p align="center"><sub>With the same sparse codes, decoding both sides before MaxSim improves nDCG@5 over direct sparse matching on all four backbones.</sub></p>

## Main results

ViDoRe V1/V2 at the paper's fixed operating points. **Comp.** is the serving
storage compression relative to the uncompressed baseline, and **ms/q** is
retrieval latency per query.

<table>
  <thead>
    <tr>
      <th rowspan="2">Backbone</th><th rowspan="2">System</th>
      <th colspan="3">ViDoRe V1</th><th colspan="3">ViDoRe V2</th>
    </tr>
    <tr>
      <th>nDCG@5</th><th>Comp.</th><th>ms/q</th>
      <th>nDCG@5</th><th>Comp.</th><th>ms/q</th>
    </tr>
  </thead>
  <tbody>
    <tr><td rowspan="2">ColQwen2.5 (<i>D</i>=128)</td><td>Baseline</td>
      <td align="right">89.59</td><td align="right">1.00×</td><td align="right">48.71</td>
      <td align="right">60.81</td><td align="right">1.00×</td><td align="right">79.81</td></tr>
    <tr><td><b>ReLI</b></td>
      <td align="right">89.12</td><td align="right">3.40×</td><td align="right">9.76</td>
      <td align="right">59.69</td><td align="right">3.35×</td><td align="right">10.17</td></tr>
    <tr><td rowspan="2">Argus-9B (<i>D</i>=1024)</td><td>Baseline</td>
      <td align="right">92.54</td><td align="right">1.00×</td><td align="right">217.85</td>
      <td align="right">69.15</td><td align="right">1.00×</td><td align="right">337.39</td></tr>
    <tr><td><b>ReLI</b></td>
      <td align="right">92.03</td><td align="right">14.16×</td><td align="right">13.07</td>
      <td align="right">67.91</td><td align="right">13.43×</td><td align="right">12.84</td></tr>
    <tr><td rowspan="2">Nemotron-4B (<i>D</i>=2560)</td><td>Baseline</td>
      <td align="right">91.61</td><td align="right">1.00×</td><td align="right">308.91</td>
      <td align="right">64.46</td><td align="right">1.00×</td><td align="right">516.77</td></tr>
    <tr><td><b>ReLI</b></td>
      <td align="right">91.01</td><td align="right">28.32×</td><td align="right">14.74</td>
      <td align="right">65.10</td><td align="right">25.03×</td><td align="right">15.75</td></tr>
    <tr><td rowspan="2">Nemotron-8B (<i>D</i>=4096)</td><td>Baseline</td>
      <td align="right">92.71</td><td align="right">1.00×</td><td align="right">461.58</td>
      <td align="right">65.39</td><td align="right">1.00×</td><td align="right">775.72</td></tr>
    <tr><td><b>ReLI</b></td>
      <td align="right">92.17</td><td align="right">38.87×</td><td align="right">20.23</td>
      <td align="right">65.58</td><td align="right">32.92×</td><td align="right">21.49</td></tr>
  </tbody>
</table>

On the full English subset of MIRACL-VISION with Nemotron-4B:

| System | nDCG@5 | Storage (GB) | ms/q |
|---|---:|---:|---:|
| Baseline (exhaustive MaxSim) | 66.92 | 175.57 | 112,891.87 |
| **ReLI** (*M* = 1,500) | 66.68 | 4.78 | 243.71 |

The paper also compares PLAID, token pooling, and SSR at the same operating
points; see [External baselines](docs/external-baselines.md) for how they are
run.

## Installation

ReLI requires Python 3.10+ and PyTorch 2.4+.

```bash
git clone https://github.com/FFFFFFUN/ReLI.git
cd ReLI
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Optional extras:

| Extra | Purpose |
|---|---|
| `data` | dataset loading and embedding extraction |
| `colqwen`, `argus`, `nemotron` | backbone adapters |
| `triton` | optimized reconstruction kernel (Linux + CUDA) |
| `dev` | tests and packaging |

For example, to extract embeddings with Nemotron and use the Triton decoder:

```bash
python -m pip install -e ".[data,nemotron,triton]"
```

The extraction profiles use PyTorch SDPA; FlashAttention 2 can be selected
when a compatible build is installed. See [Environment setup](docs/environment.md).

## Reproducing the paper

The repository does not redistribute datasets, model weights, SAE
checkpoints, or result files. The pipeline below rebuilds them from public
sources with five commands:

```text
reli extract-embeddings → reli build-evidence → reli train → reli build-index → reli evaluate
```

Example with ColQwen2.5 on one ViDoRe V1 dataset:

```bash
# 1. Extract the training mixture.
reli extract-embeddings \
  --config configs/extraction/training_mixture_colqwen25.yaml \
  --output-dir artifacts/training_embeddings/colqwen25

# 2. Build token-level retrieval evidence.
reli build-evidence \
  --config configs/training/build_evidence.yaml \
  --embedding-dir artifacts/training_embeddings/colqwen25 \
  --output-dir artifacts/evidence/colqwen25

# 3. Train the recovery-oriented SAE.
reli train \
  --config configs/training/colqwen25.yaml \
  --embedding-dir artifacts/training_embeddings/colqwen25 \
  --evidence-dir artifacts/evidence/colqwen25 \
  --output-dir artifacts/checkpoints/colqwen25

# 4. Extract one evaluation dataset and build its serving index.
reli extract-embeddings \
  --config configs/extraction/vidore_colqwen25.yaml \
  --output-dir artifacts/evaluation_embeddings/vidore_v1/arxivqa_test_subsampled

reli build-index \
  --config configs/indexing/colqwen25.yaml \
  --embedding-dir artifacts/evaluation_embeddings/vidore_v1/arxivqa_test_subsampled \
  --checkpoint artifacts/checkpoints/colqwen25/sae_final.pt \
  --output-dir artifacts/indices/vidore_v1/arxivqa_test_subsampled

# 5. Evaluate one serving system per invocation.
reli evaluate \
  --config configs/evaluation/vidore_v1_colqwen25_reli.yaml \
  --embedding-root artifacts/evaluation_embeddings \
  --index-root artifacts/indices \
  --checkpoint artifacts/checkpoints/colqwen25/sae_final.pt \
  --serving-state-root artifacts/serving/colqwen25_reli \
  --output-dir artifacts/evaluations/vidore_v1_colqwen25_reli
```

Step 4 covers one dataset. To extract and index a whole suite in one command:

```bash
python scripts/prepare_vidore.py --backbone colqwen25 --suite vidore_v1 \
  --checkpoint artifacts/checkpoints/colqwen25/sae_final.pt
```

All models and datasets are pinned to the public commits used in the paper
([list](docs/datasets-and-backbones.md#pinned-revisions)). Every
artifact records the dataset, model revision, checkpoint, and scientific
configuration it was built from; `--resume` continues a compatible
interrupted run and rejects an incompatible one. Run `reli <command> --help`
for all options.

### Evaluated systems

| System | Full-corpus state | Candidate access | Final scoring |
|---|---|---|---|
| **ReLI** | sparse index + packed recovery codes | sparse SAE codes | reconstructed page tokens × original dense query tokens |
| Stored-Dense | sparse index + original dense page tokens | sparse SAE codes | original dense page and query tokens |
| Uncompressed | original dense page tokens | exhaustive scan | original dense page and query tokens |

Stored-Dense keeps ReLI's candidate access but scores candidates with the
original dense page tokens, isolating the effect of reconstruction.

## Repository layout

```text
configs/     YAML profiles with the paper's settings (extraction, training, indexing, evaluation)
docs/        step-by-step guides and references
examples/    minimal retrieval from a built index; custom local dataset
scripts/     helper for extracting and indexing a full ViDoRe suite
src/reli/    package: backbones, data, sae, training, indexing, retrieval, evaluation, cli
tests/       unit tests
```

## Documentation

| Guide | Reference |
|---|---|
| [Environment setup](docs/environment.md) | [Configuration reference](docs/configuration-reference.md) |
| [Datasets and backbones](docs/datasets-and-backbones.md) | [Python API](docs/python-api.md) |
| [Preprocessing](docs/preprocessing.md) | [Paper-to-code map](docs/paper-to-code-map.md) |
| [Training](docs/training.md) | [External baselines](docs/external-baselines.md) |
| [Index construction](docs/index-construction.md) | [Troubleshooting](docs/troubleshooting.md) |
| [Retrieval and evaluation](docs/retrieval-and-evaluation.md) | [Examples](examples/README.md) |

## Citation

If you find ReLI useful, please cite:

```bibtex
@inproceedings{pan2027reli,
  title     = {Efficient yet Effective: Visual Document Retrieval via Plug-and-Play Reconstructive Late Interaction},
  author    = {Pan, Song-Liang and Yang, Chun and Dong, Chao and Wang, Da-Han and Zhu, Xiaobin and Yin, Xu-Cheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). Backbone model
weights and datasets are distributed by their owners under their own
licenses; please check the corresponding model and dataset cards before use.
