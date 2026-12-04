# ReLI

Official implementation of **Efficient yet Effective: Visual Document Retrieval via
Plug-and-Play Reconstructive Late Interaction**, accepted at AAAI-27 (Main Track).

Song-Liang Pan, Chun Yang, Chao Dong, Da-Han Wang, Xiaobin Zhu, and Xu-Cheng Yin.

ReLI is a plug-and-play retrieval framework for frozen multi-vector visual
document retrieval (VDR) backbones. It stores sparse page-token codes, uses a
page-level inverted index to retrieve candidates, and reconstructs dense
page-token embeddings only for final MaxSim reranking.

The release provides:

- adapters for ColQwen2.5, Argus-9B, Nemotron-4B, and Nemotron-8B;
- deterministic extraction of training and evaluation embeddings;
- boundary-adaptive Top-\(K\) SAE training with evidence-guided reconstruction;
- sparse access indices and packed token-level recovery codes;
- one evaluator for ReLI, the uncompressed baseline, and the Stored-Dense
  representation-role control.

The repository contains implementation and reproducibility instructions. It
does not redistribute datasets, model weights, checkpoints, or paper result
files.

## Installation

ReLI requires Python 3.10 or newer and PyTorch 2.4 or newer. For retrieval
from a prepared index, install the base package and follow the
[minimal retrieval example](examples/README.md#minimal-retrieval).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

To extract embeddings with ColQwen2.5, install the data and backbone extras:

```bash
python -m pip install -e ".[data,colqwen]"
```

For Argus or Nemotron, replace `colqwen` with `argus` or `nemotron`. The
optimized decoder is available on Linux CUDA systems through the `triton`
extra:

```bash
python -m pip install -e ".[data,nemotron,triton]"
```

The committed extraction profiles use PyTorch SDPA for portability.
FlashAttention 2 can be selected when a build compatible with the local
PyTorch and CUDA versions is available. See
[Environment Setup](docs/environment.md) for backend selection.

## Five-command workflow

ReLI exposes five command families:

```text
reli extract-embeddings
reli build-evidence
reli train
reli build-index
reli evaluate
```

An end-to-end run invokes `extract-embeddings` once for the training mixture
and once for each evaluation dataset. The following example uses ColQwen2.5
and one ViDoRe V1 dataset. The example profiles use public repositories at
revision `main`; replace these revisions with immutable commits when archiving
a formal run.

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

# 4. Extract one evaluation dataset, then build its serving index.
reli extract-embeddings \
  --config configs/extraction/vidore_colqwen25.yaml \
  --output-dir artifacts/evaluation_embeddings/vidore_v1/arxivqa_test_subsampled

reli build-index \
  --config configs/indexing/colqwen25.yaml \
  --embedding-dir artifacts/evaluation_embeddings/vidore_v1/arxivqa_test_subsampled \
  --checkpoint artifacts/checkpoints/colqwen25/sae_final.pt \
  --output-dir artifacts/indices/vidore_v1/arxivqa_test_subsampled

# 5. Evaluate one serving system in one isolated invocation.
reli evaluate \
  --config configs/evaluation/vidore_v1_colqwen25_reli.yaml \
  --embedding-root artifacts/evaluation_embeddings \
  --index-root artifacts/indices \
  --checkpoint artifacts/checkpoints/colqwen25/sae_final.pt \
  --serving-state-root artifacts/serving/colqwen25_reli \
  --output-dir artifacts/evaluations/vidore_v1_colqwen25_reli
```

Repeat the extraction and index commands for every dataset listed in the
evaluation profile. `--resume` continues a compatible interrupted artifact;
identity checks reject a different dataset, checkpoint, or scientific
configuration.

## Public systems

| System | Full-corpus state | Candidate access | Final scoring |
|---|---|---|---|
| ReLI | Sparse index and packed recovery codes | Sparse SAE codes | Reconstructed page tokens with original dense query tokens |
| Stored-Dense | Sparse index and original dense page-token store | Sparse SAE codes | Original dense page and query tokens |
| Uncompressed | Original dense page-token store | Exhaustive scan | Original dense page and query tokens |

ReLI loads a minimal SAE serving artifact with role `reli`, containing the
encoder and decoder tensors. Stored-Dense loads role `access`, which contains
only the encoder state needed for candidate retrieval. The evaluator creates a
missing serving artifact from `--checkpoint`; later runs can omit the
checkpoint and load the identity-bound serving artifact directly.

## Documentation

- [Documentation index](docs/README.md)
- [Datasets and backbones](docs/datasets-and-backbones.md)
- [Preprocessing](docs/preprocessing.md)
- [Training](docs/training.md)
- [Index construction](docs/index-construction.md)
- [Retrieval and evaluation](docs/retrieval-and-evaluation.md)
- [Configuration reference](docs/configuration-reference.md)
- [Python API](docs/python-api.md)
- [Paper-to-code map](docs/paper-to-code-map.md)
- [External baselines](docs/external-baselines.md)
- [Troubleshooting](docs/troubleshooting.md)

The [examples](examples/README.md) directory contains artifact-based retrieval
and a local custom-dataset adapter. Use `reli --help` or
`reli <command> --help` for the complete command-line interface.

## License

The ReLI code is available under the [MIT License](LICENSE).
