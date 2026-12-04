# Configuration Layout

ReLI uses four strict, versioned configuration families:

| Directory | Schema | Command |
|---|---|---|
| `extraction/` | `reli.extract.v1` | `reli extract-embeddings` |
| `training/` | `reli.build-evidence.v1`, `reli.train.v1` | `reli build-evidence`, `reli train` |
| `indexing/` | `reli.build-index.v1` | `reli build-index` |
| `evaluation/` | `reli.evaluate.v1` | `reli evaluate` |

Scientific parameters belong in YAML. Artifact locations, cache directories,
output directories, devices, and resume behavior are command-line arguments.
Unknown fields are rejected instead of being ignored.

## Extraction profiles

Training-mixture profiles select the 16 logical sources and their deterministic
sampling policy. Evaluation profiles describe one ViDoRe dataset or the
MIRACL-VISION English subset. The checked-in examples use the public
repositories at revision `main`, so they can be run without first discovering
repository commit hashes. For an archival or formal run, replace every
`revision: main` value with the corresponding immutable Hugging Face commit.

Each ViDoRe extraction file is a runnable single-dataset example using
`vidore/arxivqa_test_subsampled`. To extract another benchmark dataset, change
`dataset.id`, keep `split: test`, and write the artifact to the relative
subdirectory used by the selected evaluation profile. The examples use
PyTorch SDPA so FlashAttention is not required; users with a compatible
FlashAttention installation may select `flash_attention_2`.

## Training and indexing profiles

The four training profiles encode the paper SAE dimensions, boundary schedule,
fixed recovery budgets, evidence-guided loss coefficients, and optimizer
settings. Indexing profiles bind each backbone to its access and recovery
budgets, page-level feature budget, `sum_log1p` pooling, BM25 parameters, and
portable recovery-code dtypes.

## Evaluation profiles

Evaluation files are complete system-by-backbone-by-suite profiles. See
[`evaluation/README.md`](evaluation/README.md) for naming, runtime inputs, and
the measurement boundary. Field definitions and cross-checks are documented
in [Configuration Reference](../docs/configuration-reference.md).
