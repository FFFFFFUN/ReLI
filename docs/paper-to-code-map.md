# Paper-to-Code Map

| Paper component | Public implementation |
|---|---|
| frozen VDR backbones | [`src/reli/backbones/`](../src/reli/backbones) |
| page/query embedding extraction | [`src/reli/data/extraction.py`](../src/reli/data/extraction.py) |
| deterministic training mixture | [`src/reli/data/training_sources.py`](../src/reli/data/training_sources.py), [`sampling.py`](../src/reli/data/sampling.py) |
| Top-\(K\) SAE | [`src/reli/sae/model.py`](../src/reli/sae/model.py) |
| access and recovery code prefixes | [`src/reli/representation/codes.py`](../src/reli/representation/codes.py) |
| page/query sparse aggregation | [`src/reli/representation/aggregation.py`](../src/reli/representation/aggregation.py) |
| page/query feature pruning | [`src/reli/representation/pruning.py`](../src/reli/representation/pruning.py) |
| BM25 sparse access | [`src/reli/indexing/bm25.py`](../src/reli/indexing/bm25.py) |
| sparse index and recovery-store construction | [`src/reli/indexing/build.py`](../src/reli/indexing/build.py) |
| candidate retrieval | [`src/reli/retrieval/access.py`](../src/reli/retrieval/access.py) |
| packed recovery-code storage | [`src/reli/storage/recovery.py`](../src/reli/storage/recovery.py) |
| PyTorch and Triton reconstruction | [`src/reli/retrieval/reconstruction.py`](../src/reli/retrieval/reconstruction.py) |
| streaming reconstructed MaxSim | [`src/reli/retrieval/reranking.py`](../src/reli/retrieval/reranking.py) |
| complete ReLI serving path | [`src/reli/retrieval/system.py`](../src/reli/retrieval/system.py) |
| Stored-Dense and uncompressed controls | [`src/reli/retrieval/baselines.py`](../src/reli/retrieval/baselines.py) |
| boundary-adaptive supervision | [`src/reli/training/schedules.py`](../src/reli/training/schedules.py), [`objective.py`](../src/reli/training/objective.py) |
| evidence-guided reconstruction | [`src/reli/training/evidence.py`](../src/reli/training/evidence.py), [`losses.py`](../src/reli/training/losses.py) |
| SAE trainer | [`src/reli/training/trainer.py`](../src/reli/training/trainer.py) |
| quality, storage, and latency protocol | [`src/reli/evaluation/runner.py`](../src/reli/evaluation/runner.py) |
| deterministic latency samples | [`src/reli/evaluation/sampling.py`](../src/reli/evaluation/sampling.py) |
| nDCG and repeat aggregation | [`src/reli/evaluation/metrics.py`](../src/reli/evaluation/metrics.py) |

## Command mapping

| Command | Entry point |
|---|---|
| `reli extract-embeddings` | [`src/reli/cli/extract_embeddings.py`](../src/reli/cli/extract_embeddings.py) |
| `reli build-evidence` | [`src/reli/cli/build_evidence.py`](../src/reli/cli/build_evidence.py) |
| `reli train` | [`src/reli/cli/train.py`](../src/reli/cli/train.py) |
| `reli build-index` | [`src/reli/cli/build_index.py`](../src/reli/cli/build_index.py) |
| `reli evaluate` | [`src/reli/cli/evaluate.py`](../src/reli/cli/evaluate.py) |

The committed configurations under [`configs/`](../configs/README.md) bind
these components into the paper profiles without embedding machine-specific
paths.
