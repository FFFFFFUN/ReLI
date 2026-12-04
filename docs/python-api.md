# Python API

The command-line interface is the recommended route for complete experiments.
The public Python API supports integration into an existing retrieval service.

## ReLI

```python
from reli import ReLIRetrievalConfig, ReLIRetriever

config = ReLIRetrievalConfig(
    access_budget=8,
    recovery_budget=32,
    candidate_budget=100,
    query_feature_budget=70,
    candidate_page_batch_size=32,
    reconstruction_chunk_tokens=8192,
    reconstruction_backend="triton",
)

retriever = ReLIRetriever.from_serving_artifacts(
    bundle_root="artifacts/index",
    sae_serving_root="artifacts/serving/reli",
    config=config,
    device="cuda:0",
)
try:
    result = retriever.search(query_token_embeddings, rank_limit=5)
finally:
    retriever.close()
```

`query_token_embeddings` is a rank-two PyTorch tensor. `search` prepares and
normalizes it. `search_prepared` accepts contiguous, L2-normalized CPU FP32
tokens when a service wants query preparation outside its timed search
boundary.

`ReLIRetrievalResult` contains:

- sparse candidate IDs and scores;
- final page IDs and reconstructed MaxSim scores;
- sparse-search statistics;
- the decoder backend actually used.

`ReLIRetriever.from_bundle` is also available when a complete training
checkpoint should be loaded directly. `from_serving_artifacts` is preferred
for deployment because it loads only the tensors needed for serving.

## Minimal SAE serving roles

```python
from reli.storage import (
    export_sae_serving_artifact,
    load_sae_serving_artifact,
)

export_sae_serving_artifact(
    "artifacts/checkpoints/sae_final.pt",
    "artifacts/serving/reli",
    role="reli",
)
artifact = load_sae_serving_artifact(
    "artifacts/serving/reli",
    expected_role="reli",
)
```

Role `reli` stores the encoder, decoder atoms, and decoder pre-bias. Role
`access` stores only the encoder tensors used by sparse candidate retrieval.
Both artifacts record the source checkpoint SHA-256 and backbone identity.

## Stored-Dense

```python
from reli import ReLIRetrievalConfig, StoredDenseRetriever
from reli.storage import DensePageStore

dense = DensePageStore("artifacts/dense_store")
retriever = StoredDenseRetriever.from_serving_artifacts(
    bundle_root="artifacts/index",
    sae_serving_root="artifacts/serving/access",
    page_embeddings=dense,
    config=config,
    device="cuda:0",
)
try:
    result = retriever.search(query_token_embeddings, rank_limit=5)
finally:
    retriever.close()
```

Stored-Dense validates that the dense store and sparse index were built from
the same embedding artifact and preserve the same page order.

## Uncompressed retrieval

```python
from reli import UncompressedRetriever
from reli.storage import DensePageStore

dense = DensePageStore("artifacts/dense_store")
retriever = UncompressedRetriever(
    dense,
    page_batch_size=32,
    device="cuda:0",
)
try:
    result = retriever.search(query_token_embeddings, rank_limit=5)
finally:
    retriever.close()
```

The uncompressed retriever streams batches from the memory-mapped FP16 dense
store and performs exhaustive MaxSim.

## Dataset and artifact APIs

`reli.data` exports:

- `RetrievalDataset` and `DatasetIdentity`;
- `PageRecord`, `QueryRecord`, and `RelevanceJudgment`;
- `ExtractionOptions` and `extract_evaluation_embeddings`;
- `ViDoReBEIRDataset` and `MiraclVisionEnglishDataset`;
- `ShardedEmbeddingReader`.

Index loaders are available from `reli.indexing`:

- `load_index_bundle` for sparse access plus recovery codes;
- `load_sparse_access_bundle` for access-only serving;
- `SparseAccessIndex` as the public name for the CSR BM25 index.

All artifact loaders validate manifests and checksums before returning
memory-mapped stores.
