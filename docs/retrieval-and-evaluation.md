# Retrieval and Evaluation

The unified evaluator runs one system per invocation. Loading each system in a
separate process keeps its natural serving state and prevents cross-system
cache or memory residency from affecting another measurement.

## Serving paths

| System | Sparse index | Recovery codes | Minimal SAE role | Dense page store | Query path |
|---|---:|---:|---|---:|---|
| ReLI | yes | yes | `reli` | no | sparse access, candidate decoding, dense MaxSim |
| Stored-Dense | yes | no | `access` | yes | sparse access, original-dense candidate MaxSim |
| Uncompressed | no | no | none | yes | exhaustive dense MaxSim |

All systems start from precomputed dense query-token embeddings. ReLI and
Stored-Dense encode the query for sparse access, while ReLI retains the
original normalized dense query tokens for final MaxSim.

## ReLI evaluation

```bash
reli evaluate \
  --config configs/evaluation/vidore_v1_nemotron4b_reli.yaml \
  --embedding-root artifacts/evaluation_embeddings \
  --index-root artifacts/indices \
  --checkpoint artifacts/checkpoints/nemotron4b/sae_final.pt \
  --serving-state-root artifacts/serving/nemotron4b_reli \
  --output-dir artifacts/evaluations/vidore_v1_nemotron4b_reli \
  --device cuda:0
```

The first run exports a role-`reli` serving artifact containing the sparse
query encoder and decoder tensors. Once it exists, `--checkpoint` can be
omitted.

## Stored-Dense control

```bash
reli evaluate \
  --config configs/evaluation/vidore_v1_nemotron4b_stored_dense.yaml \
  --embedding-root artifacts/evaluation_embeddings \
  --index-root artifacts/indices \
  --checkpoint artifacts/checkpoints/nemotron4b/sae_final.pt \
  --serving-state-root artifacts/serving/nemotron4b_access \
  --dense-store-root artifacts/dense_stores \
  --output-dir artifacts/evaluations/vidore_v1_nemotron4b_stored_dense \
  --device cuda:0
```

The role-`access` serving artifact contains only the SAE encoder state.
The evaluator builds missing normalized FP16 dense stores under
`--dense-store-root` and memory maps them during reranking.

## Uncompressed baseline

```bash
reli evaluate \
  --config configs/evaluation/vidore_v1_nemotron4b_uncompressed.yaml \
  --embedding-root artifacts/evaluation_embeddings \
  --dense-store-root artifacts/dense_stores \
  --output-dir artifacts/evaluations/vidore_v1_nemotron4b_uncompressed \
  --device cuda:0
```

The uncompressed system scans the memory-mapped dense corpus in page batches.

## Candidate budgets and decoder backends

The ViDoRe profiles use \(M=100\). The full MIRACL-VISION English profile uses
\(M=1500\). Both use a query feature budget of 70 and return Top-5 results.

ReLI reconstructs a bounded number of candidate tokens at a time. The PyTorch
backend performs portable gather-and-sum decoding. The Triton backend fuses
coordinate lookup and weighted decoder-atom accumulation on supported CUDA
systems. Both feed the same streaming MaxSim reranker.

## Quality

Quality is nDCG@5 on a 0--100 scale. It is evaluated on every query in the
embedding artifact. ViDoRe first averages queries within each dataset and then
gives every dataset equal weight in the suite mean. MIRACL-VISION uses all 447
English evaluation queries.

## Serialized storage

Storage counts the complete serialized, method-specific serving footprint for
each corpus:

- ReLI: sparse index, packed recovery codes, and role-`reli` SAE state;
- Stored-Dense: sparse index, dense page store, and role-`access` SAE state;
- Uncompressed: dense page store.

The frozen VDR model, query embeddings, qrels, and evaluation outputs are
shared or non-corpus inputs and are excluded. The storage table records
component-level and total serialized bytes; dense payloads also report their
logical FP16 size.

## Warm-serving latency

Latency measures batch-one retrieval from a prepared, normalized dense query
token matrix to host-side Top-5 page IDs and scores.

Included:

- query transfer required by the serving path;
- sparse query encoding and candidate search;
- candidate-code gathering, transfer, reconstruction, and MaxSim for ReLI;
- dense page access, transfer, and MaxSim for dense serving paths;
- naturally occurring memory-mapped page faults;
- final Top-5 materialization on the host.

Excluded:

- VDR query encoding;
- artifact loading, index construction, dense-store construction, and minimal
  SAE export;
- one-time initialization and warm-up;
- qrels loading, metric computation, and result serialization.

ViDoRe selects at most 100 fixed queries per dataset and uses all queries when
a dataset is smaller. MIRACL-VISION uses a fixed 100-query set. Each system
warms up with at most 50 disjoint queries, runs three deterministic repeat
orders, averages query latency within each dataset and repeat, gives ViDoRe
datasets equal weight, and reports the median repeat.

## Outputs and resume

Every completed result artifact includes JSON and CSV tables for:

- `per_query`
- `per_dataset`
- `per_repeat`
- `aggregate`
- `storage`

`resolved_config.json`, `sample_manifest.json`, and `run_manifest.json` bind
the tables to input artifact hashes and the fixed latency sample. `_SUCCESS`
marks an atomic completion. `--resume` returns an existing complete result or
continues a compatible incomplete run; a scientific or input identity change
is rejected.
