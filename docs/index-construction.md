# Index Construction

`reli build-index` converts one evaluation embedding artifact and one trained
SAE checkpoint into the two corpus-side structures used by ReLI:

1. a page-level sparse inverted index for candidate access;
2. packed token-level recovery codes for shortlisted-page reconstruction.

```bash
reli build-index \
  --config configs/indexing/nemotron4b.yaml \
  --embedding-dir artifacts/evaluation_embeddings/vidore_v1/arxivqa_test_subsampled \
  --checkpoint artifacts/checkpoints/nemotron4b/sae_final.pt \
  --output-dir artifacts/indices/vidore_v1/arxivqa_test_subsampled \
  --device cuda:0
```

Build one bundle for every evaluation dataset.

## Shared ranked codes

Each L2-normalized page token is encoded once at the larger of the access and
recovery budgets. The access code takes the first \(K_a\) entries and the
recovery code takes the first \(K_r\) entries from the same ranked activation
list.

The paper profiles use \(K_a=8\), \(K_r=16\) for ColQwen2.5, and \(K_r=32\)
for the other three backbones.

## Sparse access index

Token-level access codes are pooled into a page vector using:

\[
w_{p,f}=\sum_t \log(1+z_{p,t,f}).
\]

Only positive activations contribute. The page vector keeps the 1,500
strongest pooled features with deterministic tie-breaking. The resulting
document-feature matrix is stored as a portable CSR index with BM25
\(k_1=1.5\) and \(b=0.75\).

At query time, the same pooling is applied to query-token codes. Query features
are ranked by pooled weight times IDF, features without postings are removed,
and the strongest 70 features enter exact sparse retrieval.

## Recovery-code store

For every page token, the bundle stores:

- active latent coordinates as `int16`;
- activation values as `float16`;
- offsets that preserve page and token boundaries.

Dense page-token reconstructions are not stored. ReLI gathers recovery codes
only for the sparse shortlist and decodes them on demand.

## Bundle identity

An index bundle contains:

```text
manifest.json
resolved_config.json
status.json
_SUCCESS
sparse_index/
recovery_codes/
```

Its semantic identity covers the source embedding hash, checkpoint SHA-256,
access and recovery budgets, page feature budget, pooling rule, BM25
parameters, and recovery dtypes. Loaders validate component checksums, page
order, dimensions, and checkpoint identity.

Stored-Dense loads only `sparse_index/` from this bundle. ReLI loads both
components.
