# Preprocessing

Embedding extraction is the only step that loads a VDR backbone. Training,
indexing, and evaluation consume portable embedding artifacts.

## Evaluation embeddings

Choose a backbone extraction profile and run one dataset per output
directory:

```bash
reli extract-embeddings \
  --config configs/extraction/vidore_nemotron4b.yaml \
  --output-dir artifacts/evaluation_embeddings/vidore_v1/arxivqa_test_subsampled \
  --cache-dir cache/huggingface
```

The output path must match an `artifact_subdir` in the evaluation profile. To
process a whole suite, run
[`scripts/prepare_vidore.py`](../scripts/prepare_vidore.py); it writes one
pinned profile per dataset and, given `--checkpoint`, also builds each index:

```bash
python scripts/prepare_vidore.py --backbone nemotron4b --suite vidore_v1 \
  --checkpoint artifacts/checkpoints/nemotron4b/sae_final.pt --device cuda:0
```

For the MIRACL-VISION English export:

```bash
reli extract-embeddings \
  --config configs/extraction/miracl_vision_en_nemotron4b.yaml \
  --data-dir data/miracl_vision_en \
  --output-dir artifacts/evaluation_embeddings/miracl_vision_en/english
```

## Training embeddings

The training profile loads all 16 registered source views, applies the
deterministic source-specific sampling plan, and writes one unified artifact:

```bash
reli extract-embeddings \
  --config configs/extraction/training_mixture_nemotron4b.yaml \
  --output-dir artifacts/training_embeddings/nemotron4b \
  --cache-dir cache/huggingface
```

The source registry checks every page quota. Invalid rows follow the configured
`invalid_row_policy`; the paper profiles skip them while requiring the sampled
plan to reach each quota.

## Embedding contract

Backbone adapters emit:

- raw BF16 page-token embeddings on CPU;
- a token-aligned visual mask for every page;
- raw BF16 query-token embeddings on CPU;
- stable page and query identifiers;
- graded qrels for evaluation artifacts.

Embeddings are intentionally stored before L2 normalization. Training,
indexing, and retrieval share the same normalization code, which avoids
backbone-specific preprocessing differences between later stages.

`page_token_mode` controls which page tokens enter the artifact:

- `all_valid` keeps all non-padding tokens and is used by the paper profiles;
- `visual_only` keeps tokens marked as visual by a compatible adapter.

## Artifact layout and identity

An embedding artifact includes sharded page and query tensors, page and query
indices, qrels, `manifest.json`, `status.json`, and `_SUCCESS`. The manifest
records:

- dataset identity or training-source identities;
- backbone key, model ID, resolved revision, dimension, dtype, and token mode;
- extraction batch and shard settings;
- item and token counts;
- SHA-256-based semantic identity.

Consumers validate the file manifest and semantic identity before reading
tensors. `--resume` continues only when the existing shards are an exact
prefix of the configured dataset order.

## Dense serving stores

The evaluator creates normalized FP16 dense page stores from evaluation
embeddings when the uncompressed or Stored-Dense systems require them. These
stores are memory mapped and bound to the source embedding identity. They are
serving artifacts, not a second embedding extraction.
