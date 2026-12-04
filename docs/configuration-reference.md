# Configuration Reference

All configuration loaders are strict. A schema mismatch, unknown key, invalid
range, unregistered backbone, or inconsistent budget stops before artifact
construction.

## Extraction: `reli.extract.v1`

Top-level fields:

| Field | Meaning |
|---|---|
| `artifact_type` | `training` or `evaluation` |
| `dataset` | training mixture or one evaluation dataset |
| `backbone` | frozen model identity and token extraction policy |
| `extraction` | batching and shard size |

For evaluation data, `dataset.kind` is `vidore` or `miracl_vision`;
`id`, `split`, and `revision` are required. MIRACL-VISION supports only the
English split.

For training data:

| Field | Meaning |
|---|---|
| `sources` | registered logical source names |
| `revisions` | pinned public revisions keyed by source or dataset ID |
| `seed` | sampling seed |
| `max_queries_per_target_page` | cap on queries attached to a sampled page |
| `invalid_row_policy` | `skip` or `error` |

Backbone fields:

| Field | Values |
|---|---|
| `key` | `colqwen25`, `argus9b`, `nemotron4b`, `nemotron8b` |
| `model_id` | optional override of the registered public model |
| `revision` | immutable model revision |
| `page_token_mode` | `all_valid` or `visual_only` |
| `attention_impl` | `flash_attention_2`, `sdpa`, or `eager` |
| `max_num_visual_tokens` | positive adapter limit |

`page_batch_size`, `query_batch_size`, and `tokens_per_shard` must be positive.

## Evidence: `reli.build-evidence.v1`

An empty `evidence: {}` selects the complete `EvidenceConfig` defaults. Common
overrides include:

| Field | Default | Meaning |
|---|---:|---|
| `method` | `hybrid` | `argmax`, `document_max`, or both |
| `normalize_embeddings` | `true` | L2-normalize before evidence scoring |
| `max_pairs_per_source` | 500 | deterministic positive-pair cap |
| `score_floor` | 0 | discard scores at or below the floor |
| `beta` | 2 | evidence contrast scale |
| `max_weight` | 8 | maximum token weight |
| `document_max_tokens` | 64 | minimum response-token cap component |
| `document_max_fraction` | 0.02 | page-length cap component |
| `output_dtype` | `float16` | stored evidence dtype |

The resolved defaults are written into the evidence manifest.

## SAE training: `reli.train.v1`

| Section | Key fields |
|---|---|
| root | `backbone`, `selected_recovery_budget` |
| `sae` | `dictionary_size`, `maximum_recovery_budget`, `dead_threshold_steps` |
| `boundary_adaptation` | start/end budget, anneal fraction, companion multiplier and weight |
| `fixed_reconstruction` | ordered budgets, per-budget weights, coefficient |
| `evidence_guided_reconstruction` | current/fixed coefficients, sampling fraction and threshold |
| `optimization` | AdamW parameters, batch size, epochs, warm-up, clipping, auxiliary coefficient, seed |

The boundary start must equal the maximum recovery budget. Fixed budgets must
fit inside that maximum, and `selected_recovery_budget` must be one of the
fixed budgets.

## Indexing: `reli.build-index.v1`

| Field | Paper profile |
|---|---|
| `backbone` | registered backbone key |
| `access_budget` | 8 |
| `recovery_budget` | 16 for ColQwen2.5, 32 otherwise |
| `page_feature_budget` | 1,500 |
| `aggregation.pooling` | `sum_log1p` |
| `bm25.k1` | 1.5 |
| `bm25.b` | 0.75 |
| `recovery_store.index_dtype` | `int16` |
| `recovery_store.value_dtype` | `float16` |

These fields become part of the index-bundle semantic identity.

## Evaluation: `reli.evaluate.v1`

| Section | Meaning |
|---|---|
| `system` | `reli`, `stored_dense`, or `uncompressed` |
| `backbone` | registered backbone key |
| `suite` | `vidore_v1`, `vidore_v2`, or `miracl_vision_en` |
| `datasets` | names and artifact subdirectories relative to runtime roots |
| `index` | expected index identity for ReLI and Stored-Dense |
| `retrieval` | candidate, feature, batching, decoder, and ranking controls |
| `latency` | sample size, warm-up size, selection seed, and exactly three repeat seeds |

`index` is required for ReLI and Stored-Dense and forbidden for the
uncompressed system. The evaluator checks every expected access budget,
recovery budget, page feature budget, pooling rule, and BM25 parameter against
each loaded bundle.

Retrieval fields:

| Field | Meaning |
|---|---|
| `candidate_budget` | sparse shortlist size \(M\) |
| `query_feature_budget` | maximum query features after IDF pruning |
| `page_batch_size` | pages per dense scan or reranking batch |
| `reconstruction_chunk_tokens` | maximum token codes decoded per chunk |
| `reconstruction_backend` | `torch` or `triton`; Triton supports recovery budgets 8, 16, 32, 64, and 128 |
| `rank_limit` | number of host-side results; paper profiles use 5 |

Latency fields:

| Field | Meaning |
|---|---|
| `query_limit` | maximum measured queries per dataset |
| `warmup_limit` | maximum disjoint warm-up queries |
| `selection_seed` | deterministic sample identity |
| `repeat_seeds` | three deterministic query orders |

## Runtime-only arguments

Paths and devices never enter YAML:

- `--embedding-dir` and `--embedding-root`
- `--evidence-dir`
- `--index-root`
- `--checkpoint`
- `--serving-state-root`
- `--dense-store-root`
- `--data-dir` and `--cache-dir`
- `--output-dir`
- `--device`
- `--resume`

Run `reli <command> --help` to see which runtime inputs apply to one command.
