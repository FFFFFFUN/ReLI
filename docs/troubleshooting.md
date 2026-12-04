# Troubleshooting

## Pinning a formal run

The example extraction profiles use public repositories at revision `main`.
For an archived run, replace each revision with an immutable Hugging Face
commit:

```bash
grep -R "revision: main" configs/extraction
```

## A backbone adapter cannot be imported

Install the matching optional dependency:

```bash
python -m pip install -e ".[data,colqwen]"
python -m pip install -e ".[data,argus]"
python -m pip install -e ".[data,nemotron]"
```

## FlashAttention 2 is unavailable

The example extraction profiles already use:

```yaml
backbone:
  attention_impl: sdpa
```

Install a FlashAttention build compatible with the local CUDA and PyTorch
versions before selecting `flash_attention_2`.
Do not switch attention implementations inside a partially completed
extraction artifact.

## Triton reconstruction fails

An explicit Triton profile requires Linux, an importable Triton package, a
CUDA-resident FP16 decoder, and a recovery budget in `8`, `16`, `32`, `64`,
or `128`. Install the optional extra:

```bash
python -m pip install -e ".[triton]"
```

Use `reconstruction_backend: torch` for the portable path. Keep the backend
fixed when comparing latency.

## The evaluator asks for a checkpoint

ReLI and Stored-Dense use minimal SAE serving artifacts. The checkpoint is
needed once to create a missing serving artifact:

```text
ReLI          -> role reli
Stored-Dense  -> role access
```

After successful export, reuse the same `--serving-state-root` and omit
`--checkpoint`. A role mismatch is rejected.

## An index or serving artifact is rejected

Artifacts are bound to the source embeddings, backbone, checkpoint, budgets,
and page order. Rebuild the downstream artifact when any upstream identity
changes. Do not copy a sparse index or serving state between backbones or
between checkpoints.

## Evaluation cannot find a dataset

Every `artifact_subdir` in the evaluation YAML is resolved beneath each
runtime root. For example:

```text
--embedding-root artifacts/evaluation_embeddings
artifact_subdir vidore_v1/arxivqa_test_subsampled
resolved artifact artifacts/evaluation_embeddings/vidore_v1/arxivqa_test_subsampled
```

Use the same relative layout under the index and dense-store roots.

## MIRACL-VISION extraction reports missing files

`--data-dir` must contain the English Parquet export:

```text
corpus.parquet
images.parquet
queries.parquet
qrels.parquet
```

The reader checks page/image identity and qrel references before extraction.

## Resume is rejected

`--resume` is identity preserving. A completed or partial artifact can resume
only with the same resolved configuration and upstream artifacts. Choose a new
output directory after changing revisions, budgets, source data, checkpoint,
backend, or latency sample.

## CUDA memory is insufficient

Reduce runtime batching fields without changing scientific budgets:

- extraction `page_batch_size` or `query_batch_size`;
- evaluation `page_batch_size`;
- `reconstruction_chunk_tokens`.

The MIRACL-VISION dense and recovery stores are memory mapped, so reducing
page and token batches bounds GPU working memory without loading the full
corpus onto the device.
