# Examples

The examples use public ReLI interfaces and local artifacts. They do not
download datasets or model weights.

## Minimal retrieval

[`minimal_retrieval.py`](minimal_retrieval.py) loads an identity-bound ReLI
index bundle and minimal `reli` SAE serving artifact, reads one query-token
matrix from NumPy, and prints the final ranking:

```bash
python examples/minimal_retrieval.py \
  --bundle artifacts/indices/vidore_v1/arxivqa_test_subsampled \
  --serving-state artifacts/serving/colqwen25_reli \
  --query query_tokens.npy \
  --access-budget 8 \
  --recovery-budget 16
```

The query array must have shape `[query_tokens, embedding_dimension]`. The
retriever applies the shared query preparation before sparse candidate access
and final MaxSim.

## Custom local dataset

[`custom_dataset.py`](custom_dataset.py) implements the
`reli.data.RetrievalDataset` interface over a local JSON manifest. Running the
file validates the records and reports their counts:

```bash
python examples/custom_dataset.py dataset.json
```

The JSON structure is:

```json
{
  "pages": [{"id": "p1", "image": "pages/p1.png"}],
  "queries": [{"id": "q1", "text": "example query"}],
  "qrels": [{"query_id": "q1", "page_id": "p1", "relevance": 1}]
}
```

Pass the resulting dataset instance, a loaded frozen-backbone adapter, and
`ExtractionOptions` to `extract_evaluation_embeddings`; the required public
objects are listed in [Python API](../docs/python-api.md).
