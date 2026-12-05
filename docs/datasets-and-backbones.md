# Datasets and Backbones

## Evaluation benchmarks

ReLI evaluates the public ViDoRe suites and the English subset of
MIRACL-VISION.

ViDoRe V1 contains these ten datasets:

1. `arxivqa_test_subsampled`
2. `docvqa_test_subsampled`
3. `infovqa_test_subsampled`
4. `shiftproject_test`
5. `syntheticDocQA_artificial_intelligence_test`
6. `syntheticDocQA_energy_test`
7. `syntheticDocQA_government_reports_test`
8. `syntheticDocQA_healthcare_industry_test`
9. `tabfquad_test_subsampled`
10. `tatdqa_test`

ViDoRe V2 contains:

1. `biomedical_lectures_v2`
2. `economics_reports_v2`
3. `esg_reports_human_labeled_v2`
4. `esg_reports_v2`

Each ViDoRe dataset is read in BEIR form from the `corpus`, `queries`, and
`qrels` configurations. The MIRACL-VISION reader consumes the English Parquet
export with four files:

```text
corpus.parquet
images.parquet
queries.parquet
qrels.parquet
```

MIRACL-VISION page images are decoded by row group, so the full image table
does not need to be materialized in memory.

## Training mixture

The public training registry defines 16 logical sources drawn from four public
datasets:

| Family | Public dataset |
|---|---|
| ColPali | `vidore/colpali_train_set` |
| VisRAG in-domain | `openbmb/VisRAG-Ret-Train-In-domain-data` |
| VisRAG synthetic | `openbmb/VisRAG-Ret-Train-Synthetic-data` |
| multilingual VDR | `llamaindex/vdr-multilingual-train` |

The ColPali and VisRAG datasets provide multiple registered source views. The
training configuration samples a fixed page quota from each view, keeps at
most three queries per target page, namespaces page and query identifiers, and
records the source revision, fingerprint, and sampling-plan hash in the
embedding artifact. Sampling uses seed 42 in the paper profiles.

The exact source names and quotas are defined in
[`src/reli/data/training_sources.py`](../src/reli/data/training_sources.py).

## Supported backbones

| Key | Public model | Dimension |
|---|---|---:|
| `colqwen25` | `vidore/colqwen2.5-v0.2` | 128 |
| `argus9b` | `DataScience-UIBK/Argus-Colqwen3.5-9b-v0-bf16` | 1,024 |
| `nemotron4b` | `nvidia/nemotron-colembed-vl-4b-v2` | 2,560 |
| `nemotron8b` | `nvidia/nemotron-colembed-vl-8b-v2` | 4,096 |

The adapters leave the VDR backbone frozen. They return raw CPU BF16 page and
query token embeddings; shared downstream code performs L2 normalization
before SAE encoding or MaxSim.

## Pinned revisions

Extraction YAML requires an explicit model revision and dataset revision. The
committed profiles pin the public commits used for the paper experiments. The
artifact records both the requested revision and the resolved model commit
reported by the loaded backbone.

| Input | Hugging Face ID | Revision |
|---|---|---|
| ColQwen2.5 | `vidore/colqwen2.5-v0.2` | `6f6fcdfd1a114dfe365f529701b33d66b9349014` |
| Argus-9B | `DataScience-UIBK/Argus-Colqwen3.5-9b-v0-bf16` | `a9f6f9785a4d64d8bcadb40031d54cd9208a2d77` |
| Nemotron-4B | `nvidia/nemotron-colembed-vl-4b-v2` | `0ed152d91f8ad4c5d48296b51c220f686641a398` |
| Nemotron-8B | `nvidia/nemotron-colembed-vl-8b-v2` | `34b640612f311ed05a6c7c62c6564847ed555f5f` |
| ColPali training set | `vidore/colpali_train_set` | `e13d3594064836f7fd69fad7e3d2b51065b335c7` |
| VisRAG in-domain | `openbmb/VisRAG-Ret-Train-In-domain-data` | `9c2ecd955e15151b57c6e4ae7a7bb13dc5ad09d2` |
| VisRAG synthetic | `openbmb/VisRAG-Ret-Train-Synthetic-data` | `507d2c6ddeb7bd6f940f7fbb0cd963ebb8e8a19d` |
| multilingual VDR | `llamaindex/vdr-multilingual-train` | `6b92b5cae23d44509f1e05d7062befe5ec77f7c9` |
| MIRACL-VISION | `nvidia/miracl-vision` (`en`) | `309e1696433408fbd555959cf1da968f3814f8b6` |

ViDoRe V1 is loaded from the BEIR-format repositories
`vidore/<dataset>_beir` (for example `vidore/arxivqa_test_subsampled_beir`);
ViDoRe V2 uses `vidore/<dataset>` directly. The per-dataset revisions are
listed in [`scripts/prepare_vidore.py`](../scripts/prepare_vidore.py).

For a local mirror, `--data-dir` has two forms:

- ViDoRe: a directory containing `corpus`, `queries`, and `qrels` Hugging Face
  datasets, or a root that mirrors the public dataset ID.
- training data: a root that mirrors each public dataset ID.

MIRACL-VISION always receives `--data-dir` pointing to the English Parquet
export. No local path is stored in a portable artifact.

## Custom datasets

An evaluation dataset implements `RetrievalDataset` and yields stable
`PageRecord`, `QueryRecord`, and `RelevanceJudgment` streams. Its
`DatasetIdentity` must include a public revision or a content fingerprint.
See [`examples/custom_dataset.py`](../examples/custom_dataset.py) for a local
JSON implementation.
