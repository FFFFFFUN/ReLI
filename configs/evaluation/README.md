# Evaluation Profiles

Each YAML file evaluates one system on one backbone and one benchmark suite:

```text
<suite>_<backbone>_<system>.yaml
```

This isolation prevents the loaded state of one system from changing another
system's warm-serving measurement.

## Coverage

- ViDoRe V1: 10 datasets, four backbones, three systems.
- ViDoRe V2: 4 datasets, four backbones, three systems.
- MIRACL-VISION English: Nemotron-4B, three systems.

The systems are `reli`, `stored_dense`, and `uncompressed`. ViDoRe uses a
candidate budget of \(M=100\); MIRACL-VISION uses \(M=1500\). Every profile
returns host-side Top-5 results. ColQwen2.5 uses the portable PyTorch
reconstruction backend, while the Argus and Nemotron paper profiles select the
Triton backend.

## Runtime inputs

Dataset `artifact_subdir` values are relative to `--embedding-root`. For ReLI
and Stored-Dense, the same relative paths are resolved under `--index-root`.
Dense stores are resolved under `--dense-store-root` for Stored-Dense and the
uncompressed baseline.

| System | Required runtime roots | SAE serving role |
|---|---|---|
| `reli` | embeddings, index, serving state | `reli` |
| `stored_dense` | embeddings, index, serving state, dense store | `access` |
| `uncompressed` | embeddings, dense store | none |

`--checkpoint` is required only when the evaluator must create a missing
minimal SAE serving artifact. A completed serving artifact is bound to the
checkpoint and index identities and can be loaded without the training
checkpoint.

## Outputs

The evaluator writes JSON and CSV views for per-query, per-dataset,
per-repeat, aggregate, and storage records. It also records the resolved
configuration, deterministic latency sample, input artifact identities, and a
completion marker. `--resume` accepts only the same configuration and inputs.

Quality uses all evaluation queries. Latency uses at most 100 fixed queries
per ViDoRe dataset or the fixed 100-query MIRACL-VISION set, after up to 50
warm-up queries, and reports the median of three repeats. See
[Retrieval and Evaluation](../../docs/retrieval-and-evaluation.md) for the
complete metric and timing boundary.
