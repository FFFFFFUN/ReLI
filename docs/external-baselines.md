# External Baselines

This repository implements ReLI, the uncompressed dense baseline, and the
Stored-Dense representation-role control. It does not repackage third-party
baseline implementations.

## PLAID

The paper's PLAID 1-bit evaluation used FastPlaid version `1.4.7.2110`.
FastPlaid owns its index construction, loading, and CUDA search path. Install
and run that version according to its upstream documentation, using the same
precomputed backbone embeddings and evaluation queries as the corresponding
ReLI profile.

## H-Pool

The hierarchical token-pooling baseline used `colpali-engine==0.3.13`, with
pooling factor \(p=4\). This is the same ColPali-engine version pinned by the
ReLI `colqwen` optional dependency.

## SSR-Tok

SSR-Tok used an adaptation of the official sparse-retrieval implementation to
the VDR token interface. The adaptation kept the reported SSR hyperparameters
and used the same training corpus as ReLI. Its implementation is not copied
into this package.

## Comparison boundary

External systems should receive the same evaluation embedding artifacts and
query sample identity. The paper reports each method under its natural
warm-serving path:

- one-time index construction and loading occur before timing;
- query serving begins from precomputed dense query-token embeddings;
- host-side Top-5 materialization completes the timed path;
- quality uses all benchmark queries;
- latency uses the fixed sample and three-repeat aggregation described in
  [Retrieval and Evaluation](retrieval-and-evaluation.md).

Storage should include every method-specific serialized corpus artifact and
exclude the shared frozen VDR backbone, query embeddings, qrels, and output
tables.
