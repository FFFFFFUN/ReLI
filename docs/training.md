# Training

ReLI trains one Top-\(K\) sparse autoencoder (SAE) for each frozen VDR
backbone. Training has two artifact-producing commands: retrieval-evidence
construction and SAE optimization.

## Build retrieval evidence

Evidence is computed from the original dense embeddings of positive
query-page pairs:

```bash
reli build-evidence \
  --config configs/training/build_evidence.yaml \
  --embedding-dir artifacts/training_embeddings/nemotron4b \
  --output-dir artifacts/evidence/nemotron4b \
  --device cuda:0
```

The default hybrid evidence combines:

- the page token selected by each query token in dense MaxSim;
- page tokens with the strongest positive response to any query token.

Scores are reduced within each query-page pair and then across pairs. The
artifact stores one nonnegative token weight aligned with every training page
token. It is bound to the training-embedding identity and records all evidence
parameters and counts.

## Train the SAE

```bash
reli train \
  --config configs/training/nemotron4b.yaml \
  --embedding-dir artifacts/training_embeddings/nemotron4b \
  --evidence-dir artifacts/evidence/nemotron4b \
  --output-dir artifacts/checkpoints/nemotron4b \
  --device cuda:0
```

The trainer first verifies that embeddings, evidence, backbone dimension, and
sampling plan agree. It L2-normalizes page-token embeddings, follows the
deterministic training order, and writes per-epoch metrics and checkpoints.
The final checkpoint is `sae_final.pt`.

## Recovery-oriented objective

The SAE produces one ranked latent activation list. Every reconstruction term
decodes a prefix of that same ranking.

### Boundary adaptation

The current budget \(K_t\) decreases linearly from `start_budget` to
`end_budget` over `anneal_fraction` of optimizer steps. A wider companion
budget remains active when its clipped value exceeds \(K_t\), weighted by
`companion_weight`.

The paper profiles use:

| Backbone | Dictionary | Start \(K\) | End \(K\) | Selected recovery \(K_r\) |
|---|---:|---:|---:|---:|
| ColQwen2.5 | 16,384 | 32 | 8 | 16 |
| Argus-9B | 16,384 | 64 | 16 | 32 |
| Nemotron-4B | 16,384 | 128 | 16 | 32 |
| Nemotron-8B | 16,384 | 128 | 16 | 32 |

### Fixed-budget and evidence-guided terms

The fixed budgets are 8, 16, and 32. Ordinary and evidence-weighted
reconstruction terms use their configured weights. Evidence-guided
reconstruction weights each token's error by the precomputed retrieval
evidence. A dead-latent auxiliary term asks inactive features to reconstruct
the detached residual.

The complete objective and its coefficients are implemented in
[`src/reli/training/objective.py`](../src/reli/training/objective.py). The
committed YAML files are the authoritative paper profiles.

## Optimizer and reproducibility

All four profiles use AdamW, learning rate \(3\times10^{-4}\), batch size
4,096, five epochs, 1,000 warm-up steps, gradient clipping at 1.0, and seed 42.
Training state is saved in `sae_latest.pt` after every epoch, allowing
`--resume` to continue an identity-compatible run.

The final checkpoint contains the model configuration, model weights, epoch,
global step, resolved scientific configuration, and sampling-plan identity.
Index bundles and minimal serving artifacts are later bound to its SHA-256
digest.
