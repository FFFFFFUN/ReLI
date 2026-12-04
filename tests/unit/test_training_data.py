from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from reli.data.artifacts import (
    EmbeddingManifest,
    EmbeddingShardWriter,
    begin_artifact,
    commit_artifact,
)
from reli.data.readers import ShardedEmbeddingReader
from reli.training.data import TrainingTokenStream, estimate_pre_bias
from reli.training.evidence import EvidenceConfig, build_evidence_artifact
from reli.training.sampling import EvidenceSamplingConfig


def _training_artifact(root: Path) -> None:
    manifest = EmbeddingManifest.create(
        artifact_type="training",
        dataset={
            "kind": "training",
            "id": "example/mixture",
            "split": "train",
            "revision": "dataset-revision",
        },
        backbone={
            "key": "example",
            "model_id": "example/model",
            "revision": "model-revision",
            "embed_dim": 3,
            "dtype": "bfloat16",
            "normalized": False,
            "page_token_mode": "all_valid",
        },
        selection={
            "sampling_plan_hash": "0" * 64,
            "source_names": ["alpha", "beta"],
        },
        counts={
            "pages": 4,
            "queries": 2,
            "qrels": 2,
            "page_tokens": 12,
            "query_tokens": 4,
        },
    )
    begin_artifact(root, semantic_config_hash=manifest.semantic_config_hash)
    pages = (
        ("alpha:page:0", [[2, 0, 0], [1, 1, 0], [0, 2, 0]]),
        ("alpha:page:1", [[0, 1, 1], [0, 0, 2], [2, 1, 0]]),
        ("beta:page:0", [[0, 0, 1], [1, 0, 1], [1, 2, 0]]),
        ("beta:page:1", [[1, 1, 1], [2, 0, 1], [0, 1, 2]]),
    )
    with EmbeddingShardWriter(
        root,
        kind="page",
        embed_dim=3,
        tokens_per_shard=5,
    ) as page_writer:
        for page_id, values in pages:
            page_writer.add(
                page_id,
                torch.tensor(values, dtype=torch.bfloat16),
                visual_mask=torch.ones(3, dtype=torch.bool),
            )
    with EmbeddingShardWriter(
        root,
        kind="query",
        embed_dim=3,
        tokens_per_shard=8,
    ) as query_writer:
        query_writer.add(
            "alpha:query:0",
            torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=torch.bfloat16),
        )
        query_writer.add(
            "beta:query:0",
            torch.tensor([[0, 0, 1], [1, 1, 0]], dtype=torch.bfloat16),
        )
    commit_artifact(
        root,
        manifest=manifest,
        page_index=page_writer.entries,
        query_index=query_writer.entries,
        qrels={
            "alpha:query:0": {"alpha:page:0": 1},
            "beta:query:0": {"beta:page:0": 1},
        },
    )


class TrainingTokenStreamTests(unittest.TestCase):
    def test_deterministic_aligned_batches_and_prebias(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embeddings = root / "embeddings"
            evidence = root / "evidence"
            _training_artifact(embeddings)
            build_evidence_artifact(
                embeddings,
                evidence,
                config=EvidenceConfig(output_dtype="float32"),
            )
            settings = EvidenceSamplingConfig(
                target_fraction=0.25,
                seed=42,
                normalize_embeddings=True,
            )
            with TrainingTokenStream(
                embeddings,
                evidence_dir=evidence,
                epochs=2,
                batch_size=5,
                sampling=settings,
            ) as first:
                first_epoch = list(first.iter_epoch(1))
                self.assertEqual(
                    [batch.embeddings.shape[0] for batch in first_epoch],
                    [5, 5, 2],
                )
                self.assertEqual(
                    [batch.global_step for batch in first_epoch],
                    [1, 2, 3],
                )
                self.assertTrue(
                    all(batch.evidence_weights is not None for batch in first_epoch)
                )
                self.assertTrue(
                    all(
                        torch.allclose(
                            batch.embeddings.norm(dim=-1),
                            torch.ones(batch.embeddings.shape[0]),
                            atol=1e-6,
                        )
                        for batch in first_epoch
                    )
                )
                identity = first.plan.identity
                first_values = torch.cat(
                    [batch.embeddings for batch in first_epoch]
                )
                first_weights = torch.cat(
                    [
                        batch.evidence_weights
                        for batch in first_epoch
                        if batch.evidence_weights is not None
                    ]
                )

            with TrainingTokenStream(
                embeddings,
                evidence_dir=evidence,
                epochs=2,
                batch_size=5,
                sampling=settings,
            ) as second:
                second_epoch = list(second.iter_epoch(1))
                self.assertEqual(second.plan.identity, identity)
                torch.testing.assert_close(
                    torch.cat([batch.embeddings for batch in second_epoch]),
                    first_values,
                )
                torch.testing.assert_close(
                    torch.cat(
                        [
                            batch.evidence_weights
                            for batch in second_epoch
                            if batch.evidence_weights is not None
                        ]
                    ),
                    first_weights,
                )

            with ShardedEmbeddingReader(embeddings) as reader:
                pre_bias = estimate_pre_bias(
                    reader,
                    max_shards_per_source=2,
                    normalize_embeddings=True,
                )
            self.assertEqual(pre_bias.shape, (3,))
            self.assertTrue(bool(torch.isfinite(pre_bias).all()))

    def test_evidence_sampling_requires_evidence_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _training_artifact(root)
            with self.assertRaisesRegex(ValueError, "requires an evidence"):
                TrainingTokenStream(
                    root,
                    evidence_dir=None,
                    epochs=1,
                    batch_size=4,
                    sampling=EvidenceSamplingConfig(target_fraction=0.1),
                )


if __name__ == "__main__":
    unittest.main()
