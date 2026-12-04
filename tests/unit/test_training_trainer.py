from __future__ import annotations

import json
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
from reli.sae import load_sae_checkpoint
from reli.training.config import (
    BoundaryAdaptationConfig,
    EvidenceTrainingConfig,
    FixedReconstructionConfig,
    OptimizationConfig,
    SAETrainingConfig,
    TrainConfig,
)
from reli.training.evidence import EvidenceConfig, build_evidence_artifact
from reli.training.trainer import train_sae


def _write_training_artifact(root: Path) -> None:
    manifest = EmbeddingManifest.create(
        artifact_type="training",
        dataset={
            "kind": "training",
            "id": "example/train",
            "split": "train",
            "revision": "dataset-revision",
        },
        backbone={
            "key": "fake",
            "model_id": "example/model",
            "revision": "model-revision",
            "embed_dim": 3,
            "dtype": "bfloat16",
            "normalized": False,
            "page_token_mode": "all_valid",
        },
        selection={"sampling_plan_hash": "a" * 64},
        counts={
            "pages": 2,
            "queries": 1,
            "qrels": 1,
            "page_tokens": 8,
            "query_tokens": 2,
        },
    )
    begin_artifact(root, semantic_config_hash=manifest.semantic_config_hash)
    with EmbeddingShardWriter(
        root,
        kind="page",
        embed_dim=3,
        tokens_per_shard=5,
    ) as pages:
        pages.add(
            "source:page:0",
            torch.tensor(
                [[2, 0, 0], [1, 1, 0], [0, 2, 0], [0, 1, 1]],
                dtype=torch.bfloat16,
            ),
            visual_mask=torch.ones(4, dtype=torch.bool),
        )
        pages.add(
            "source:page:1",
            torch.tensor(
                [[0, 0, 2], [1, 0, 1], [1, 1, 1], [2, 1, 0]],
                dtype=torch.bfloat16,
            ),
            visual_mask=torch.ones(4, dtype=torch.bool),
        )
    with EmbeddingShardWriter(
        root,
        kind="query",
        embed_dim=3,
        tokens_per_shard=8,
    ) as queries:
        queries.add(
            "source:query:0",
            torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=torch.bfloat16),
        )
    commit_artifact(
        root,
        manifest=manifest,
        page_index=pages.entries,
        query_index=queries.entries,
        qrels={"source:query:0": {"source:page:0": 1}},
    )


def _config() -> TrainConfig:
    return TrainConfig(
        schema="reli.train.v1",
        backbone="fake",
        selected_recovery_budget=2,
        sae=SAETrainingConfig(
            input_dim=3,
            dictionary_size=8,
            maximum_recovery_budget=4,
            dead_threshold_steps=4,
        ),
        boundary_adaptation=BoundaryAdaptationConfig(
            start_budget=4,
            end_budget=2,
            anneal_fraction=0.7,
            schedule="linear",
            companion_multiplier=2.0,
            companion_weight=0.125,
        ),
        fixed_reconstruction=FixedReconstructionConfig(
            budgets=(1, 2, 4),
            weights=(1.0, 0.75, 0.35),
            coefficient=1.0,
        ),
        evidence_guided_reconstruction=EvidenceTrainingConfig(
            current_coefficient=0.025,
            fixed_coefficient=0.05,
            sampling_fraction=0.25,
            sampling_threshold=1.0,
        ),
        optimization=OptimizationConfig(
            optimizer="adamw",
            learning_rate=3e-4,
            betas=(0.9, 0.999),
            weight_decay=0.0,
            batch_size=4,
            epochs=1,
            warmup_steps=1,
            gradient_clip_norm=1.0,
            auxiliary_loss_coefficient=0.03125,
            seed=42,
        ),
    )


class TrainingTrainerTests(unittest.TestCase):
    def test_end_to_end_cpu_training_and_complete_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embeddings = root / "embeddings"
            evidence = root / "evidence"
            output = root / "output"
            _write_training_artifact(embeddings)
            build_evidence_artifact(
                embeddings,
                evidence,
                config=EvidenceConfig(output_dtype="float32"),
            )
            result = train_sae(
                _config(),
                embedding_dir=embeddings,
                evidence_dir=evidence,
                output_dir=output,
                device="cpu",
            )
            self.assertEqual(result.status, "COMPLETE")
            self.assertEqual(result.epochs, 1)
            self.assertEqual(result.global_steps, 2)
            self.assertTrue((output / "sae_final.pt").is_file())
            self.assertTrue((output / "sae_latest.pt").is_file())
            checkpoint = load_sae_checkpoint(output / "sae_final.pt")
            self.assertEqual(checkpoint["model_config"]["top_k"], 2)
            resolved = json.loads(
                (output / "resolved_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                resolved["fixed_reconstruction"]["coefficient"],
                1.0,
            )
            resumed = train_sae(
                _config(),
                embedding_dir=embeddings,
                evidence_dir=evidence,
                output_dir=output,
                device="cpu",
                resume=True,
            )
            self.assertEqual(resumed, result)

    def test_refuses_backbone_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embeddings = root / "embeddings"
            evidence = root / "evidence"
            _write_training_artifact(embeddings)
            build_evidence_artifact(
                embeddings,
                evidence,
                config=EvidenceConfig(output_dtype="float32"),
            )
            config = _config()
            object.__setattr__(config, "backbone", "other")
            with self.assertRaisesRegex(ValueError, "backbone"):
                train_sae(
                    config,
                    embedding_dir=embeddings,
                    evidence_dir=evidence,
                    output_dir=root / "output",
                    device="cpu",
                )


if __name__ == "__main__":
    unittest.main()
