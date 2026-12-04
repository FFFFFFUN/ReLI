from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from reli.data.artifacts import (
    EMBEDDING_SCHEMA,
    EmbeddingManifest,
    EmbeddingShardWriter,
    ShardIndexEntry,
    begin_artifact,
    commit_artifact,
)
from reli.data.readers import ShardedEmbeddingReader


def _dataset_identity() -> dict[str, object]:
    return {
        "kind": "vidore",
        "id": "vidore/example",
        "split": "test",
        "revision": "0123456789abcdef",
    }


def _backbone_identity() -> dict[str, object]:
    return {
        "key": "example",
        "model_id": "example/model",
        "revision": "fedcba9876543210",
        "embed_dim": 4,
        "dtype": "bfloat16",
        "normalized": False,
        "page_token_mode": "all_valid",
    }


def _write_round_trip_artifact(
    root: Path,
    *,
    already_started: bool = False,
) -> EmbeddingManifest:
    manifest = EmbeddingManifest.create(
        artifact_type="evaluation",
        dataset=_dataset_identity(),
        backbone=_backbone_identity(),
        selection={"mode": "full"},
        counts={
            "pages": 2,
            "queries": 1,
            "qrels": 1,
            "page_tokens": 4,
            "query_tokens": 3,
        },
    )
    if not already_started:
        begin_artifact(root, semantic_config_hash=manifest.semantic_config_hash)
    with EmbeddingShardWriter(
        root,
        kind="page",
        embed_dim=4,
        tokens_per_shard=3,
    ) as page_writer:
        page_writer.add(
            "p0",
            torch.arange(8).reshape(2, 4).to(torch.bfloat16),
            visual_mask=torch.tensor([True, False]),
        )
        page_writer.add(
            "p1",
            torch.ones(2, 4, dtype=torch.bfloat16),
            visual_mask=torch.tensor([True, True]),
        )

    with EmbeddingShardWriter(
        root,
        kind="query",
        embed_dim=4,
        tokens_per_shard=8,
    ) as query_writer:
        query_writer.add("q0", torch.full((3, 4), 2, dtype=torch.bfloat16))

    commit_artifact(
        root,
        manifest=manifest,
        page_index=page_writer.entries,
        query_index=query_writer.entries,
        qrels={"q0": {"p1": 1}},
    )
    return manifest


class EmbeddingArtifactTest(unittest.TestCase):
    def test_sharded_round_trip_and_completion_gate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = EmbeddingManifest.create(
                artifact_type="evaluation",
                dataset=_dataset_identity(),
                backbone=_backbone_identity(),
                selection={"mode": "full"},
                counts={
                    "pages": 0,
                    "queries": 0,
                    "qrels": 0,
                    "page_tokens": 0,
                    "query_tokens": 0,
                },
            )
            begin_artifact(root, semantic_config_hash=manifest.semantic_config_hash)
            with self.assertRaises(FileNotFoundError):
                ShardedEmbeddingReader(root)

            _write_round_trip_artifact(root, already_started=True)
            with ShardedEmbeddingReader(root, shard_cache_size=1) as reader:
                page, mask = reader.load_page("p0")
                query = reader.load_query_at(0)
                self.assertEqual(page.shape, (2, 4))
                self.assertEqual(mask.tolist(), [True, False])
                self.assertEqual(query.shape, (3, 4))
                self.assertEqual(reader.qrels, {"q0": {"p1": 1}})

    def test_completed_resume_is_a_noop(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = _write_round_trip_artifact(root)
            self.assertTrue((root / "_SUCCESS").is_file())
            should_run = begin_artifact(
                root,
                semantic_config_hash=manifest.semantic_config_hash,
                resume=True,
            )
            self.assertFalse(should_run)
            with ShardedEmbeddingReader(root):
                pass

    def test_failed_resume_invalidates_stale_success(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = _write_round_trip_artifact(root)
            status_path = root / "status.json"
            status = json.loads(status_path.read_text(encoding="utf-8"))
            status["status"] = "FAILED"
            status_path.write_text(json.dumps(status), encoding="utf-8")
            should_run = begin_artifact(
                root,
                semantic_config_hash=manifest.semantic_config_hash,
                resume=True,
            )
            self.assertTrue(should_run)
            self.assertFalse((root / "_SUCCESS").exists())

    def test_manifest_rejects_absolute_paths_and_wrong_hash(self) -> None:
        with self.assertRaisesRegex(ValueError, "absolute path"):
            EmbeddingManifest.create(
                artifact_type="evaluation",
                dataset={
                    **_dataset_identity(),
                    "cache": "/private/data",
                },
                backbone=_backbone_identity(),
                selection={"mode": "full"},
                counts={
                    "pages": 0,
                    "queries": 0,
                    "qrels": 0,
                    "page_tokens": 0,
                    "query_tokens": 0,
                },
            )

        manifest = EmbeddingManifest.create(
            artifact_type="evaluation",
            dataset=_dataset_identity(),
            backbone=_backbone_identity(),
            selection={"mode": "full"},
            counts={
                "pages": 0,
                "queries": 0,
                "qrels": 0,
                "page_tokens": 0,
                "query_tokens": 0,
            },
        )
        payload = manifest.to_dict()
        payload["selection"] = {"mode": "sampled"}
        with self.assertRaisesRegex(ValueError, "does not match"):
            EmbeddingManifest.from_dict(payload)

    def test_index_rejects_path_traversal(self) -> None:
        for relative in ("../outside.pt", r"page_embeddings\shard.pt"):
            with self.subTest(relative=relative):
                with self.assertRaisesRegex(ValueError, "relative path|escape"):
                    ShardIndexEntry(
                        item_id="p0",
                        shard=relative,
                        item_index=0,
                        offset=0,
                        n_tokens=1,
                    )

    def test_commit_rejects_wrong_counts_and_unknown_qrels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = EmbeddingManifest.create(
                artifact_type="evaluation",
                dataset=_dataset_identity(),
                backbone=_backbone_identity(),
                selection={"mode": "full"},
                counts={
                    "pages": 2,
                    "queries": 1,
                    "qrels": 1,
                    "page_tokens": 1,
                    "query_tokens": 1,
                },
            )
            begin_artifact(root, semantic_config_hash=manifest.semantic_config_hash)
            with EmbeddingShardWriter(
                root,
                kind="page",
                embed_dim=4,
                tokens_per_shard=8,
            ) as page_writer:
                page_writer.add(
                    "p0",
                    torch.ones(1, 4, dtype=torch.bfloat16),
                    visual_mask=torch.tensor([True]),
                )
            with EmbeddingShardWriter(
                root,
                kind="query",
                embed_dim=4,
                tokens_per_shard=8,
            ) as query_writer:
                query_writer.add("q0", torch.ones(1, 4, dtype=torch.bfloat16))
            with self.assertRaisesRegex(ValueError, "unknown page ID"):
                commit_artifact(
                    root,
                    manifest=manifest,
                    page_index=page_writer.entries,
                    query_index=query_writer.entries,
                    qrels={"q0": {"missing": 1}},
                )
            with self.assertRaisesRegex(ValueError, "counts"):
                commit_artifact(
                    root,
                    manifest=manifest,
                    page_index=page_writer.entries,
                    query_index=query_writer.entries,
                    qrels={"q0": {"p0": 1}},
                )

    def test_shard_writer_resumes_completed_shards(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with EmbeddingShardWriter(
                root,
                kind="query",
                embed_dim=4,
                tokens_per_shard=1,
            ) as writer:
                writer.add("q0", torch.ones(1, 4, dtype=torch.bfloat16))
                writer.add("q1", torch.ones(1, 4, dtype=torch.bfloat16))
            resumed = EmbeddingShardWriter(
                root,
                kind="query",
                embed_dim=4,
                tokens_per_shard=1,
                resume=True,
            )
            self.assertIn("q0", resumed)
            self.assertIn("q1", resumed)
            resumed.add("q2", torch.ones(1, 4, dtype=torch.bfloat16))
            resumed.close()
            self.assertEqual(
                [entry.item_id for entry in resumed.entries],
                ["q0", "q1", "q2"],
            )

    def test_reader_rejects_noncomplete_status(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_round_trip_artifact(root)
            status_path = root / "status.json"
            status = json.loads(status_path.read_text(encoding="utf-8"))
            status["status"] = "FAILED"
            status_path.write_text(json.dumps(status), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not COMPLETE"):
                ShardedEmbeddingReader(root)


if __name__ == "__main__":
    unittest.main()
