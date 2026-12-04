from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import reli.training.evidence as evidence_module
from reli.data.artifacts import (
    EmbeddingManifest,
    EmbeddingShardWriter,
    begin_artifact,
    commit_artifact,
)
from reli.data.readers import ShardedEmbeddingReader
from reli.training.evidence import (
    EvidenceConfig,
    EvidenceReader,
    _capped_pairs_by_source,
    _positive_pairs_by_source,
    build_evidence_artifact,
    evidence_for_pair,
)


def _write_training_artifact(
    root: Path,
    *,
    pages: tuple[tuple[str, list[list[float]]], ...] | None = None,
    queries: tuple[tuple[str, list[list[float]]], ...] | None = None,
    qrels: dict[str, dict[str, int]] | None = None,
) -> EmbeddingManifest:
    pages = pages or (
        ("alpha:page:0", [[1.0, 0.0], [0.0, 0.5]]),
        ("beta:page:0", [[2.0, 0.0], [0.0, 1.0]]),
    )
    queries = queries or (
        ("alpha:query:0", [[1.0, 0.0], [0.0, 1.0]]),
        ("beta:query:0", [[1.0, 0.0]]),
    )
    qrels = qrels or {
        "alpha:query:0": {"alpha:page:0": 1},
        "beta:query:0": {"beta:page:0": 1},
    }
    page_tokens = sum(len(values) for _, values in pages)
    query_tokens = sum(len(values) for _, values in queries)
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
            "embed_dim": 2,
            "dtype": "bfloat16",
            "normalized": False,
            "page_token_mode": "all_valid",
        },
        selection={
            "sampling_plan_hash": "0" * 64,
            "source_names": ["alpha", "beta"],
        },
        counts={
            "pages": len(pages),
            "queries": len(queries),
            "qrels": sum(len(rows) for rows in qrels.values()),
            "page_tokens": page_tokens,
            "query_tokens": query_tokens,
        },
    )
    begin_artifact(root, semantic_config_hash=manifest.semantic_config_hash)
    with EmbeddingShardWriter(
        root,
        kind="page",
        embed_dim=2,
        tokens_per_shard=2,
    ) as page_writer:
        for page_id, values in pages:
            tensor = torch.tensor(values, dtype=torch.bfloat16)
            page_writer.add(
                page_id,
                tensor,
                visual_mask=torch.ones(tensor.shape[0], dtype=torch.bool),
            )
    with EmbeddingShardWriter(
        root,
        kind="query",
        embed_dim=2,
        tokens_per_shard=4,
    ) as query_writer:
        for query_id, values in queries:
            query_writer.add(
                query_id,
                torch.tensor(values, dtype=torch.bfloat16),
            )
    commit_artifact(
        root,
        manifest=manifest,
        page_index=page_writer.entries,
        query_index=query_writer.entries,
        qrels=qrels,
    )
    return manifest


def _load_torch(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


class EvidenceMathTests(unittest.TestCase):
    def test_hybrid_evidence_has_expected_numeric_weights(self) -> None:
        query = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        page = torch.tensor([[1.0, 0.0], [0.0, 0.5]])
        indices, scores = evidence_for_pair(
            query,
            page,
            EvidenceConfig(
                method="hybrid",
                within_pair_reduction="sum",
                pair_score_normalization="sum",
                document_max_tokens=1,
                document_max_fraction=0.0,
                document_max_temperature=1.0,
            ),
        )
        torch.testing.assert_close(indices, torch.tensor([0, 1]))
        torch.testing.assert_close(scores, torch.tensor([0.8, 0.2]))

    def test_default_pair_cap_is_deterministic_per_source(self) -> None:
        query_ids = tuple(
            f"{source}:query:{index}"
            for source in ("alpha", "beta")
            for index in range(600)
        )
        qrels = {
            query_id: {
                query_id.replace(":query:", ":page:"): 1,
            }
            for query_id in query_ids
        }
        reader = SimpleNamespace(query_ids=query_ids, qrels=qrels)
        grouped = _positive_pairs_by_source(reader)
        first = _capped_pairs_by_source(grouped, seed=42, cap=500)
        second = _capped_pairs_by_source(grouped, seed=42, cap=500)
        changed = _capped_pairs_by_source(grouped, seed=43, cap=500)
        self.assertEqual(first, second)
        self.assertEqual([len(pairs) for _, pairs in first], [500, 500])
        self.assertNotEqual(first, changed)
        expected_alpha = list(grouped["alpha"])
        random.Random(42).shuffle(expected_alpha)
        self.assertEqual(first[0], ("alpha", tuple(expected_alpha[:500])))


class EvidenceArtifactTests(unittest.TestCase):
    def test_end_to_end_scaling_alignment_and_portable_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embeddings = root / "embeddings"
            evidence = root / "evidence"
            source_manifest = _write_training_artifact(embeddings)
            config = EvidenceConfig(
                method="argmax",
                normalize_embeddings=False,
                pair_score_normalization="none",
                output_dtype="float32",
            )
            manifest = build_evidence_artifact(
                embeddings,
                evidence,
                config=config,
            )
            self.assertEqual(
                manifest.source_embedding_hash,
                source_manifest.semantic_config_hash,
            )
            self.assertEqual(manifest.counts["pairs_seen"], 2)
            self.assertEqual(manifest.counts["pairs_used"], 2)
            with ShardedEmbeddingReader(embeddings) as source:
                with EvidenceReader(evidence, source=source) as reader:
                    self.assertEqual(
                        tuple(entry.item_id for entry in reader.page_index),
                        source.page_ids,
                    )
                    self.assertEqual(
                        tuple(entry.shard for entry in reader.page_index),
                        (
                            "weights/page_embeddings/shard_00000.pt",
                            "weights/page_embeddings/shard_00001.pt",
                        ),
                    )
                    torch.testing.assert_close(
                        reader.load_page("alpha:page:0"),
                        torch.tensor([11.0 / 3.0, 7.0 / 3.0]),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                    torch.testing.assert_close(
                        reader.load_page("beta:page:0"),
                        torch.tensor([3.0, 1.0]),
                    )

            portable_text = (
                (evidence / "manifest.json").read_text(encoding="utf-8")
                + (evidence / "status.json").read_text(encoding="utf-8")
                + (evidence / "page_index.json").read_text(encoding="utf-8")
            )
            self.assertNotIn(str(root), portable_text)
            self.assertFalse(any(path.is_absolute() for path in (
                Path(entry["shard"])
                for entry in json.loads(
                    (evidence / "page_index.json").read_text(encoding="utf-8")
                )
            )))

    def test_cross_source_qrel_is_rejected_before_output_creation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embeddings = root / "embeddings"
            output = root / "evidence"
            _write_training_artifact(
                embeddings,
                qrels={
                    "alpha:query:0": {"beta:page:0": 1},
                    "beta:query:0": {"beta:page:0": 1},
                },
            )
            with self.assertRaisesRegex(ValueError, "crosses logical sources"):
                build_evidence_artifact(
                    embeddings,
                    output,
                    config=EvidenceConfig(),
                )
            self.assertFalse(output.exists())

    def test_completed_resume_and_mismatch_close_readers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embeddings = root / "embeddings"
            output = root / "evidence"
            _write_training_artifact(embeddings)
            config = EvidenceConfig(output_dtype="float32")
            first_manifest = build_evidence_artifact(
                embeddings,
                output,
                config=config,
            )

            real_source = ShardedEmbeddingReader
            real_evidence = EvidenceReader
            sources: list[ShardedEmbeddingReader] = []
            readers: list[EvidenceReader] = []

            def source_factory(*args, **kwargs):
                instance = real_source(*args, **kwargs)
                sources.append(instance)
                return instance

            def evidence_factory(*args, **kwargs):
                instance = real_evidence(*args, **kwargs)
                readers.append(instance)
                return instance

            with patch.object(
                evidence_module,
                "ShardedEmbeddingReader",
                side_effect=source_factory,
            ), patch.object(
                evidence_module,
                "EvidenceReader",
                side_effect=evidence_factory,
            ):
                resumed = build_evidence_artifact(
                    embeddings,
                    output,
                    config=config,
                    resume=True,
                )
            self.assertEqual(resumed, first_manifest)
            self.assertEqual(len(sources), 1)
            self.assertEqual(len(readers), 1)
            self.assertFalse(sources[0]._cache)
            self.assertFalse(readers[0]._cache)

            sources.clear()
            with patch.object(
                evidence_module,
                "ShardedEmbeddingReader",
                side_effect=source_factory,
            ):
                with self.assertRaisesRegex(ValueError, "another identity"):
                    build_evidence_artifact(
                        embeddings,
                        output,
                        config=EvidenceConfig(
                            beta=3.0,
                            output_dtype="float32",
                        ),
                        resume=True,
                    )
            self.assertEqual(len(sources), 1)
            self.assertFalse(sources[0]._cache)
            self.assertEqual(
                json.loads(
                    (output / "status.json").read_text(encoding="utf-8")
                )["status"],
                "COMPLETE",
            )

    def test_resume_detects_corrupt_shards_and_page_order(self) -> None:
        corruptions = ("offsets", "weights", "page_order")
        for corruption in corruptions:
            with self.subTest(corruption=corruption):
                with tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    embeddings = root / "embeddings"
                    output = root / "evidence"
                    _write_training_artifact(embeddings)
                    config = EvidenceConfig(output_dtype="float32")
                    build_evidence_artifact(
                        embeddings,
                        output,
                        config=config,
                    )
                    rows_path = output / "page_index.json"
                    rows = json.loads(rows_path.read_text(encoding="utf-8"))
                    if corruption == "page_order":
                        rows_path.write_text(
                            json.dumps(list(reversed(rows))),
                            encoding="utf-8",
                        )
                    else:
                        shard_path = output / rows[0]["shard"]
                        payload = _load_torch(shard_path)
                        if corruption == "offsets":
                            payload["offsets"] = torch.tensor(
                                [0, 1],
                                dtype=torch.int64,
                            )
                        else:
                            payload["weights"][0] = float("nan")
                        torch.save(payload, shard_path)
                    with self.assertRaises(ValueError):
                        build_evidence_artifact(
                            embeddings,
                            output,
                            config=config,
                            resume=True,
                        )

    def test_failed_build_has_atomic_portable_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embeddings = root / "embeddings"
            output = root / "evidence"
            _write_training_artifact(embeddings)
            with patch.object(
                evidence_module,
                "evidence_for_pair",
                side_effect=RuntimeError("local failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "local failure"):
                    build_evidence_artifact(
                        embeddings,
                        output,
                        config=EvidenceConfig(),
                    )
            status_text = (output / "status.json").read_text(encoding="utf-8")
            status = json.loads(status_text)
            self.assertEqual(status["status"], "FAILED")
            self.assertEqual(status["phase"], "pair scoring")
            self.assertEqual(status["error_type"], "RuntimeError")
            self.assertNotIn(str(root), status_text)
            self.assertFalse((output / "_SUCCESS").exists())
            self.assertFalse(any(output.rglob(".*.tmp")))


if __name__ == "__main__":
    unittest.main()
