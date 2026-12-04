from __future__ import annotations

import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from reli.cli.build_index import run_build_index
from reli.data.artifacts import (
    EmbeddingManifest,
    EmbeddingShardWriter,
    begin_artifact,
    commit_artifact,
)
from reli.indexing.artifact import load_sparse_index
from reli.indexing.build import (
    INDEX_BUNDLE_SCHEMA,
    build_index_bundle,
)
from reli.indexing.config import (
    AggregationConfig,
    BM25Config,
    BuildIndexConfig,
    RecoveryStoreConfig,
)
from reli.representation.aggregation import aggregate_page_access_codes
from reli.representation.codes import SparseTokenCodes
from reli.representation.pruning import prune_page_features
from reli.sae.checkpoint import save_sae_checkpoint
from reli.sae.model import TopKSparseAutoencoder
from reli.storage.recovery import PackedRecoveryCodeStore


def _config(
    *,
    backbone: str = "colqwen25",
    access_budget: int = 2,
    recovery_budget: int = 3,
    page_feature_budget: int = 7,
) -> BuildIndexConfig:
    return BuildIndexConfig(
        schema="reli.build-index.v1",
        backbone=backbone,
        access_budget=access_budget,
        recovery_budget=recovery_budget,
        page_feature_budget=page_feature_budget,
        aggregation=AggregationConfig(pooling="sum_log1p"),
        bm25=BM25Config(k1=1.5, b=0.75),
        recovery_store=RecoveryStoreConfig(
            index_dtype="int16",
            value_dtype="float16",
        ),
    )


def _write_embeddings(root: Path) -> tuple[torch.Tensor, ...]:
    pages = (
        torch.arange(1, 257, dtype=torch.float32)
        .reshape(2, 128)
        .to(torch.bfloat16),
        torch.stack(
            (
                torch.linspace(-2, 2, 128),
                torch.linspace(3, -1, 128),
                torch.ones(128),
            )
        ).to(torch.bfloat16),
    )
    query = torch.ones((2, 128), dtype=torch.bfloat16)
    manifest = EmbeddingManifest.create(
        artifact_type="evaluation",
        dataset={
            "kind": "vidore",
            "id": "vidore/synthetic",
            "split": "test",
            "revision": "synthetic-revision",
        },
        backbone={
            "key": "colqwen25",
            "model_id": "vidore/colqwen2.5-v0.2",
            "revision": "synthetic-model-revision",
            "embed_dim": 128,
            "dtype": "bfloat16",
            "normalized": False,
            "page_token_mode": "all_valid",
        },
        selection={"mode": "full"},
        counts={
            "pages": 2,
            "queries": 1,
            "qrels": 1,
            "page_tokens": 5,
            "query_tokens": 2,
        },
    )
    begin_artifact(root, semantic_config_hash=manifest.semantic_config_hash)
    with EmbeddingShardWriter(
        root,
        kind="page",
        embed_dim=128,
        tokens_per_shard=16,
    ) as writer:
        for page_id, page in zip(("page-b", "page-a"), pages):
            writer.add(
                page_id,
                page,
                visual_mask=torch.ones(page.shape[0], dtype=torch.bool),
            )
    page_entries = writer.entries
    with EmbeddingShardWriter(
        root,
        kind="query",
        embed_dim=128,
        tokens_per_shard=16,
    ) as writer:
        writer.add("query-0", query)
    query_entries = writer.entries
    commit_artifact(
        root,
        manifest=manifest,
        page_index=page_entries,
        query_index=query_entries,
        qrels={"query-0": {"page-a": 1}},
    )
    return pages


def _write_checkpoint(
    path: Path,
    *,
    input_dim: int = 128,
    dictionary_size: int = 16,
    backbone: str = "colqwen25",
) -> TopKSparseAutoencoder:
    torch.manual_seed(12)
    model = TopKSparseAutoencoder(
        input_dim=input_dim,
        dict_size=dictionary_size,
        top_k=3,
    )
    save_sae_checkpoint(
        model,
        path,
        epoch=5,
        global_step=10,
        args={
            "schema": "reli.train.v1",
            "config": {"backbone": backbone},
        },
    )
    model.eval()
    return model


class BuildIndexPipelineTest(unittest.TestCase):
    def test_end_to_end_uses_normalized_single_encode_and_packed_access(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embedding_dir = root / "embeddings"
            output_dir = root / "bundle"
            checkpoint = root / "sae.pt"
            pages = _write_embeddings(embedding_dir)
            model = _write_checkpoint(checkpoint)

            original_encode = TopKSparseAutoencoder.encode_topk
            calls: list[tuple[int, int]] = []

            def counted_encode(
                instance: TopKSparseAutoencoder,
                values: torch.Tensor,
                top_k: int | None = None,
            ):
                calls.append((int(values.shape[0]), int(top_k or -1)))
                return original_encode(instance, values, top_k=top_k)

            with patch.object(
                TopKSparseAutoencoder,
                "encode_topk",
                new=counted_encode,
            ):
                result = build_index_bundle(
                    _config(),
                    embedding_dir=embedding_dir,
                    checkpoint=checkpoint,
                    output_dir=output_dir,
                    device="cpu",
                )
                resumed = build_index_bundle(
                    _config(),
                    embedding_dir=embedding_dir,
                    checkpoint=checkpoint,
                    output_dir=output_dir,
                    device="cpu",
                    resume=True,
                )

            self.assertEqual(calls, [(2, 3), (3, 3)])
            self.assertEqual(result, resumed)
            self.assertEqual(result.pages, 2)
            self.assertEqual(result.page_tokens, 5)

            expected_bows: list[dict[int, float]] = []
            with PackedRecoveryCodeStore(
                output_dir / "recovery_codes"
            ) as recovery:
                self.assertEqual(
                    recovery.page_ids, ("page-b", "page-a")
                )
                for page_id, raw in zip(recovery.page_ids, pages):
                    normalized = F.normalize(
                        raw.float(), p=2, dim=-1
                    )
                    indices, values, _ = model.encode_topk(
                        normalized, top_k=3
                    )
                    stored_indices, stored_values = recovery.page_codes(
                        page_id
                    )
                    np.testing.assert_array_equal(
                        stored_indices,
                        indices.to(torch.int16).numpy(),
                    )
                    np.testing.assert_array_equal(
                        stored_values,
                        values.detach().to(torch.float16).numpy(),
                    )
                    packed_codes = SparseTokenCodes(
                        indices=torch.from_numpy(
                            stored_indices[:, :2].copy()
                        ),
                        values=torch.from_numpy(
                            stored_values[:, :2].copy()
                        ),
                        dict_size=16,
                    )
                    expected_bows.append(
                        prune_page_features(
                            aggregate_page_access_codes(packed_codes),
                            budget=7,
                        ).as_mapping()
                    )

            sparse_index, _ = load_sparse_index(
                output_dir / "sparse_index"
            )
            self.assertEqual(
                sparse_index.document_ids,
                ("page-b", "page-a"),
            )
            np.testing.assert_allclose(
                sparse_index.document_lengths,
                np.asarray(
                    [sum(bow.values()) for bow in expected_bows],
                    dtype=np.float32,
                ),
                rtol=0,
                atol=0,
            )

            manifest = json.loads(
                (output_dir / "manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(manifest["schema"], INDEX_BUNDLE_SCHEMA)
            self.assertEqual(
                manifest["artifacts"]["recovery_codes"]["path"],
                "recovery_codes",
            )
            for json_path in output_dir.rglob("*.json"):
                self.assertNotIn(
                    str(root),
                    json_path.read_text(encoding="utf-8"),
                )

    def test_strict_resume_rejects_changed_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embedding_dir = root / "embeddings"
            output_dir = root / "bundle"
            checkpoint = root / "sae.pt"
            _write_embeddings(embedding_dir)
            _write_checkpoint(checkpoint)
            build_index_bundle(
                _config(),
                embedding_dir=embedding_dir,
                checkpoint=checkpoint,
                output_dir=output_dir,
                device="cpu",
            )
            with self.assertRaisesRegex(
                ValueError, "resume identity"
            ):
                build_index_bundle(
                    _config(page_feature_budget=6),
                    embedding_dir=embedding_dir,
                    checkpoint=checkpoint,
                    output_dir=output_dir,
                    device="cpu",
                    resume=True,
                )

    def test_validates_backbone_dimension_dictionary_and_budgets(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embedding_dir = root / "embeddings"
            _write_embeddings(embedding_dir)

            valid_checkpoint = root / "valid.pt"
            _write_checkpoint(valid_checkpoint)
            with self.assertRaisesRegex(ValueError, "backbone"):
                build_index_bundle(
                    _config(backbone="argus9b"),
                    embedding_dir=embedding_dir,
                    checkpoint=valid_checkpoint,
                    output_dir=root / "wrong-backbone",
                    device="cpu",
                )
            dimension_checkpoint = root / "wrong-dim.pt"
            _write_checkpoint(dimension_checkpoint, input_dim=127)
            with self.assertRaisesRegex(ValueError, "input dimension"):
                build_index_bundle(
                    _config(),
                    embedding_dir=embedding_dir,
                    checkpoint=dimension_checkpoint,
                    output_dir=root / "wrong-dim",
                    device="cpu",
                )

            small_dictionary_checkpoint = root / "small-dict.pt"
            _write_checkpoint(
                small_dictionary_checkpoint,
                dictionary_size=4,
            )
            with self.assertRaisesRegex(ValueError, "budget exceeds"):
                build_index_bundle(
                    _config(recovery_budget=5),
                    embedding_dir=embedding_dir,
                    checkpoint=small_dictionary_checkpoint,
                    output_dir=root / "small-dict",
                    device="cpu",
                )

    def test_access_budget_may_exceed_recovery_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embedding_dir = root / "embeddings"
            checkpoint = root / "sae.pt"
            pages = _write_embeddings(embedding_dir)
            model = _write_checkpoint(checkpoint)
            output = root / "bundle"
            original_encode = TopKSparseAutoencoder.encode_topk
            calls: list[tuple[int, int]] = []

            def counted_encode(
                instance: TopKSparseAutoencoder,
                values: torch.Tensor,
                top_k: int | None = None,
            ):
                calls.append((int(values.shape[0]), int(top_k or -1)))
                return original_encode(instance, values, top_k=top_k)

            with patch.object(
                TopKSparseAutoencoder,
                "encode_topk",
                new=counted_encode,
            ):
                result = build_index_bundle(
                    _config(access_budget=4, recovery_budget=3),
                    embedding_dir=embedding_dir,
                    checkpoint=checkpoint,
                    output_dir=output,
                    device="cpu",
                )
            self.assertEqual(calls, [(2, 4), (3, 4)])
            self.assertEqual(result.pages, 2)
            with PackedRecoveryCodeStore(
                output / "recovery_codes"
            ) as recovery:
                self.assertEqual(recovery.recovery_k, 3)
            sparse_index, _ = load_sparse_index(
                output / "sparse_index"
            )
            self.assertGreater(sparse_index.number_of_postings, 0)
            expected_lengths: list[float] = []
            for raw in pages:
                normalized = F.normalize(raw.float(), p=2, dim=-1)
                indices, values, _ = model.encode_topk(
                    normalized,
                    top_k=4,
                )
                packed = SparseTokenCodes(
                    indices=indices.detach().to(
                        "cpu", dtype=torch.int16
                    ),
                    values=values.detach().to(
                        "cpu", dtype=torch.float16
                    ),
                    dict_size=16,
                )
                bow = prune_page_features(
                    aggregate_page_access_codes(packed),
                    budget=7,
                ).as_mapping()
                expected_lengths.append(sum(bow.values()))
            np.testing.assert_allclose(
                sparse_index.document_lengths,
                np.asarray(expected_lengths, dtype=np.float32),
                rtol=0,
                atol=0,
            )

    def test_cli_handler_loads_config_and_reports_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embedding_dir = root / "embeddings"
            checkpoint = root / "sae.pt"
            output_dir = root / "bundle"
            _write_embeddings(embedding_dir)
            _write_checkpoint(checkpoint)
            config_path = root / "build.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "schema": "reli.build-index.v1",
                        "backbone": "colqwen25",
                        "access_budget": 2,
                        "recovery_budget": 3,
                        "page_feature_budget": 7,
                        "aggregation": {"pooling": "sum_log1p"},
                        "bm25": {"k1": 1.5, "b": 0.75},
                        "recovery_store": {
                            "index_dtype": "int16",
                            "value_dtype": "float16",
                        },
                    }
                ),
                encoding="utf-8",
            )
            arguments = Namespace(
                config=config_path,
                embedding_dir=embedding_dir,
                checkpoint=checkpoint,
                output_dir=output_dir,
                device="cpu",
                resume=False,
            )
            stream = io.StringIO()
            with redirect_stdout(stream):
                status = run_build_index(arguments)
            self.assertEqual(status, 0)
            payload = json.loads(stream.getvalue())
            self.assertEqual(payload["pages"], 2)
            self.assertTrue((output_dir / "_SUCCESS").is_file())


if __name__ == "__main__":
    unittest.main()
