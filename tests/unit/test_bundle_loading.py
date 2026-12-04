from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import torch
import reli

from reli import (
    RecoveryCodeStore,
    SparseAccessIndex,
    StoredDenseRetriever,
    UncompressedRetriever,
)
from reli.data.artifacts import (
    EmbeddingManifest,
    EmbeddingShardWriter,
    begin_artifact,
    commit_artifact,
)
from reli.indexing.build import build_index_bundle
from reli.evaluation.systems import stored_dense_storage_footprint
from reli.indexing.bm25 import CsrBm25Index
from reli.indexing.config import (
    AggregationConfig,
    BM25Config,
    BuildIndexConfig,
    RecoveryStoreConfig,
)
from reli.data.readers import ShardedEmbeddingReader
from reli.retrieval.system import ReLIRetrievalConfig, ReLIRetriever
from reli import retrieval as retrieval_api
from reli.sae.checkpoint import save_sae_checkpoint
from reli.sae.inference import SparseQueryEncoder
from reli.sae.model import TopKSparseAutoencoder
from reli.storage.recovery import PackedRecoveryCodeStore
from reli.storage.sae import export_sae_serving_artifact
from reli.storage.dense import DensePageStore, build_dense_page_store


def _index_config() -> BuildIndexConfig:
    return BuildIndexConfig(
        schema="reli.build-index.v1",
        backbone="colqwen25",
        access_budget=1,
        recovery_budget=2,
        page_feature_budget=4,
        aggregation=AggregationConfig(pooling="sum_log1p"),
        bm25=BM25Config(k1=1.5, b=0.75),
        recovery_store=RecoveryStoreConfig(
            index_dtype="int16",
            value_dtype="float16",
        ),
    )


def _retrieval_config() -> ReLIRetrievalConfig:
    return ReLIRetrievalConfig(
        access_budget=1,
        recovery_budget=2,
        candidate_budget=2,
        query_feature_budget=2,
        reconstruction_backend="torch",
    )


def _model() -> TopKSparseAutoencoder:
    model = TopKSparseAutoencoder(
        input_dim=128,
        dict_size=4,
        top_k=2,
        dead_threshold_steps=10,
    )
    with torch.no_grad():
        model.pre_bias.zero_()
        model.encoder.weight.zero_()
        model.encoder.bias.zero_()
        model.decoder.weight.zero_()
        for feature in range(4):
            model.encoder.weight[feature, feature] = 2.0
            model.decoder.weight[feature, feature] = 1.0
    return model.eval()


def _write_checkpoint(
    path: Path,
    *,
    changed: bool = False,
) -> None:
    model = _model()
    if changed:
        with torch.no_grad():
            model.encoder.weight[0, 0] = 3.0
    save_sae_checkpoint(
        model,
        path,
        epoch=1,
        global_step=2,
        args={
            "schema": "reli.train.v1",
            "config": {"backbone": "colqwen25"},
        },
    )


def _write_embeddings(
    root: Path,
    *,
    revision: str,
    swap_pages: bool = False,
) -> None:
    page_a = torch.zeros((2, 128), dtype=torch.bfloat16)
    page_b = torch.zeros((2, 128), dtype=torch.bfloat16)
    query = torch.zeros((2, 128), dtype=torch.bfloat16)
    page_a[:, 0] = 1
    page_b[:, 1] = 1
    query[:, 0] = 1
    pages = (page_b, page_a) if swap_pages else (page_a, page_b)
    manifest = EmbeddingManifest.create(
        artifact_type="evaluation",
        dataset={
            "kind": "vidore",
            "id": "vidore/synthetic",
            "split": "test",
            "revision": revision,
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
            "page_tokens": 4,
            "query_tokens": 2,
        },
    )
    begin_artifact(root, semantic_config_hash=manifest.semantic_config_hash)
    with EmbeddingShardWriter(
        root,
        kind="page",
        embed_dim=128,
        tokens_per_shard=8,
    ) as writer:
        for page_id, embeddings in zip(("page-a", "page-b"), pages):
            writer.add(
                page_id,
                embeddings,
                visual_mask=torch.ones(2, dtype=torch.bool),
            )
    page_entries = writer.entries
    with EmbeddingShardWriter(
        root,
        kind="query",
        embed_dim=128,
        tokens_per_shard=8,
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


def _build_fixture(root: Path, *, suffix: str = "") -> tuple[Path, Path]:
    embeddings = root / f"embeddings{suffix}"
    checkpoint = root / f"sae{suffix}.pt"
    bundle = root / f"bundle{suffix}"
    _write_embeddings(
        embeddings,
        revision=f"synthetic-revision{suffix}",
        swap_pages=bool(suffix),
    )
    _write_checkpoint(checkpoint)
    build_index_bundle(
        _index_config(),
        embedding_dir=embeddings,
        checkpoint=checkpoint,
        output_dir=bundle,
        device="cpu",
    )
    return checkpoint, bundle


class BundleLoadingTest(unittest.TestCase):
    def test_top_level_store_and_index_aliases(self) -> None:
        self.assertIs(SparseAccessIndex, CsrBm25Index)
        self.assertIs(RecoveryCodeStore, PackedRecoveryCodeStore)
        self.assertEqual(UncompressedRetriever.__name__, "UncompressedRetriever")
        self.assertEqual(StoredDenseRetriever.__name__, "StoredDenseRetriever")
        self.assertIs(
            retrieval_api.UncompressedRetriever,
            UncompressedRetriever,
        )
        self.assertIs(
            retrieval_api.StoredDenseRetriever,
            StoredDenseRetriever,
        )
        for legacy_name in (
            "ReLISystem",
            "StoredDenseSystem",
            "UncompressedSystem",
        ):
            self.assertFalse(hasattr(reli, legacy_name))

    def test_build_bundle_load_and_search(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, bundle = _build_fixture(root)
            with ReLIRetriever.from_bundle(
                bundle,
                checkpoint,
                _retrieval_config(),
                device="cpu",
            ) as retriever:
                query = torch.zeros((2, 128), dtype=torch.float32)
                query[:, 0] = 1
                result = retriever.search(query)

            self.assertEqual(result.candidate_ids, ("page-a",))
            self.assertEqual(result.ranked_page_ids, ("page-a",))
            self.assertEqual(result.ranked_scores, (2.0,))

    def test_minimal_serving_artifact_load_and_search(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, bundle = _build_fixture(root)
            query = torch.zeros((2, 128), dtype=torch.float32)
            query[:, 0] = 1
            with ReLIRetriever.from_bundle(
                bundle,
                checkpoint,
                _retrieval_config(),
                device="cpu",
            ) as legacy_retriever:
                legacy = legacy_retriever.search(query)
            serving = root / "sae-serving"
            export_sae_serving_artifact(
                checkpoint,
                serving,
                role="reli",
            )
            checkpoint.unlink()
            with ReLIRetriever.from_serving_artifacts(
                bundle,
                serving,
                _retrieval_config(),
                device="cpu",
            ) as retriever:
                self.assertIsInstance(
                    retriever.sae,
                    SparseQueryEncoder,
                )
                result = retriever.search(query)

            self.assertEqual(result.candidate_ids, legacy.candidate_ids)
            self.assertEqual(result.candidate_scores, legacy.candidate_scores)
            self.assertEqual(result.ranked_page_ids, legacy.ranked_page_ids)
            self.assertEqual(result.ranked_scores, legacy.ranked_scores)

    def test_reli_rejects_access_only_serving_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, bundle = _build_fixture(root)
            serving = root / "sae-access"
            export_sae_serving_artifact(
                checkpoint,
                serving,
                role="access",
            )
            checkpoint.unlink()
            with self.assertRaisesRegex(
                ValueError,
                "role",
            ):
                ReLIRetriever.from_serving_artifacts(
                    bundle,
                    serving,
                    _retrieval_config(),
                    device="cpu",
                )

    def test_reli_rejects_serving_state_from_another_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, bundle = _build_fixture(root)
            other_checkpoint = root / "other.pt"
            _write_checkpoint(other_checkpoint, changed=True)
            serving = root / "other-serving"
            export_sae_serving_artifact(
                other_checkpoint,
                serving,
                role="reli",
            )

            with self.assertRaisesRegex(
                ValueError,
                "checkpoint",
            ):
                ReLIRetriever.from_serving_artifacts(
                    bundle,
                    serving,
                    _retrieval_config(),
                    device="cpu",
                )

    def test_stored_dense_loads_only_access_serving_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, bundle = _build_fixture(root)
            serving = root / "sae-access"
            export_sae_serving_artifact(
                checkpoint,
                serving,
                role="access",
            )
            checkpoint.unlink()
            dense_root = root / "dense-store"
            source = ShardedEmbeddingReader(root / "embeddings")
            build_dense_page_store(dense_root, source)
            dense_store = DensePageStore(dense_root)
            shutil.rmtree(bundle / "recovery_codes")
            retriever = StoredDenseRetriever.from_serving_artifacts(
                bundle,
                serving,
                dense_store,
                _retrieval_config(),
                device="cpu",
            )
            self.assertIsInstance(retriever.sae, SparseQueryEncoder)
            query = torch.zeros((2, 128), dtype=torch.float32)
            query[:, 0] = 1
            result = retriever.search(query)
            footprint = stored_dense_storage_footprint(
                dense_store,
                bundle_root=bundle,
                sae_artifacts=(serving,),
            )
            retriever.close()

            self.assertEqual(result.candidate_page_ids, ("page-a",))
            self.assertEqual(result.ranked_page_ids, ("page-a",))
            names = {component.name for component in footprint.components}
            self.assertFalse(
                any("recovery_codes" in name for name in names)
            )

    def test_stored_dense_rejects_a_different_dense_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, bundle = _build_fixture(root)
            _build_fixture(root, suffix="-other")
            serving = root / "sae-access"
            export_sae_serving_artifact(
                checkpoint,
                serving,
                role="access",
            )
            dense_root = root / "dense-store"
            source = ShardedEmbeddingReader(root / "embeddings-other")
            build_dense_page_store(dense_root, source)
            dense_store = DensePageStore(dense_root)

            with self.assertRaisesRegex(
                ValueError,
                "does not match the sparse access corpus",
            ):
                StoredDenseRetriever.from_serving_artifacts(
                    bundle,
                    serving,
                    dense_store,
                    _retrieval_config(),
                    device="cpu",
                )
            dense_store.close()

    def test_rejects_checkpoint_from_another_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, bundle = _build_fixture(root)
            other_checkpoint = root / "other.pt"
            _write_checkpoint(other_checkpoint, changed=True)

            with self.assertRaisesRegex(
                ValueError,
                "checkpoint does not match",
            ):
                ReLIRetriever.from_bundle(
                    bundle,
                    other_checkpoint,
                    _retrieval_config(),
                    device="cpu",
                )

    def test_rejects_child_artifact_from_another_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, bundle = _build_fixture(root)
            _, other_bundle = _build_fixture(root, suffix="-other")
            shutil.rmtree(bundle / "sparse_index")
            shutil.copytree(
                other_bundle / "sparse_index",
                bundle / "sparse_index",
            )

            with self.assertRaisesRegex(
                ValueError,
                "child artifact identities disagree",
            ):
                ReLIRetriever.from_bundle(
                    bundle,
                    checkpoint,
                    _retrieval_config(),
                    device="cpu",
                )

    def test_rejects_retrieval_budget_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, bundle = _build_fixture(root)
            mismatch = ReLIRetrievalConfig(
                access_budget=2,
                recovery_budget=2,
            )
            with self.assertRaisesRegex(
                ValueError,
                "retrieval budgets",
            ):
                ReLIRetriever.from_bundle(
                    bundle,
                    checkpoint,
                    mismatch,
                    device="cpu",
                )


if __name__ == "__main__":
    unittest.main()
