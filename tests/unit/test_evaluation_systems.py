from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from reli.evaluation.systems import (
    ReLISystem,
    StoredDenseSystem,
    StorageComponent,
    UncompressedSystem,
    merge_storage_components,
    reli_storage_components,
    reli_storage_footprint,
    stored_dense_storage_components,
    stored_dense_storage_footprint,
    uncompressed_storage_components,
    uncompressed_storage_footprint,
)
from reli.indexing.bm25 import CsrBm25Index
from reli.retrieval.system import ReLIRetrievalConfig, ReLIRetriever
from reli.sae.model import TopKSparseAutoencoder
from reli.storage.recovery import (
    PackedRecoveryCodeStore,
    RecoveryCodePage,
    write_recovery_code_store,
)


class _MemoryPageReader:
    def __init__(self, pages: dict[str, torch.Tensor]) -> None:
        self.page_ids = tuple(pages)
        self.pages = pages
        self.loaded: list[str] = []

    def load_pages(
        self,
        page_ids: tuple[str, ...],
    ) -> tuple[torch.Tensor, ...]:
        self.loaded.extend(page_ids)
        return tuple(self.pages[page_id] for page_id in page_ids)


def _sae() -> TopKSparseAutoencoder:
    model = TopKSparseAutoencoder(
        input_dim=2,
        dict_size=4,
        top_k=2,
        dead_threshold_steps=10,
    )
    with torch.no_grad():
        model.pre_bias.zero_()
        model.encoder.weight.zero_()
        model.encoder.bias.zero_()
        model.encoder.weight[0] = torch.tensor([2.0, 0.0])
        model.encoder.weight[1] = torch.tensor([0.0, 2.0])
        model.decoder.weight.zero_()
        model.decoder.weight[:, 0] = torch.tensor([1.0, 0.0])
        model.decoder.weight[:, 1] = torch.tensor([0.0, 1.0])
    return model.eval()


def _retriever(root: Path) -> ReLIRetriever:
    page_ids = ("p0", "p1", "p2")
    index = CsrBm25Index.from_page_bows(
        document_ids=page_ids,
        page_bows=[{0: 3.0}, {0: 2.0}, {1: 1.0}],
        dictionary_size=4,
    )
    recovery_root = root / "recovery"
    write_recovery_code_store(
        recovery_root,
        [
            RecoveryCodePage(
                page_id,
                torch.tensor([[0]], dtype=torch.int64),
                torch.tensor([[1.0]], dtype=torch.float32),
            )
            for page_id in page_ids
        ],
        recovery_k=1,
        dictionary_size=4,
        input_dim=2,
    )
    return ReLIRetriever(
        sae=_sae(),
        index=index,
        recovery_store=PackedRecoveryCodeStore(recovery_root),
        config=ReLIRetrievalConfig(
            access_budget=1,
            recovery_budget=1,
            candidate_budget=2,
            query_feature_budget=2,
            reconstruction_backend="torch",
        ),
    )


class EvaluationSystemsTest(unittest.TestCase):
    def test_uncompressed_is_exhaustive_correct_and_stable(self) -> None:
        reader = _MemoryPageReader(
            {
                "p0": torch.tensor([[1.0, 0.0]], dtype=torch.float16),
                "p1": torch.tensor([[1.0, 0.0]], dtype=torch.float16),
                "p2": torch.tensor([[0.0, 1.0]], dtype=torch.float16),
                "p3": torch.tensor(
                    [[2**-0.5, 2**-0.5]],
                    dtype=torch.float16,
                ),
            }
        )
        system = UncompressedSystem(reader, page_batch_size=2)

        result = system.search(
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            rank_limit=3,
        )

        # p0 and p1 are exact ties after normalization, preserving corpus order.
        self.assertEqual(result.ranked_page_ids, ("p3", "p0", "p1"))
        self.assertEqual(reader.loaded, ["p0", "p1", "p2", "p3"])
        self.assertEqual(result.candidate_page_ids, ())

    def test_dense_scanning_respects_bounded_page_batches(self) -> None:
        def normalized_page(index: int) -> torch.Tensor:
            page = torch.tensor([[1.0, float(index + 1)]])
            return torch.nn.functional.normalize(page, dim=-1).half()

        reader = _MemoryPageReader(
            {
                f"p{index}": normalized_page(index)
                for index in range(7)
            }
        )
        observed_batch_sizes: list[int] = []
        from reli.retrieval import baselines

        original = baselines.maxsim_scores

        def recording_score(
            query: torch.Tensor,
            pages: list[torch.Tensor],
        ) -> torch.Tensor:
            observed_batch_sizes.append(len(pages))
            return original(query, pages)

        with patch.object(baselines, "maxsim_scores", recording_score):
            UncompressedSystem(reader, page_batch_size=3).search(
                torch.tensor([[1.0, 0.0]])
            )

        self.assertEqual(observed_batch_sizes, [3, 3, 1])

    def test_query_preparation_is_outside_prepared_dense_search(self) -> None:
        reader = _MemoryPageReader(
            {"p0": torch.tensor([[1.0, 0.0]], dtype=torch.float16)}
        )
        system = UncompressedSystem(reader)
        prepared = system.prepare_query(
            torch.tensor([[3.0, 0.0]], dtype=torch.bfloat16)
        )
        self.assertEqual(prepared.dtype, torch.float32)
        self.assertEqual(prepared.device.type, "cpu")
        self.assertTrue(prepared.is_contiguous())

        from reli.evaluation import systems

        with patch.object(
            systems.torch.linalg,
            "vector_norm",
            side_effect=AssertionError(
                "prepared dense search must not normalize in the timed path"
            ),
        ):
            result = system.search_prepared(prepared)
        self.assertEqual(result.ranked_page_ids, ("p0",))

    def test_stored_dense_reuses_reli_sparse_candidates(self) -> None:
        pages = {
            "p0": torch.tensor([[0.0, 1.0]], dtype=torch.float16),
            "p1": torch.tensor([[1.0, 0.0]], dtype=torch.float16),
            "p2": torch.tensor(
                [[2**-0.5, 2**-0.5]],
                dtype=torch.float16,
            ),
        }
        with tempfile.TemporaryDirectory() as temporary:
            retriever = _retriever(Path(temporary))
            expected_candidates = retriever.search(
                torch.tensor([[1.0, 0.0]])
            ).candidate_ids
            system = StoredDenseSystem(
                retriever,
                _MemoryPageReader(pages),
                candidate_page_batch_size=1,
            )

            result = system.search(
                torch.tensor([[1.0, 0.0]]),
                rank_limit=1,
            )

        self.assertEqual(result.candidate_page_ids, expected_candidates)
        self.assertEqual(result.candidate_page_ids, ("p0", "p1"))
        self.assertEqual(result.ranked_page_ids, ("p1",))

    def test_reli_adapter_exposes_the_common_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            retriever = _retriever(Path(temporary))
            result = ReLISystem(retriever).search(
                torch.tensor([[1.0, 0.0]]),
                rank_limit=1,
            )

        self.assertEqual(result.candidate_page_ids, ("p0", "p1"))
        self.assertEqual(result.ranked_page_ids, ("p0",))
        self.assertEqual(len(result.ranked_scores), 1)

    def test_storage_components_report_payload_and_deduplicate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dense_root = root / "dense_store"
            dense_root.mkdir()
            page_shard = dense_root / "embeddings.f16.bin"
            page_shard.write_bytes(b"x" * 25)
            for name, payload in {
                "page_index.json": b"index",
                "manifest.json": b"manifest",
                "status.json": b"status",
                "_SUCCESS": b"success",
            }.items():
                (dense_root / name).write_bytes(payload)

            class Store:
                token_count = 3
                input_dim = 4

                def __init__(self, path: Path) -> None:
                    self.root = path

            store = Store(dense_root)
            dense = uncompressed_storage_components(store)  # type: ignore[arg-type]
            self.assertEqual(sum(c.logical_bytes or 0 for c in dense), 24)
            self.assertEqual(
                sum(c.serialized_bytes for c in dense),
                25 + len(b"indexmanifeststatussuccess"),
            )
            self.assertEqual(
                uncompressed_storage_footprint(  # type: ignore[arg-type]
                    store
                ).serialized_bytes,
                sum(c.serialized_bytes for c in dense),
            )

            index_root = root / "sparse"
            index_root.mkdir()
            sparse_payload = index_root / "sparse_index"
            sparse_payload.mkdir()
            (sparse_payload / "postings.npy").write_bytes(b"posting")
            access_metadata = {
                "manifest.json": b"manifest",
                "status.json": b"status",
                "resolved_config.json": b"config",
                "_SUCCESS": b"success",
            }
            for name, payload in access_metadata.items():
                (index_root / name).write_bytes(payload)
            checkpoint = root / "sae.pt"
            checkpoint.write_bytes(b"sae")
            with self.assertRaisesRegex(ValueError, "SAE access"):
                stored_dense_storage_footprint(
                    store,  # type: ignore[arg-type]
                    bundle_root=index_root,
                    sae_artifacts=(),
                )
            stored = stored_dense_storage_footprint(
                store,  # type: ignore[arg-type]
                bundle_root=index_root,
                sae_artifacts=(checkpoint,),
            )
            self.assertEqual(
                stored.serialized_bytes,
                sum(c.serialized_bytes for c in dense)
                + len(b"posting")
                + sum(len(payload) for payload in access_metadata.values())
                + len(b"sae"),
            )

            bundle = root / "bundle"
            bundle.mkdir()
            bundle_metadata = {
                "manifest.json": b"bundle-manifest",
                "status.json": b"bundle-status",
                "resolved_config.json": b"bundle-config",
                "_SUCCESS": b"bundle-success",
            }
            for name, payload in bundle_metadata.items():
                (bundle / name).write_bytes(payload)
            sparse_directory = bundle / "sparse_index"
            sparse_directory.mkdir()
            (sparse_directory / "postings.npy").write_bytes(b"posting")
            recovery_directory = bundle / "recovery_codes"
            recovery_directory.mkdir()
            (recovery_directory / "codes.bin").write_bytes(b"codes")
            # Files outside the serving boundary must not affect the footprint.
            (bundle / "training_notes.txt").write_bytes(b"ignore-me")
            unrelated_directory = bundle / "diagnostics"
            unrelated_directory.mkdir()
            (unrelated_directory / "trace.json").write_bytes(b"ignore-me-too")

            checkpoint_inside = root / "private-user-checkpoint-name.pt"
            checkpoint_inside.write_bytes(b"same")
            reli = reli_storage_footprint(
                bundle_root=bundle,
                sae_artifacts=(checkpoint_inside,),
            )
            expected_reli_bytes = (
                sum(len(payload) for payload in bundle_metadata.values())
                + len(b"posting")
                + len(b"codes")
                + len(b"same")
            )
            self.assertEqual(reli.serialized_bytes, expected_reli_bytes)
            self.assertEqual(len(reli.components), 7)
            component_names = {
                component.name for component in reli.components
            }
            self.assertIn("shared_sae/00", component_names)
            self.assertFalse(
                any(
                    "private-user-checkpoint-name.pt" in name
                    for name in component_names
                )
            )
            self.assertFalse(
                any("training_notes.txt" in name for name in component_names)
            )
            self.assertFalse(
                any("diagnostics" in name for name in component_names)
            )
            self.assertEqual(
                stored_dense_storage_components(
                    store,  # type: ignore[arg-type]
                    bundle_root=index_root,
                    sae_artifacts=(checkpoint,),
                ),
                stored.components,
            )
            self.assertEqual(
                reli_storage_components(
                    bundle_root=bundle,
                    sae_artifacts=(checkpoint_inside,),
                ),
                reli.components,
            )

            duplicate = StorageComponent(
                name="duplicate",
                serialized_bytes=3,
                _dedup_identity=checkpoint.resolve().as_posix(),
            )
            merged = merge_storage_components(
                (duplicate,),
                (duplicate,),
            )
            self.assertEqual(merged.serialized_bytes, 3)
            self.assertEqual(len(merged.components), 1)
            self.assertNotIn(
                checkpoint.resolve().as_posix(),
                str(merged.to_records()),
            )


if __name__ == "__main__":
    unittest.main()
