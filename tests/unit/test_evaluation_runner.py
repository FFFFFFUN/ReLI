from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from reli.evaluation.config import (
    EVALUATION_SCHEMA,
    parse_evaluation_config,
)
from reli.evaluation.runner import (
    _DatasetEvaluation,
    _DatasetResources,
    _evaluate_dataset,
    _prepare_serving_identity,
    _resolve_artifact_subdir,
    _runtime_paths,
    _validate_index_expectation,
    run_evaluation,
)
from reli.evaluation.sampling import build_latency_sample_manifest
from reli.evaluation.systems import (
    StorageComponent,
    StorageFootprint,
    SystemSearchResult,
)


def _config(system: str = "uncompressed"):
    payload = {
        "schema": EVALUATION_SCHEMA,
        "system": system,
        "backbone": "colqwen25",
        "suite": "vidore_v1",
        "datasets": [
            {
                "name": "toy",
                "artifact_subdir": "vidore_v1/toy",
            }
        ],
        "retrieval": {
            "candidate_budget": 2,
            "query_feature_budget": 2,
            "page_batch_size": 2,
            "reconstruction_chunk_tokens": 16,
            "reconstruction_backend": "torch",
            "rank_limit": 5,
        },
        "latency": {
            "query_limit": 2,
            "warmup_limit": 1,
            "selection_seed": 42,
            "repeat_seeds": [11, 12, 13],
        },
    }
    if system in {"reli", "stored_dense"}:
        payload["index"] = {
            "access_budget": 8,
            "recovery_budget": 16,
            "page_feature_budget": 1500,
            "aggregation": {"pooling": "sum_log1p"},
            "bm25": {"k1": 1.5, "b": 0.75},
        }
    return parse_evaluation_config(payload)


class _Reader:
    def __init__(self, query_ids=("q1", "q2", "q3", "q4")) -> None:
        self.query_ids = tuple(query_ids)
        self.page_ids = tuple(f"p{i}" for i in range(1, 6))
        self.search_count = lambda: 0
        self.closed = False

    def load_query(self, query_id: str) -> torch.Tensor:
        index = int(query_id[1:])
        return torch.tensor([[float(index), 1.0]])

    @property
    def qrels(self):
        if self.search_count() < 7:
            raise AssertionError("qrels were consulted inside latency setup")
        return {
            query_id: {f"p{query_id[1:]}": 1}
            for query_id in self.query_ids
        }

    def close(self) -> None:
        self.closed = True


class _System:
    def __init__(self) -> None:
        self.prepare_count = 0
        self.search_count = 0
        self.closed = False

    def prepare_query(self, query: torch.Tensor) -> torch.Tensor:
        self.prepare_count += 1
        return query.contiguous()

    def search_prepared(
        self,
        query: torch.Tensor,
        *,
        rank_limit: int | None = None,
    ) -> SystemSearchResult:
        self.search_count += 1
        index = int(query[0, 0].item())
        relevant = f"p{index}"
        ranking = (relevant,) + tuple(
            page_id
            for page_id in ("p5", "p4", "p3", "p2", "p1")
            if page_id != relevant
        )
        return SystemSearchResult(
            ranked_page_ids=ranking[:rank_limit],
            ranked_scores=tuple(
                float(5 - position)
                for position in range(len(ranking[:rank_limit]))
            ),
            candidate_page_ids=("p1", "p2"),
        )

    def close(self) -> None:
        self.closed = True


class EvaluationRunnerTest(unittest.TestCase):
    def test_index_bundle_must_match_every_configured_index_field(self) -> None:
        config = _config("reli")
        expected = config.index
        assert expected is not None
        base = {
            "access_budget": expected.access_budget,
            "recovery_budget": expected.recovery_budget,
            "page_feature_budget": expected.page_feature_budget,
            "aggregation": SimpleNamespace(
                pooling=expected.aggregation.pooling
            ),
            "bm25": SimpleNamespace(
                k1=expected.bm25.k1,
                b=expected.bm25.b,
            ),
        }
        _validate_index_expectation(config, SimpleNamespace(**base))

        mismatches = {
            "access_budget": 4,
            "recovery_budget": 32,
            "page_feature_budget": 1000,
            "aggregation": SimpleNamespace(pooling="max"),
            "bm25_k1": SimpleNamespace(k1=2.0, b=0.75),
            "bm25_b": SimpleNamespace(k1=1.5, b=0.5),
        }
        for field, value in mismatches.items():
            observed = dict(base)
            if field.startswith("bm25_"):
                observed["bm25"] = value
                expected_message = field.replace("_", ".", 1)
            else:
                observed[field] = value
                expected_message = (
                    "aggregation.pooling"
                    if field == "aggregation"
                    else field
                )
            with self.subTest(field=field):
                with self.assertRaisesRegex(
                    ValueError,
                    expected_message,
                ):
                    _validate_index_expectation(
                        config,
                        SimpleNamespace(**observed),
                    )

    def test_existing_serving_artifact_does_not_require_checkpoint(self) -> None:
        config = _config("reli")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embeddings = root / "embeddings"
            indexes = root / "indexes"
            serving = root / "serving"
            for directory in (embeddings, indexes, serving):
                directory.mkdir()
            paths = _runtime_paths(
                config,
                embedding_root=embeddings,
                output_dir=root / "results",
                index_root=indexes,
                checkpoint=None,
                serving_state_root=serving,
                dense_store_root=None,
            )
            artifact = SimpleNamespace(
                backbone_key=config.backbone,
                artifact_identity="1" * 64,
                checkpoint_sha256="2" * 64,
                input_dim=128,
                dictionary_size=16_384,
            )
            with (
                patch(
                    "reli.evaluation.runner.load_sae_serving_artifact",
                    return_value=artifact,
                ) as load,
                patch(
                    "reli.evaluation.runner.export_sae_serving_artifact"
                ) as export,
            ):
                identity = _prepare_serving_identity(config, paths)
            self.assertIsNotNone(identity)
            self.assertEqual(identity.artifact_identity, "1" * 64)
            export.assert_not_called()
            self.assertIsNone(load.call_args.kwargs["expected_checkpoint"])

    def test_missing_serving_artifact_requires_checkpoint(self) -> None:
        config = _config("reli")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embeddings = root / "embeddings"
            indexes = root / "indexes"
            embeddings.mkdir()
            indexes.mkdir()
            paths = _runtime_paths(
                config,
                embedding_root=embeddings,
                output_dir=root / "results",
                index_root=indexes,
                checkpoint=None,
                serving_state_root=root / "missing-serving",
                dense_store_root=None,
            )
            with self.assertRaisesRegex(
                ValueError,
                "checkpoint is required to create",
            ):
                _prepare_serving_identity(config, paths)

    def test_optional_checkpoint_mismatch_is_rejected(self) -> None:
        config = _config("reli")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embeddings = root / "embeddings"
            indexes = root / "indexes"
            serving = root / "serving"
            checkpoint = root / "wrong.pt"
            for directory in (embeddings, indexes, serving):
                directory.mkdir()
            checkpoint.write_bytes(b"wrong")
            paths = _runtime_paths(
                config,
                embedding_root=embeddings,
                output_dir=root / "results",
                index_root=indexes,
                checkpoint=checkpoint,
                serving_state_root=serving,
                dense_store_root=None,
            )
            with patch(
                "reli.evaluation.runner.load_sae_serving_artifact",
                side_effect=ValueError("checkpoint mismatch"),
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "checkpoint mismatch",
                ):
                    _prepare_serving_identity(config, paths)

    def test_latency_precedes_qrels_and_quality_uses_all_queries(self) -> None:
        config = _config()
        dataset = config.datasets[0]
        sample = build_latency_sample_manifest(
            ("q1", "q2", "q3", "q4"),
            suite=config.suite,
            dataset=dataset.name,
            query_limit=2,
            warmup_limit=1,
            selection_seed=42,
            repeat_seeds=(11, 12, 13),
        )
        reader = _Reader()
        system = _System()
        reader.search_count = lambda: system.search_count
        clock_values = iter(
            value
            for index in range(6)
            for value in (float(index), float(index) + 0.001)
        )
        synchronizations: list[None] = []

        result = _evaluate_dataset(
            config,
            dataset,
            reader,  # type: ignore[arg-type]
            system,  # type: ignore[arg-type]
            sample,
            device=torch.device("cpu"),
            clock=lambda: next(clock_values),
            synchronize=lambda: synchronizations.append(None),
        )

        self.assertEqual(system.prepare_count, 4)
        self.assertEqual(system.search_count, 1 + (2 * 3) + 4)
        self.assertEqual(len(synchronizations), 13)
        self.assertEqual(result.quality_query_count, 4)
        self.assertEqual(result.latency_query_count, 2)
        self.assertAlmostEqual(result.quality, 100.0)
        for latency_ms in result.latency_by_repeat:
            self.assertAlmostEqual(latency_ms, 1.0)
        self.assertEqual(
            sum(
                row["record_type"] == "latency"
                for row in result.per_query
            ),
            6,
        )
        self.assertEqual(
            sum(
                row["record_type"] == "quality"
                for row in result.per_query
            ),
            4,
        )

    def test_runtime_subdirectory_cannot_escape_through_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            root = parent / "root"
            outside = parent / "outside"
            root.mkdir()
            outside.mkdir()
            link = root / "linked"
            try:
                link.symlink_to(outside, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks are unavailable")
            with self.assertRaisesRegex(ValueError, "escapes"):
                _resolve_artifact_subdir(root, "linked/artifact")

    def test_run_closes_system_and_reader_when_evaluation_fails(self) -> None:
        config = _config()
        sample = build_latency_sample_manifest(
            ("q1", "q2", "q3"),
            suite=config.suite,
            dataset="toy",
            query_limit=2,
            warmup_limit=1,
            selection_seed=42,
            repeat_seeds=(11, 12, 13),
        )
        system = _System()
        reader = _Reader(("q1", "q2", "q3"))
        resource = _DatasetResources(
            dataset=config.datasets[0],
            embedding_path=Path("unused"),
            index_path=None,
            dense_store_path=Path("unused"),
            sample=sample,
            identities={"embeddings:toy": "1" * 64},
        )
        footprint = StorageFootprint(
            (
                StorageComponent(
                    name="dense/payload",
                    serialized_bytes=10,
                    logical_bytes=8,
                    _dedup_identity="payload",
                ),
            )
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embedding_root = root / "embeddings"
            embedding_root.mkdir()
            with (
                patch(
                    "reli.evaluation.runner._prepare_resources",
                    return_value=(
                        (resource,),
                        {"embeddings:toy": "1" * 64},
                    ),
                ),
                patch(
                    "reli.evaluation.runner.ShardedEmbeddingReader",
                    return_value=reader,
                ),
                patch("reli.evaluation.runner._validate_embedding_reader"),
                patch(
                    "reli.evaluation.runner._open_system",
                    return_value=(system, footprint),
                ),
                patch(
                    "reli.evaluation.runner._evaluate_dataset",
                    side_effect=RuntimeError("search failed"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "search failed"):
                    run_evaluation(
                        config,
                        embedding_root=embedding_root,
                        dense_store_root=root / "dense",
                        output_dir=root / "results",
                        device="cpu",
                    )
        self.assertTrue(system.closed)
        self.assertTrue(reader.closed)

    def test_mocked_run_writes_storage_and_aggregate_artifact(self) -> None:
        config = _config()
        sample = build_latency_sample_manifest(
            ("q1", "q2", "q3"),
            suite=config.suite,
            dataset="toy",
            query_limit=2,
            warmup_limit=1,
            selection_seed=42,
            repeat_seeds=(11, 12, 13),
        )
        resource = _DatasetResources(
            dataset=config.datasets[0],
            embedding_path=Path("unused"),
            index_path=None,
            dense_store_path=Path("unused"),
            sample=sample,
            identities={"embeddings:toy": "1" * 64},
        )
        measured = _DatasetEvaluation(
            per_query=(
                {
                    "record_type": "quality",
                    "system": "uncompressed",
                    "suite": "vidore_v1",
                    "dataset": "toy",
                    "query_id": "q1",
                    "repeat_index": None,
                    "repeat_seed": None,
                    "order_index": None,
                    "ndcg_at_5": 90.0,
                    "latency_ms": None,
                    "rank_count": 5,
                    "candidate_count": 0,
                },
            ),
            per_dataset=(
                {
                    "record_type": "quality",
                    "system": "uncompressed",
                    "suite": "vidore_v1",
                    "dataset": "toy",
                    "repeat_index": None,
                    "repeat_seed": None,
                    "query_count": 3,
                    "ndcg_at_5": 90.0,
                    "latency_ms": None,
                    "serialized_bytes": None,
                    "logical_bytes": None,
                },
            ),
            latency_by_repeat=(3.0, 2.0, 4.0),
            quality=90.0,
            quality_query_count=3,
            latency_query_count=2,
        )
        system = _System()
        reader = _Reader(("q1", "q2", "q3"))
        footprint = StorageFootprint(
            (
                StorageComponent(
                    name="dense/payload",
                    serialized_bytes=10,
                    logical_bytes=8,
                    _dedup_identity="payload",
                ),
            )
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embedding_root = root / "embeddings"
            embedding_root.mkdir()
            with (
                patch(
                    "reli.evaluation.runner._prepare_resources",
                    return_value=(
                        (resource,),
                        {"embeddings:toy": "1" * 64},
                    ),
                ),
                patch(
                    "reli.evaluation.runner.ShardedEmbeddingReader",
                    return_value=reader,
                ),
                patch("reli.evaluation.runner._validate_embedding_reader"),
                patch(
                    "reli.evaluation.runner._open_system",
                    return_value=(system, footprint),
                ),
                patch(
                    "reli.evaluation.runner._evaluate_dataset",
                    return_value=measured,
                ),
            ):
                result = run_evaluation(
                    config,
                    embedding_root=embedding_root,
                    dense_store_root=root / "dense",
                    output_dir=root / "results",
                    device="cpu",
                )
            aggregate = result.tables["aggregate"][0]
            self.assertEqual(aggregate["ndcg_at_5"], 90.0)
            self.assertEqual(aggregate["latency_ms"], 3.0)
            self.assertEqual(aggregate["serialized_bytes"], 10)
            self.assertEqual(aggregate["logical_bytes"], 8)
            self.assertEqual(aggregate["device_type"], "cpu")
            self.assertEqual(len(aggregate["execution_identity"]), 64)
            self.assertEqual(len(result.tables["storage"]), 1)

    def test_suite_storage_sums_corpora_and_deduplicates_shared_state(
        self,
    ) -> None:
        payload = _config().to_dict()
        payload["datasets"].append(
            {
                "name": "toy2",
                "artifact_subdir": "vidore_v1/toy2",
            }
        )
        config = parse_evaluation_config(payload)
        samples = tuple(
            build_latency_sample_manifest(
                ("q1", "q2", "q3"),
                suite=config.suite,
                dataset=dataset.name,
                query_limit=2,
                warmup_limit=1,
                selection_seed=42,
                repeat_seeds=(11, 12, 13),
            )
            for dataset in config.datasets
        )
        resources = tuple(
            _DatasetResources(
                dataset=dataset,
                embedding_path=Path(f"unused-{index}"),
                index_path=None,
                dense_store_path=Path(f"unused-dense-{index}"),
                sample=samples[index],
                identities={
                    f"embeddings:{dataset.name}": f"{index + 1}" * 64
                },
            )
            for index, dataset in enumerate(config.datasets)
        )

        def measured(dataset: str, quality: float) -> _DatasetEvaluation:
            return _DatasetEvaluation(
                per_query=(
                    {
                        "record_type": "quality",
                        "system": "uncompressed",
                        "suite": "vidore_v1",
                        "dataset": dataset,
                        "query_id": "q1",
                        "repeat_index": None,
                        "repeat_seed": None,
                        "order_index": None,
                        "ndcg_at_5": quality,
                        "latency_ms": None,
                        "rank_count": 5,
                        "candidate_count": 0,
                    },
                ),
                per_dataset=(),
                latency_by_repeat=(3.0, 2.0, 4.0),
                quality=quality,
                quality_query_count=3,
                latency_query_count=2,
            )

        shared = StorageComponent(
            name="shared_sae/00/state.pt",
            serialized_bytes=3,
            _dedup_identity="shared",
        )
        footprints = (
            StorageFootprint(
                (
                    StorageComponent(
                        name="dense/payload",
                        serialized_bytes=10,
                        logical_bytes=8,
                        _dedup_identity="corpus-1",
                    ),
                    shared,
                )
            ),
            StorageFootprint(
                (
                    StorageComponent(
                        name="dense/payload",
                        serialized_bytes=20,
                        logical_bytes=16,
                        _dedup_identity="corpus-2",
                    ),
                    shared,
                )
            ),
        )
        systems = (_System(), _System())
        readers = (
            _Reader(("q1", "q2", "q3")),
            _Reader(("q1", "q2", "q3")),
        )
        identities = {
            f"embeddings:{dataset.name}": f"{index + 1}" * 64
            for index, dataset in enumerate(config.datasets)
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embedding_root = root / "embeddings"
            embedding_root.mkdir()
            with (
                patch(
                    "reli.evaluation.runner._prepare_resources",
                    return_value=(resources, identities),
                ),
                patch(
                    "reli.evaluation.runner.ShardedEmbeddingReader",
                    side_effect=readers,
                ),
                patch("reli.evaluation.runner._validate_embedding_reader"),
                patch(
                    "reli.evaluation.runner._open_system",
                    side_effect=tuple(zip(systems, footprints)),
                ),
                patch(
                    "reli.evaluation.runner._evaluate_dataset",
                    side_effect=(
                        measured("toy", 90.0),
                        measured("toy2", 80.0),
                    ),
                ),
            ):
                result = run_evaluation(
                    config,
                    embedding_root=embedding_root,
                    dense_store_root=root / "dense",
                    output_dir=root / "results",
                    device="cpu",
                )
        aggregate = result.tables["aggregate"][0]
        self.assertEqual(aggregate["serialized_bytes"], 33)
        self.assertEqual(aggregate["logical_bytes"], 24)
        self.assertEqual(aggregate["ndcg_at_5"], 85.0)


if __name__ == "__main__":
    unittest.main()
