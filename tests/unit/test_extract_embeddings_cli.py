from __future__ import annotations

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from reli.cli.extract_embeddings import (
    ExtractionCommandError,
    _evaluation_dataset,
    _local_vidore_dataset,
    run_extract_embeddings,
)
from reli.data.extraction import ExtractionOptions
from reli.data.extraction_config import (
    BackboneExtractionConfig,
    EvaluationDatasetConfig,
    ExtractEmbeddingsConfig,
)


def _evaluation_config(kind: str = "vidore") -> ExtractEmbeddingsConfig:
    return ExtractEmbeddingsConfig(
        schema="reli.extract.v1",
        artifact_type="evaluation",
        dataset=EvaluationDatasetConfig(
            kind=kind,
            id=(
                "nvidia/miracl-vision"
                if kind == "miracl_vision"
                else "vidore/example"
            ),
            split="en" if kind == "miracl_vision" else "test",
            revision="dataset-revision",
        ),
        backbone=BackboneExtractionConfig(
            key="colqwen25",
            model_id="vidore/colqwen2.5-v0.2",
            revision="model-revision",
            page_token_mode="all_valid",
            use_fast=True,
            attention_impl="sdpa",
            max_num_visual_tokens=1280,
        ),
        options=ExtractionOptions(
            page_batch_size=2,
            query_batch_size=16,
            tokens_per_shard=1000,
            page_token_mode="all_valid",
        ),
    )


class ExtractEmbeddingsCLITest(unittest.TestCase):
    def test_local_vidore_identity_uses_all_loaded_fingerprints(self) -> None:
        class LocalDataset:
            def __init__(self, rows, fingerprint):
                self._rows = list(rows)
                self._fingerprint = fingerprint
                self.column_names = list(self._rows[0])

            def __len__(self):
                return len(self._rows)

            def __getitem__(self, key):
                if isinstance(key, str):
                    return [row[key] for row in self._rows]
                return self._rows[key]

            def __iter__(self):
                return iter(self._rows)

        sources = {
            "corpus": LocalDataset(
                [{"_id": "p1", "image": object()}],
                "corpus-fingerprint",
            ),
            "queries": LocalDataset(
                [{"_id": "q1", "text": "query"}],
                "query-fingerprint",
            ),
            "qrels": LocalDataset(
                [{"query-id": "q1", "corpus-id": "p1", "score": 1}],
                "qrels-fingerprint",
            ),
        }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in sources:
                (root / name).mkdir()

            def load_from_disk(path):
                return sources[Path(path).name]

            with patch(
                "reli.cli.extract_embeddings._import_datasets",
                return_value=(MagicMock(), load_from_disk),
            ):
                first = _local_vidore_dataset(root, _evaluation_config().dataset)
                sources["queries"]._fingerprint = "changed-query-fingerprint"
                second = _local_vidore_dataset(root, _evaluation_config().dataset)

        self.assertIsNotNone(first.identity.fingerprint)
        self.assertNotEqual(
            first.identity.fingerprint,
            second.identity.fingerprint,
        )

    def test_miracl_requires_local_parquet_root(self) -> None:
        with self.assertRaisesRegex(
            ExtractionCommandError,
            "requires --data-dir",
        ):
            _evaluation_dataset(
                _evaluation_config("miracl_vision").dataset,
                data_dir=None,
                cache_dir=None,
            )

    def test_vidore_hub_loader_receives_identity_and_cache(self) -> None:
        sentinel = object()
        dataset = _evaluation_config().dataset
        with patch(
            "reli.cli.extract_embeddings.ViDoReBEIRDataset.from_huggingface",
            return_value=sentinel,
        ) as load:
            result = _evaluation_dataset(
                dataset,
                data_dir=None,
                cache_dir=Path(".cache/huggingface"),
            )
        self.assertIs(result, sentinel)
        load.assert_called_once_with(
            "vidore/example",
            split="test",
            revision="dataset-revision",
            cache_dir=Path(".cache/huggingface"),
        )

    def test_run_builds_frozen_adapter_and_dispatches(self) -> None:
        config = _evaluation_config()
        adapter = object()
        dataset = object()
        manifest = SimpleNamespace(
            schema="reli.embedding.v1",
            artifact_type="evaluation",
            semantic_config_hash="abc123",
            counts={"pages": 2, "queries": 1},
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = Namespace(
                config=root / "extract.yaml",
                output_dir=root / "artifact",
                data_dir=None,
                cache_dir=root / "cache",
                device="cuda:1",
                resume=True,
            )
            with (
                patch(
                    "reli.cli.extract_embeddings.load_extraction_config",
                    return_value=config,
                ),
                patch(
                    "reli.cli.extract_embeddings.build_adapter",
                    return_value=adapter,
                ) as build,
                patch(
                    "reli.cli.extract_embeddings._evaluation_dataset",
                    return_value=dataset,
                ),
                patch(
                    "reli.cli.extract_embeddings.extract_evaluation_embeddings",
                    return_value=manifest,
                ) as extract,
            ):
                self.assertEqual(run_extract_embeddings(args), 0)

        build.assert_called_once_with(
            "colqwen25",
            model_id="vidore/colqwen2.5-v0.2",
            revision="model-revision",
            device="cuda:1",
            use_fast=True,
            attention_impl="sdpa",
            max_num_visual_tokens=1280,
        )
        extract.assert_called_once_with(
            dataset,
            adapter,
            output_dir=args.output_dir,
            options=config.options,
            resume=True,
        )

    def test_local_vidore_layout_error_is_actionable(self) -> None:
        dataset = _evaluation_config().dataset
        with tempfile.TemporaryDirectory() as temporary:
            with patch(
                "reli.cli.extract_embeddings._import_datasets",
                return_value=(MagicMock(), MagicMock()),
            ):
                with self.assertRaisesRegex(
                    ExtractionCommandError,
                    "corpus, queries, and qrels",
                ):
                    _evaluation_dataset(
                        dataset,
                        data_dir=Path(temporary),
                        cache_dir=None,
                    )


if __name__ == "__main__":
    unittest.main()
