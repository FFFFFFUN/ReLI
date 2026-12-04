from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from reli.data.sampling import build_sampling_plan
from reli.data.training_sources import (
    PUBLIC_TRAINING_DATASETS,
    TRAINING_SOURCES,
    TrainingSourceError,
    get_training_source,
    load_training_source,
)


class _FakeDataset:
    def __init__(self, rows, *, fingerprint: str | None = "fake-fingerprint"):
        self._rows = list(rows)
        self._fingerprint = fingerprint
        self.column_names = list(self._rows[0]) if self._rows else []

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, index):
        return self._rows[index]

    def filter(self, predicate):
        selected = [row for row in self._rows if predicate(row)]
        fingerprint = (
            f"{self._fingerprint}-filtered"
            if self._fingerprint is not None
            else None
        )
        return _FakeDataset(selected, fingerprint=fingerprint)


class TrainingSourcesTest(unittest.TestCase):
    def test_registry_matches_the_paper_training_mixture(self) -> None:
        expected = {
            "colpali__pdf": ("train", 8_000, None, "source", "pdf"),
            "colpali__docvqa": (
                "train",
                6_000,
                None,
                "source",
                "docvqa",
            ),
            "colpali__tatdqa": ("train", 5_000, None, "source", "tatdqa"),
            "colpali__infographic_vqa": (
                "train",
                5_000,
                None,
                "source",
                "Infographic-VQA",
            ),
            "colpali__arxiv_qa": (
                "train",
                5_000,
                None,
                "source",
                "arxiv_qa",
            ),
            "visrag_indomain__PlotQA": (
                "train",
                3_000,
                None,
                "source",
                "PlotQA",
            ),
            "visrag_indomain__ArxivQA": (
                "train",
                1_000,
                None,
                "source",
                "ArxivQA",
            ),
            "visrag_indomain__InfoVQA": (
                "train",
                1_000,
                None,
                "source",
                "InfoVQA",
            ),
            "visrag_indomain__MP-DocVQA": (
                "train",
                1_000,
                None,
                "source",
                "MP-DocVQA",
            ),
            "visrag_indomain__SlideVQA": (
                "train",
                4_000,
                None,
                "source",
                "SlideVQA",
            ),
            "visrag_indomain__ChartQA": (
                "train",
                2_000,
                None,
                "source",
                "ChartQA",
            ),
            "visrag_synthetic__NeurIPS": (
                "NeurIPS_Papers",
                1_000,
                None,
                None,
                None,
            ),
            "visrag_synthetic__Manuallib": (
                "Manuallib",
                5_000,
                None,
                None,
                None,
            ),
            "visrag_synthetic__Textbooks": (
                "Textbooks",
                4_000,
                None,
                None,
                None,
            ),
            "visrag_synthetic__ICML": (
                "ICML_Papers",
                1_000,
                None,
                None,
                None,
            ),
            "vdr__en": ("train", 3_000, "en", None, None),
        }
        self.assertEqual(
            {
                source.name: (
                    source.split,
                    source.page_quota,
                    source.config_name,
                    source.filter_column,
                    source.filter_value,
                )
                for source in TRAINING_SOURCES
            },
            expected,
        )
        self.assertEqual(len(TRAINING_SOURCES), 16)
        self.assertEqual(
            set(PUBLIC_TRAINING_DATASETS.values()),
            {
                "vidore/colpali_train_set",
                "openbmb/VisRAG-Ret-Train-In-domain-data",
                "openbmb/VisRAG-Ret-Train-Synthetic-data",
                "llamaindex/vdr-multilingual-train",
            },
        )

    def test_unknown_source_fails_closed(self) -> None:
        with self.assertRaisesRegex(KeyError, "Unknown ReLI training source"):
            get_training_source("not-a-paper-source")
        with self.assertRaisesRegex(KeyError, "Unknown ReLI training source"):
            load_training_source(
                "not-a-paper-source",
                load_dataset_fn=lambda *args, **kwargs: None,
            )

    def test_hub_loading_schema_override_and_sampling_compatibility(self) -> None:
        rows = _FakeDataset(
            [
                {
                    "kind": "pdf",
                    "question": "first",
                    "page_image": "page-a",
                },
                {
                    "kind": "other",
                    "question": "excluded",
                    "page_image": "page-b",
                },
                {
                    "kind": "pdf",
                    "question": "second",
                    "page_image": "page-c",
                },
            ]
        )
        calls = []

        def fake_load_dataset(dataset_id, **kwargs):
            calls.append((dataset_id, kwargs))
            return rows

        loaded = load_training_source(
            "colpali__pdf",
            revision="revision-1",
            query_column="question",
            image_column="page_image",
            source_filter=("kind", "pdf"),
            load_dataset_fn=fake_load_dataset,
        )
        self.assertEqual(
            calls,
            [
                (
                    "vidore/colpali_train_set",
                    {"split": "train", "revision": "revision-1"},
                )
            ],
        )
        self.assertEqual(len(loaded.rows), 2)
        self.assertEqual(loaded.identity.dataset_revision, "revision-1")
        self.assertEqual(
            loaded.identity.dataset_fingerprint,
            "fake-fingerprint-filtered",
        )
        self.assertEqual(loaded.identity.filter_column, "kind")
        self.assertNotIn("path", loaded.identity.to_dict())

        with patch(
            "reli.data.sampling.image_fingerprint",
            side_effect=lambda image: str(image),
        ):
            plan = build_sampling_plan(
                loaded.rows,
                seed=42,
                **loaded.sampling_kwargs(),
            )
        self.assertTrue(
            all(
                page.page_id.startswith("colpali__pdf:page:")
                for page in plan.pages
            )
        )
        self.assertTrue(
            all(
                query.query_id.startswith("colpali__pdf:query:")
                for query in plan.queries
            )
        )

    def test_local_loading_keeps_the_path_out_of_identity(self) -> None:
        calls = []
        rows = _FakeDataset(
            [{"query": "question", "image": object()}],
            fingerprint=None,
        )

        def fake_load_from_disk(path):
            calls.append(path)
            return {"train": rows}

        loaded = load_training_source(
            "vdr__en",
            local_path=Path("portable-local-copy"),
            revision="local-snapshot-1",
            load_from_disk_fn=fake_load_from_disk,
        )
        self.assertEqual(calls, ["portable-local-copy"])
        self.assertEqual(loaded.identity.config_name, "en")
        self.assertIsNone(loaded.identity.dataset_fingerprint)
        identity_text = repr(loaded.identity.to_dict())
        self.assertNotIn("portable-local-copy", identity_text)

    def test_source_without_revision_or_fingerprint_is_rejected(self) -> None:
        rows = _FakeDataset(
            [{"query": "question", "image": object()}],
            fingerprint=None,
        )
        with self.assertRaisesRegex(
            TrainingSourceError,
            "lacks both a dataset revision and fingerprint",
        ):
            load_training_source(
                "vdr__en",
                load_dataset_fn=lambda *args, **kwargs: rows,
            )


if __name__ == "__main__":
    unittest.main()
