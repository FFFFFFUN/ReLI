from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from reli.data.evaluation_datasets import (
    DatasetIdentity,
    DatasetValidationError,
    MiraclVisionEnglishDataset,
    RetrievalDataset,
    ViDoReBEIRDataset,
)
from reli.data.records import PageRecord, QueryRecord, RelevanceJudgment


class _ColumnDataset:
    def __init__(self, rows, *, fingerprint=None):
        self._rows = list(rows)
        self.column_names = list(self._rows[0]) if self._rows else []
        self._fingerprint = fingerprint
        self.column_reads = []
        self.row_iterations = 0

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, key):
        if isinstance(key, str):
            self.column_reads.append(key)
            return [row[key] for row in self._rows]
        return self._rows[key]

    def __iter__(self):
        self.row_iterations += 1
        return iter(self._rows)


def _beir_sources():
    corpus = _ColumnDataset(
        [
            {"_id": "p1", "image": "image-one"},
            {"_id": "p2", "image": "image-two"},
        ],
        fingerprint="corpus-fingerprint",
    )
    queries = _ColumnDataset(
        [
            {"_id": "q1", "text": "first query"},
            {"_id": "q2", "text": "second query"},
        ],
        fingerprint="query-fingerprint",
    )
    qrels = _ColumnDataset(
        [
            {"query-id": "q1", "corpus-id": "p2", "score": 2},
            {"query-id": "q2", "corpus-id": "p1", "score": 1},
        ],
        fingerprint="qrels-fingerprint",
    )
    return corpus, queries, qrels


class _FakeColumn:
    def __init__(self, values):
        self._values = list(values)

    def to_pylist(self):
        return list(self._values)


class _FakeTable:
    def __init__(self, rows):
        self._rows = list(rows)

    def __getitem__(self, key):
        if not self._rows or key not in self._rows[0]:
            raise KeyError(key)
        return _FakeColumn(row[key] for row in self._rows)


class _RowGroupMetadata:
    def __init__(self, count):
        self.num_rows = count


class _ParquetMetadata:
    def __init__(self, groups):
        self._groups = groups

    def row_group(self, index):
        return _RowGroupMetadata(len(self._groups[index]))


class _FakeParquetFile:
    def __init__(self, groups):
        self.groups = [list(group) for group in groups]
        self.num_row_groups = len(self.groups)
        self.metadata = _ParquetMetadata(self.groups)
        self.read_calls = []

    def read_row_group(self, index, *, columns):
        self.read_calls.append((index, tuple(columns)))
        return _FakeTable(
            [
                {column: row[column] for column in columns}
                for row in self.groups[index]
            ]
        )


class _FakeParquet:
    def __init__(self, *, corpus, image_names, image_groups, queries, qrels):
        self.tables = {
            "corpus.parquet": list(corpus),
            "images.parquet": list(image_names),
            "queries.parquet": list(queries),
            "qrels.parquet": list(qrels),
        }
        self.image_file = _FakeParquetFile(image_groups)
        self.read_table_calls = []

    def read_table(self, path, *, columns, memory_map):
        self.read_table_calls.append(
            (Path(path).name, tuple(columns), bool(memory_map))
        )
        rows = self.tables[Path(path).name]
        return _FakeTable(
            [{column: row[column] for column in columns} for row in rows]
        )

    def ParquetFile(self, path, *, memory_map):
        if Path(path).name != "images.parquet" or not memory_map:
            raise AssertionError((path, memory_map))
        return self.image_file


def _miracl_parquet(*, mismatched_image=False, unknown_qrel=False):
    second_image = "wrong.png" if mismatched_image else "b.png"
    qrel_page = "missing" if unknown_qrel else "p2"
    return _FakeParquet(
        corpus=[
            {"_id": "p1", "image_id": "a.png"},
            {"_id": "p2", "image_id": "b.png"},
        ],
        image_names=[
            {"file_name": "a.png"},
            {"file_name": second_image},
        ],
        image_groups=[
            [{"file_name": "a.png", "image": {"bytes": b"a", "path": None}}],
            [{"file_name": "b.png", "image": {"bytes": b"b", "path": None}}],
        ],
        queries=[{"_id": "q1", "text": "visual query"}],
        qrels=[
            {"query-id": "q1", "corpus-id": qrel_page, "score": 1}
        ],
    )


class DatasetIdentityTest(unittest.TestCase):
    def test_identity_contains_only_public_fields(self):
        identity = DatasetIdentity(
            id="vidore/benchmark",
            split="test",
            revision="0123456789abcdef",
            fingerprint="fingerprint",
        )
        self.assertEqual(
            identity.to_dict(),
            {
                "kind": "custom",
                "id": "vidore/benchmark",
                "split": "test",
                "revision": "0123456789abcdef",
                "fingerprint": "fingerprint",
            },
        )
        with self.assertRaisesRegex(DatasetValidationError, "local path"):
            DatasetIdentity(id="/data/private", split="test", revision="rev")
        with self.assertRaisesRegex(DatasetValidationError, "revision or fingerprint"):
            DatasetIdentity(id="vidore/benchmark", split="test")


class ViDoReBEIRDatasetTest(unittest.TestCase):
    def test_unified_interface_and_records(self):
        corpus, queries, qrels = _beir_sources()
        dataset = ViDoReBEIRDataset(
            corpus=corpus,
            queries=queries,
            qrels=qrels,
            dataset_id="vidore/example",
            split="test",
            fingerprint="public-fingerprint",
        )
        self.assertIsInstance(dataset, RetrievalDataset)
        self.assertEqual(
            list(dataset.iter_pages()),
            [
                PageRecord("p1", "image-one"),
                PageRecord("p2", "image-two"),
            ],
        )
        self.assertEqual(
            list(dataset.iter_queries()),
            [
                QueryRecord("q1", "first query"),
                QueryRecord("q2", "second query"),
            ],
        )
        self.assertEqual(
            list(dataset.iter_qrels()),
            [
                RelevanceJudgment("q1", "p2", 2),
                RelevanceJudgment("q2", "p1", 1),
            ],
        )

    def test_strict_string_ids_and_qrels_validation(self):
        corpus, queries, qrels = _beir_sources()
        bad_corpus = _ColumnDataset(
            [{"_id": 1, "image": "image"}], fingerprint="bad"
        )
        with self.assertRaisesRegex(DatasetValidationError, "string ID"):
            ViDoReBEIRDataset(
                corpus=bad_corpus,
                queries=queries,
                qrels=qrels,
                dataset_id="vidore/example",
                revision="rev",
            )

        unknown_qrels = _ColumnDataset(
            [{"query-id": "q1", "corpus-id": "missing", "score": 1}]
        )
        with self.assertRaisesRegex(DatasetValidationError, "unknown IDs"):
            ViDoReBEIRDataset(
                corpus=corpus,
                queries=queries,
                qrels=unknown_qrels,
                dataset_id="vidore/example",
                revision="rev",
            )

        duplicate_qrels = _ColumnDataset(
            [
                {"query-id": "q1", "corpus-id": "p1", "score": 1},
                {"query-id": "q1", "corpus-id": "p1", "score": 2},
            ]
        )
        with self.assertRaisesRegex(DatasetValidationError, "duplicate"):
            ViDoReBEIRDataset(
                corpus=corpus,
                queries=queries,
                qrels=duplicate_qrels,
                dataset_id="vidore/example",
                revision="rev",
            )

        boolean_qrels = _ColumnDataset(
            [{"query-id": "q1", "corpus-id": "p1", "score": True}]
        )
        with self.assertRaisesRegex(DatasetValidationError, "integer"):
            ViDoReBEIRDataset(
                corpus=corpus,
                queries=queries,
                qrels=boolean_qrels,
                dataset_id="vidore/example",
                revision="rev",
            )

    def test_huggingface_factory_is_offline_mockable_and_fingerprinted(self):
        corpus, queries, qrels = _beir_sources()
        sources = {"corpus": corpus, "queries": queries, "qrels": qrels}
        calls = []

        def load_dataset(dataset_id, config, **kwargs):
            calls.append((dataset_id, config, kwargs))
            return sources[config]

        datasets_module = types.ModuleType("datasets")
        datasets_module.load_dataset = load_dataset
        with mock.patch.dict(sys.modules, {"datasets": datasets_module}):
            dataset = ViDoReBEIRDataset.from_huggingface(
                "vidore/example",
                split="test",
                revision="public-revision",
            )

        self.assertEqual(
            [call[1] for call in calls], ["corpus", "queries", "qrels"]
        )
        self.assertTrue(
            all(call[2] == {"split": "test", "revision": "public-revision"} for call in calls)
        )
        self.assertEqual(dataset.identity.revision, "public-revision")
        self.assertEqual(len(dataset.identity.fingerprint), 64)


class MiraclVisionEnglishDatasetTest(unittest.TestCase):
    def _root(self, temporary):
        root = Path(temporary)
        for filename in MiraclVisionEnglishDataset._FILENAMES.values():
            (root / filename).touch()
        return root

    def test_pages_are_decoded_sequentially_by_row_group(self):
        parquet = _miracl_parquet()
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch(
                "reli.data.evaluation_datasets._import_parquet",
                return_value=parquet,
            ):
                dataset = MiraclVisionEnglishDataset(
                    self._root(temporary),
                    revision="public-revision",
                )

            self.assertEqual(parquet.image_file.read_calls, [])
            image_metadata_reads = [
                call
                for call in parquet.read_table_calls
                if call[0] == "images.parquet"
            ]
            self.assertEqual(
                image_metadata_reads,
                [("images.parquet", ("file_name",), True)],
            )
            self.assertNotIn(
                "image",
                dataset.identity.to_dict(),
            )

            with mock.patch(
                "reli.data.evaluation_datasets._decode_miracl_image",
                side_effect=lambda value: f"decoded:{value['bytes'].decode()}",
            ):
                pages = dataset.iter_pages()
                first = next(pages)
                self.assertEqual(first, PageRecord("p1", "decoded:a"))
                self.assertEqual(
                    parquet.image_file.read_calls,
                    [(0, ("file_name", "image"))],
                )
                second = next(pages)
                self.assertEqual(second, PageRecord("p2", "decoded:b"))
                with self.assertRaises(StopIteration):
                    next(pages)

            self.assertEqual(
                list(dataset.iter_queries()),
                [QueryRecord("q1", "visual query")],
            )
            self.assertEqual(
                list(dataset.iter_qrels()),
                [RelevanceJudgment("q1", "p2", 1)],
            )
            self.assertEqual(
                set(dataset.identity.to_dict()),
                {"kind", "id", "split", "revision", "fingerprint"},
            )
            self.assertNotIn(str(temporary), repr(dataset.identity.to_dict()))

    def test_parquet_fingerprint_is_content_bound_and_portable(self):
        with (
            tempfile.TemporaryDirectory() as first_temporary,
            tempfile.TemporaryDirectory() as second_temporary,
        ):
            first_root = self._root(first_temporary)
            second_root = self._root(second_temporary)
            for filename in MiraclVisionEnglishDataset._FILENAMES.values():
                (first_root / filename).write_bytes(filename.encode("utf-8"))
                (second_root / filename).write_bytes(filename.encode("utf-8"))

            with mock.patch(
                "reli.data.evaluation_datasets._import_parquet",
                return_value=_miracl_parquet(),
            ):
                first = MiraclVisionEnglishDataset(
                    first_root,
                    revision="public-revision",
                )
            with mock.patch(
                "reli.data.evaluation_datasets._import_parquet",
                return_value=_miracl_parquet(),
            ):
                second = MiraclVisionEnglishDataset(
                    second_root,
                    revision="public-revision",
                )

            self.assertEqual(
                first.identity.fingerprint,
                second.identity.fingerprint,
            )

            (second_root / "queries.parquet").write_bytes(b"changed queries")
            with mock.patch(
                "reli.data.evaluation_datasets._import_parquet",
                return_value=_miracl_parquet(),
            ):
                changed = MiraclVisionEnglishDataset(
                    second_root,
                    revision="public-revision",
                )

        self.assertNotEqual(
            first.identity.fingerprint,
            changed.identity.fingerprint,
        )

    def test_metadata_alignment_and_qrels_fail_closed_before_image_decode(self):
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch(
                "reli.data.evaluation_datasets._import_parquet",
                return_value=_miracl_parquet(mismatched_image=True),
            ):
                with self.assertRaisesRegex(
                    DatasetValidationError, "page/image identity mismatch"
                ):
                    MiraclVisionEnglishDataset(
                        self._root(temporary),
                        revision="public-revision",
                    )

        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch(
                "reli.data.evaluation_datasets._import_parquet",
                return_value=_miracl_parquet(unknown_qrel=True),
            ):
                with self.assertRaisesRegex(DatasetValidationError, "unknown IDs"):
                    MiraclVisionEnglishDataset(
                        self._root(temporary),
                        revision="public-revision",
                    )

    def test_non_english_split_is_rejected(self):
        with self.assertRaisesRegex(DatasetValidationError, "only the English"):
            MiraclVisionEnglishDataset(
                ".",
                split="fr",
                revision="public-revision",
            )


if __name__ == "__main__":
    unittest.main()
