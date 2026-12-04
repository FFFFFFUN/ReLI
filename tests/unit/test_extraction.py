from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from reli.backbones.base import FrozenVDRAdapter, PageEmbedding
from reli.data.extraction import (
    ExtractionOptions,
    _backbone_identity,
    extract_evaluation_embeddings,
    extract_training_embeddings,
)
from reli.data.readers import ShardedEmbeddingReader
from reli.data.records import PageRecord, QueryRecord, RelevanceJudgment
from reli.data.sampling import SampledPage, SampledQuery, SamplingPlan
from reli.data.training_sources import (
    LoadedTrainingSource,
    TrainingDatasetIdentity,
)


class _FakeModel:
    config = type("Config", (), {"_commit_hash": "resolved-model-revision"})()

    def eval(self):
        return self

    def requires_grad_(self, value):
        return self


class _FakeAdapter(FrozenVDRAdapter):
    model_key = "fake"

    def __init__(self):
        super().__init__(
            model_id="example/model",
            revision="main",
            device="cpu",
            expected_dim=4,
        )
        self.backbone_key = "fake"
        self.page_calls = 0
        self.query_calls = 0

    def load(self):
        return self._finalize_load(
            model=_FakeModel(),
            processor=object(),
            embed_dim=4,
        )

    def _encode_pages(self, images, page_token_mode):
        self.page_calls += 1
        return [
            PageEmbedding(
                embeddings=torch.full(
                    (2, 4),
                    index + 1,
                    dtype=torch.bfloat16,
                ),
                visual_mask=torch.tensor([True, False]),
            )
            for index, _ in enumerate(images)
        ]

    def _encode_queries(self, query_texts):
        self.query_calls += 1
        return [
            torch.full((3, 4), index + 1, dtype=torch.bfloat16)
            for index, _ in enumerate(query_texts)
        ]


class _FakeVisualLimitAdapter(_FakeAdapter):
    uses_max_num_visual_tokens = True

    def __init__(self, max_num_visual_tokens: int):
        super().__init__()
        self.max_num_visual_tokens = int(max_num_visual_tokens)


class _EvaluationDataset:
    identity = {
        "kind": "vidore",
        "id": "vidore/example",
        "split": "test",
        "revision": "dataset-revision",
    }

    def iter_pages(self):
        yield PageRecord("p0", object())
        yield PageRecord("p1", object())

    def iter_queries(self):
        yield QueryRecord("q0", "query")

    def iter_qrels(self):
        yield RelevanceJudgment("q0", "p1", 1)


class ExtractionTest(unittest.TestCase):
    def test_backbone_identity_records_only_consumed_visual_token_limit(self) -> None:
        options = ExtractionOptions()
        ordinary = _backbone_identity(_FakeAdapter().load(), options)
        limited = _backbone_identity(
            _FakeVisualLimitAdapter(777).load(),
            options,
        )

        self.assertNotIn("max_num_visual_tokens", ordinary)
        self.assertEqual(limited["max_num_visual_tokens"], 777)

    def test_consumed_visual_token_limit_changes_semantic_identity(self) -> None:
        with (
            tempfile.TemporaryDirectory() as first,
            tempfile.TemporaryDirectory() as second,
        ):
            first_manifest = extract_evaluation_embeddings(
                _EvaluationDataset(),
                _FakeVisualLimitAdapter(777).load(),
                output_dir=Path(first),
                options=ExtractionOptions(),
            )
            second_manifest = extract_evaluation_embeddings(
                _EvaluationDataset(),
                _FakeVisualLimitAdapter(778).load(),
                output_dir=Path(second),
                options=ExtractionOptions(),
            )

        self.assertNotEqual(
            first_manifest.semantic_config_hash,
            second_manifest.semantic_config_hash,
        )

    def test_evaluation_extraction_and_complete_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            adapter = _FakeAdapter().load()
            options = ExtractionOptions(
                page_batch_size=1,
                query_batch_size=1,
                tokens_per_shard=3,
            )
            manifest = extract_evaluation_embeddings(
                _EvaluationDataset(),
                adapter,
                output_dir=root,
                options=options,
            )
            self.assertEqual(
                manifest.counts,
                {
                    "pages": 2,
                    "queries": 1,
                    "qrels": 1,
                    "page_tokens": 4,
                    "query_tokens": 3,
                },
            )
            self.assertEqual(manifest.backbone["revision"], "resolved-model-revision")
            with ShardedEmbeddingReader(root) as reader:
                self.assertEqual(reader.load_page("p1")[0].dtype, torch.bfloat16)
                self.assertEqual(reader.load_query("q0").shape, (3, 4))

            page_calls = adapter.page_calls
            query_calls = adapter.query_calls
            resumed = extract_evaluation_embeddings(
                _EvaluationDataset(),
                adapter,
                output_dir=root,
                options=options,
                resume=True,
            )
            self.assertEqual(resumed.semantic_config_hash, manifest.semantic_config_hash)
            self.assertEqual(adapter.page_calls, page_calls)
            self.assertEqual(adapter.query_calls, query_calls)

    def test_training_sources_are_namespaced_in_one_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            rows = [{"image": object(), "query": "training query"}]
            identity = TrainingDatasetIdentity(
                source_name="source",
                dataset_id="example/train",
                dataset_revision="revision",
                dataset_fingerprint="fingerprint",
                config_name=None,
                split="train",
                row_count=1,
                page_quota=1,
                query_column="query",
                image_column="image",
                filter_column=None,
                filter_value=None,
            )
            loaded = LoadedTrainingSource(rows=rows, identity=identity)
            plan = SamplingPlan(
                source_name="source",
                dataset_id="example/train",
                dataset_revision="revision",
                dataset_fingerprint="fingerprint",
                input_rows=1,
                rows_scanned=1,
                seed=42,
                target_pages=1,
                max_queries_per_target_page=3,
                query_key="query",
                image_key="image",
                invalid_row_policy="skip",
                pages=(
                    SampledPage(
                        page_id="source:page:0",
                        source_row=0,
                        fingerprint="page-fingerprint",
                    ),
                ),
                queries=(
                    SampledQuery(
                        query_id="source:query:0",
                        source_row=0,
                        page_id="source:page:0",
                        text="training query",
                    ),
                ),
                skipped_rows=(),
            )
            manifest = extract_training_embeddings(
                [(loaded, plan)],
                _FakeAdapter().load(),
                output_dir=Path(temporary),
                options=ExtractionOptions(),
            )
            self.assertEqual(manifest.artifact_type, "training")
            self.assertEqual(manifest.selection["source_names"], ["source"])
            with ShardedEmbeddingReader(Path(temporary)) as reader:
                self.assertEqual(reader.page_ids, ("source:page:0",))
                self.assertEqual(reader.query_ids, ("source:query:0",))

    def test_training_sources_start_new_physical_shards(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            sources = []
            for source_name in ("alpha", "beta"):
                rows = [{"image": object(), "query": f"{source_name} query"}]
                identity = TrainingDatasetIdentity(
                    source_name=source_name,
                    dataset_id=f"example/{source_name}",
                    dataset_revision="revision",
                    dataset_fingerprint="fingerprint",
                    config_name=None,
                    split="train",
                    row_count=1,
                    page_quota=1,
                    query_column="query",
                    image_column="image",
                    filter_column=None,
                    filter_value=None,
                )
                plan = SamplingPlan(
                    source_name=source_name,
                    dataset_id=f"example/{source_name}",
                    dataset_revision="revision",
                    dataset_fingerprint="fingerprint",
                    input_rows=1,
                    rows_scanned=1,
                    seed=42,
                    target_pages=1,
                    max_queries_per_target_page=3,
                    query_key="query",
                    image_key="image",
                    invalid_row_policy="skip",
                    pages=(
                        SampledPage(
                            page_id=f"{source_name}:page:0",
                            source_row=0,
                            fingerprint=f"{source_name}-page",
                        ),
                    ),
                    queries=(
                        SampledQuery(
                            query_id=f"{source_name}:query:0",
                            source_row=0,
                            page_id=f"{source_name}:page:0",
                            text=f"{source_name} query",
                        ),
                    ),
                    skipped_rows=(),
                )
                sources.append(
                    (
                        LoadedTrainingSource(rows=rows, identity=identity),
                        plan,
                    )
                )
            extract_training_embeddings(
                sources,
                _FakeAdapter().load(),
                output_dir=Path(temporary),
                options=ExtractionOptions(tokens_per_shard=100),
            )
            with ShardedEmbeddingReader(Path(temporary)) as reader:
                self.assertNotEqual(
                    reader.page_index[0].shard,
                    reader.page_index[1].shard,
                )
                self.assertNotEqual(
                    reader.query_index[0].shard,
                    reader.query_index[1].shard,
                )


if __name__ == "__main__":
    unittest.main()
