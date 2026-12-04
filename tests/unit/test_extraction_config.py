from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

from reli.config import ConfigError
from reli.data.extraction_config import (
    EvaluationDatasetConfig,
    TrainingMixtureConfig,
    load_extraction_config,
)


_VALID_EVALUATION = """
schema: reli.extract.v1
artifact_type: evaluation
dataset:
  kind: vidore
  id: vidore/example
  split: test
  revision: dataset-revision
backbone:
  key: nemotron4b
  revision: model-revision
  page_token_mode: all_valid
extraction:
  page_batch_size: 1
  query_batch_size: 16
  tokens_per_shard: 100000
"""


class ExtractionConfigTest(unittest.TestCase):
    def _load(self, body: str):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "extract.yaml"
            path.write_text(textwrap.dedent(body), encoding="utf-8")
            return load_extraction_config(path)

    def _replace(self, old: str, new: str):
        return self._load(_VALID_EVALUATION.replace(old, new))

    def test_evaluation_config_resolves_registered_backbone_defaults(self) -> None:
        config = self._load(_VALID_EVALUATION)

        self.assertEqual(config.schema, "reli.extract.v1")
        self.assertEqual(config.artifact_type, "evaluation")
        self.assertIsInstance(config.dataset, EvaluationDatasetConfig)
        self.assertEqual(config.dataset.kind, "vidore")
        self.assertEqual(config.dataset.id, "vidore/example")
        self.assertEqual(config.dataset.split, "test")
        self.assertEqual(config.dataset.revision, "dataset-revision")
        self.assertEqual(config.backbone.key, "nemotron4b")
        self.assertEqual(
            config.backbone.model_id,
            "nvidia/nemotron-colembed-vl-4b-v2",
        )
        self.assertEqual(config.backbone.revision, "model-revision")
        self.assertEqual(config.backbone.page_token_mode, "all_valid")
        self.assertTrue(config.backbone.use_fast)
        self.assertEqual(config.backbone.attention_impl, "flash_attention_2")
        self.assertEqual(config.backbone.max_num_visual_tokens, 1280)
        self.assertEqual(config.options.page_batch_size, 1)
        self.assertEqual(config.options.query_batch_size, 16)
        self.assertEqual(config.options.tokens_per_shard, 100_000)
        self.assertEqual(config.options.page_token_mode, "all_valid")

    def test_backbone_optional_fields_are_preserved(self) -> None:
        config = self._replace(
            "  revision: model-revision\n  page_token_mode: all_valid",
            """  model_id: nvidia/nemotron-colembed-vl-4b-v2
  revision: model-revision
  page_token_mode: visual_only
  use_fast: false
  attention_impl: sdpa
  max_num_visual_tokens: 2048""",
        )

        self.assertEqual(
            config.backbone.model_id,
            "nvidia/nemotron-colembed-vl-4b-v2",
        )
        self.assertEqual(config.backbone.page_token_mode, "visual_only")
        self.assertFalse(config.backbone.use_fast)
        self.assertEqual(config.backbone.attention_impl, "sdpa")
        self.assertEqual(config.backbone.max_num_visual_tokens, 2048)
        self.assertEqual(config.options.page_token_mode, "visual_only")

    def test_training_config_and_revision_lookup(self) -> None:
        config = self._load(
            """
            schema: reli.extract.v1
            artifact_type: training
            dataset:
              kind: training
              sources:
                - colpali__pdf
                - vdr__en
              revisions:
                vidore/colpali_train_set: colpali-revision
                vdr__en: vdr-source-revision
              seed: 17
              max_queries_per_target_page: 2
              invalid_row_policy: error
            backbone:
              key: colqwen25
              revision: model-revision
              page_token_mode: all_valid
            extraction:
              page_batch_size: 4
              query_batch_size: 64
              tokens_per_shard: 50000
            """
        )

        self.assertEqual(config.artifact_type, "training")
        self.assertIsInstance(config.dataset, TrainingMixtureConfig)
        self.assertEqual(config.dataset.sources, ("colpali__pdf", "vdr__en"))
        self.assertEqual(config.dataset.seed, 17)
        self.assertEqual(config.dataset.max_queries_per_target_page, 2)
        self.assertEqual(config.dataset.invalid_row_policy, "error")
        self.assertEqual(
            config.dataset.revision_for(
                "colpali__pdf", "vidore/colpali_train_set"
            ),
            "colpali-revision",
        )
        self.assertEqual(
            config.dataset.revision_for(
                "vdr__en", "llamaindex/vdr-multilingual-train"
            ),
            "vdr-source-revision",
        )
        self.assertIsNone(config.dataset.revision_for("missing", "missing/id"))

    def test_training_defaults_are_explicit_and_stable(self) -> None:
        config = self._load(
            """
            schema: reli.extract.v1
            artifact_type: training
            dataset:
              kind: training
              sources: [colpali__pdf]
              seed: 0
            backbone:
              key: argus9b
              revision: model-revision
              page_token_mode: all_valid
            extraction:
              page_batch_size: 1
              query_batch_size: 8
              tokens_per_shard: 1000
            """
        )
        self.assertIsInstance(config.dataset, TrainingMixtureConfig)
        self.assertEqual(config.dataset.revisions, {})
        self.assertEqual(config.dataset.max_queries_per_target_page, 3)
        self.assertEqual(config.dataset.invalid_row_policy, "skip")

    def test_miracl_vision_accepts_only_english(self) -> None:
        config = self._replace(
            """  kind: vidore
  id: vidore/example
  split: test""",
            """  kind: miracl_vision
  id: nvidia/miracl-vision
  split: en""",
        )
        self.assertEqual(config.dataset.kind, "miracl_vision")
        self.assertEqual(config.dataset.split, "en")

        with self.assertRaisesRegex(ConfigError, "English"):
            self._replace(
                """  kind: vidore
  id: vidore/example
  split: test""",
                """  kind: miracl_vision
  id: nvidia/miracl-vision
  split: de""",
            )

    def test_root_schema_and_artifact_type_fail_closed(self) -> None:
        with self.assertRaisesRegex(ConfigError, "schema"):
            self._replace("reli.extract.v1", "reli.extract.v2")
        with self.assertRaisesRegex(ConfigError, "artifact_type"):
            self._replace("artifact_type: evaluation", "artifact_type: unknown")
        with self.assertRaisesRegex(ConfigError, "unknown"):
            self._replace(
                "artifact_type: evaluation",
                "artifact_type: evaluation\nunexpected: true",
            )

    def test_dataset_kind_must_match_artifact_type(self) -> None:
        with self.assertRaisesRegex(ConfigError, "training"):
            self._replace("artifact_type: evaluation", "artifact_type: training")
        with self.assertRaisesRegex(ConfigError, "vidore or miracl_vision"):
            self._replace("  kind: vidore", "  kind: training")

    def test_dataset_fields_are_strict(self) -> None:
        with self.assertRaisesRegex(ConfigError, "unknown"):
            self._replace(
                "  revision: dataset-revision",
                "  revision: dataset-revision\n  cache_dir: /private/cache",
            )
        with self.assertRaisesRegex(ConfigError, "dataset.revision"):
            self._replace("  revision: dataset-revision", "  revision: ''")
        with self.assertRaisesRegex(ConfigError, "dataset.sources"):
            self._load(
                """
                schema: reli.extract.v1
                artifact_type: training
                dataset:
                  kind: training
                  sources: [colpali__pdf, colpali__pdf]
                  seed: 0
                backbone:
                  key: colqwen25
                  revision: model-revision
                  page_token_mode: all_valid
                extraction:
                  page_batch_size: 1
                  query_batch_size: 1
                  tokens_per_shard: 1
                """
            )

    def test_unknown_training_source_is_a_config_error(self) -> None:
        with self.assertRaisesRegex(ConfigError, "unknown source"):
            self._load(
                """
                schema: reli.extract.v1
                artifact_type: training
                dataset:
                  kind: training
                  sources: [not_registered]
                  seed: 0
                backbone:
                  key: colqwen25
                  revision: model-revision
                  page_token_mode: all_valid
                extraction:
                  page_batch_size: 1
                  query_batch_size: 1
                  tokens_per_shard: 1
                """
            )

    def test_training_revision_seed_and_policy_validation(self) -> None:
        base = """
        schema: reli.extract.v1
        artifact_type: training
        dataset:
          kind: training
          sources: [colpali__pdf]
          revisions: {colpali__pdf: revision}
          seed: 0
          max_queries_per_target_page: 3
          invalid_row_policy: skip
        backbone:
          key: colqwen25
          revision: model-revision
          page_token_mode: all_valid
        extraction:
          page_batch_size: 1
          query_batch_size: 1
          tokens_per_shard: 1
        """
        for old, new, message in (
            ("revisions: {colpali__pdf: revision}", "revisions: []", "revisions"),
            (
                "revisions: {colpali__pdf: revision}",
                "revisions: {unrelated/source: revision}",
                "unrelated",
            ),
            ("seed: 0", "seed: true", "seed"),
            (
                "max_queries_per_target_page: 3",
                "max_queries_per_target_page: 0",
                "max_queries",
            ),
            ("invalid_row_policy: skip", "invalid_row_policy: warn", "policy"),
        ):
            with self.subTest(field=message):
                with self.assertRaisesRegex(ConfigError, message):
                    self._load(base.replace(old, new))

    def test_backbone_fields_fail_closed(self) -> None:
        for old, new, message in (
            ("key: nemotron4b", "key: unknown", "not registered"),
            ("revision: model-revision", "revision: ''", "revision"),
            ("page_token_mode: all_valid", "page_token_mode: invalid", "page_token"),
            (
                "page_token_mode: all_valid",
                "page_token_mode: all_valid\n  use_fast: 1",
                "boolean",
            ),
            (
                "page_token_mode: all_valid",
                "page_token_mode: all_valid\n  attention_impl: xformers",
                "attention_impl",
            ),
            (
                "page_token_mode: all_valid",
                "page_token_mode: all_valid\n  max_num_visual_tokens: 0",
                "max_num_visual_tokens",
            ),
        ):
            with self.subTest(field=message):
                with self.assertRaisesRegex(ConfigError, message):
                    self._replace(old, new)

    def test_extraction_sizes_must_be_positive_integers(self) -> None:
        for old, new, message in (
            ("page_batch_size: 1", "page_batch_size: 0", "page_batch_size"),
            ("query_batch_size: 16", "query_batch_size: true", "query_batch_size"),
            ("tokens_per_shard: 100000", "tokens_per_shard: -1", "tokens_per_shard"),
        ):
            with self.subTest(field=message):
                with self.assertRaisesRegex(ConfigError, message):
                    self._replace(old, new)

    def test_all_public_example_configs_parse_in_formal_page_mode(self) -> None:
        root = Path(__file__).resolve().parents[2]
        paths = sorted((root / "configs" / "extraction").glob("*.yaml"))
        self.assertGreaterEqual(len(paths), 6)

        seen_backbones: set[str] = set()
        for path in paths:
            with self.subTest(config=path.name):
                config = load_extraction_config(path)
                self.assertEqual(config.schema, "reli.extract.v1")
                self.assertEqual(config.backbone.page_token_mode, "all_valid")
                self.assertEqual(config.backbone.revision, "main")
                self.assertEqual(config.backbone.attention_impl, "sdpa")
                if isinstance(config.dataset, EvaluationDatasetConfig):
                    self.assertEqual(config.dataset.revision, "main")
                else:
                    self.assertTrue(config.dataset.revisions)
                    self.assertTrue(
                        all(
                            revision == "main"
                            for revision in config.dataset.revisions.values()
                        )
                    )
                seen_backbones.add(config.backbone.key)

        self.assertEqual(
            seen_backbones,
            {"colqwen25", "argus9b", "nemotron4b", "nemotron8b"},
        )


if __name__ == "__main__":
    unittest.main()
