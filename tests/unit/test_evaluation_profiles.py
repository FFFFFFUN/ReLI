from __future__ import annotations

import unittest
from pathlib import Path, PurePosixPath

from reli.evaluation.config import load_evaluation_config
from reli.indexing.config import load_build_index_config


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = REPOSITORY_ROOT / "configs" / "evaluation"
INDEX_PROFILE_DIR = REPOSITORY_ROOT / "configs" / "indexing"

V1_DATASETS = (
    "arxivqa_test_subsampled",
    "docvqa_test_subsampled",
    "infovqa_test_subsampled",
    "shiftproject_test",
    "syntheticDocQA_artificial_intelligence_test",
    "syntheticDocQA_energy_test",
    "syntheticDocQA_government_reports_test",
    "syntheticDocQA_healthcare_industry_test",
    "tabfquad_test_subsampled",
    "tatdqa_test",
)
V2_DATASETS = (
    "biomedical_lectures_v2",
    "economics_reports_v2",
    "esg_reports_human_labeled_v2",
    "esg_reports_v2",
)
BACKBONES = ("colqwen25", "argus9b", "nemotron4b", "nemotron8b")
SYSTEMS = ("reli", "uncompressed", "stored_dense")


class EvaluationProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = tuple(sorted(PROFILE_DIR.glob("*.yaml")))
        cls.configs = tuple(
            load_evaluation_config(path) for path in cls.paths
        )

    def test_profile_coverage_is_complete_and_one_system_per_file(self) -> None:
        expected = {
            (suite, backbone, system)
            for suite in ("vidore_v1", "vidore_v2")
            for backbone in BACKBONES
            for system in SYSTEMS
        }
        expected.update(
            {
                ("miracl_vision_en", "nemotron4b", system)
                for system in SYSTEMS
            }
        )
        observed = {
            (config.suite, config.backbone, config.system)
            for config in self.configs
        }

        self.assertEqual(len(self.paths), 27)
        self.assertEqual(observed, expected)
        self.assertEqual(len(observed), len(self.paths))
        for path, config in zip(self.paths, self.configs, strict=True):
            self.assertEqual(
                path.stem,
                f"{config.suite}_{config.backbone}_{config.system}",
            )

    def test_profiles_use_the_formal_dataset_lists_and_relative_paths(self) -> None:
        expected_names = {
            "vidore_v1": V1_DATASETS,
            "vidore_v2": V2_DATASETS,
            "miracl_vision_en": ("english",),
        }
        for config in self.configs:
            with self.subTest(
                suite=config.suite,
                backbone=config.backbone,
                system=config.system,
            ):
                names = tuple(dataset.name for dataset in config.datasets)
                self.assertEqual(names, expected_names[config.suite])
                for dataset in config.datasets:
                    subdir = PurePosixPath(dataset.artifact_subdir)
                    self.assertFalse(subdir.is_absolute())
                    self.assertNotIn("..", subdir.parts)
                    self.assertNotIn("\\", dataset.artifact_subdir)
                    self.assertEqual(
                        dataset.artifact_subdir,
                        f"{config.suite}/{dataset.name}",
                    )

    def test_profiles_lock_formal_retrieval_controls(self) -> None:
        for config in self.configs:
            with self.subTest(
                suite=config.suite,
                backbone=config.backbone,
                system=config.system,
            ):
                expected_candidate_budget = (
                    1500 if config.suite == "miracl_vision_en" else 100
                )
                expected_backend = (
                    "torch" if config.backbone == "colqwen25" else "triton"
                )
                self.assertEqual(
                    config.retrieval.candidate_budget,
                    expected_candidate_budget,
                )
                self.assertEqual(config.retrieval.query_feature_budget, 70)
                self.assertEqual(config.retrieval.page_batch_size, 32)
                self.assertEqual(
                    config.retrieval.reconstruction_chunk_tokens,
                    8192,
                )
                self.assertEqual(
                    config.retrieval.reconstruction_backend,
                    expected_backend,
                )
                self.assertEqual(config.retrieval.rank_limit, 5)

    def test_indexed_profiles_match_the_build_index_profiles(self) -> None:
        index_configs = {
            backbone: load_build_index_config(
                INDEX_PROFILE_DIR / f"{backbone}.yaml"
            )
            for backbone in BACKBONES
        }
        suite_expectations = {}
        for config in self.configs:
            key = (config.suite, config.backbone)
            if config.system == "uncompressed":
                self.assertIsNone(config.index)
                continue
            expected = index_configs[config.backbone]
            actual = config.index
            self.assertIsNotNone(actual)
            assert actual is not None
            self.assertEqual(actual.access_budget, expected.access_budget)
            self.assertEqual(actual.recovery_budget, expected.recovery_budget)
            self.assertEqual(
                actual.page_feature_budget,
                expected.page_feature_budget,
            )
            self.assertEqual(
                actual.aggregation.pooling,
                expected.aggregation.pooling,
            )
            self.assertEqual(actual.bm25.k1, expected.bm25.k1)
            self.assertEqual(actual.bm25.b, expected.bm25.b)
            if key in suite_expectations:
                self.assertEqual(actual, suite_expectations[key])
            else:
                suite_expectations[key] = actual

    def test_profiles_lock_formal_latency_sampling(self) -> None:
        for config in self.configs:
            with self.subTest(
                suite=config.suite,
                backbone=config.backbone,
                system=config.system,
            ):
                if config.suite == "miracl_vision_en":
                    selection_seed = 20260722
                    repeat_seeds = (20260722, 20260723, 20260724)
                else:
                    selection_seed = 20260715
                    repeat_seeds = (20260715, 20260716, 20260717)
                self.assertEqual(config.latency.query_limit, 100)
                self.assertEqual(config.latency.warmup_limit, 50)
                self.assertEqual(
                    config.latency.selection_seed,
                    selection_seed,
                )
                self.assertEqual(
                    config.latency.repeat_seeds,
                    repeat_seeds,
                )


if __name__ == "__main__":
    unittest.main()
