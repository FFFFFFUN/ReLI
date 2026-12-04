from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from reli.config import ConfigError
from reli.evaluation.config import (
    EVALUATION_SCHEMA,
    load_evaluation_config,
    parse_evaluation_config,
)


def _payload() -> dict:
    return {
        "schema": EVALUATION_SCHEMA,
        "system": "reli",
        "backbone": "nemotron4b",
        "suite": "vidore_v1",
        "datasets": [
            {
                "name": "docvqa",
                "artifact_subdir": "vidore_v1/docvqa",
            },
            {
                "name": "infovqa",
                "artifact_subdir": "vidore_v1/infovqa",
            },
        ],
        "index": {
            "access_budget": 8,
            "recovery_budget": 32,
            "page_feature_budget": 1500,
            "aggregation": {"pooling": "sum_log1p"},
            "bm25": {"k1": 1.5, "b": 0.75},
        },
        "retrieval": {
            "candidate_budget": 100,
            "query_feature_budget": 70,
            "page_batch_size": 32,
            "reconstruction_chunk_tokens": 8192,
            "reconstruction_backend": "triton",
            "rank_limit": 100,
        },
        "latency": {
            "query_limit": 100,
            "warmup_limit": 50,
            "selection_seed": 42,
            "repeat_seeds": [11, 12, 13],
        },
    }


class EvaluationConfigTest(unittest.TestCase):
    def test_loads_strict_formal_configuration(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "evaluation.yaml"
            path.write_text(
                yaml.safe_dump(_payload()),
                encoding="utf-8",
            )
            config = load_evaluation_config(path)

        self.assertEqual(config.system, "reli")
        self.assertEqual(config.backbone, "nemotron4b")
        self.assertEqual(config.suite, "vidore_v1")
        self.assertEqual(config.latency.repeats, 3)
        self.assertEqual(config.latency.query_limit, 100)
        self.assertEqual(config.datasets[0].name, "docvqa")
        self.assertEqual(config.to_dict(), _payload())

    def test_accepts_only_public_systems_and_suites(self) -> None:
        for system in ("reli", "uncompressed", "stored_dense"):
            payload = _payload()
            payload["system"] = system
            if system == "uncompressed":
                del payload["index"]
            self.assertEqual(
                parse_evaluation_config(payload).system,
                system,
            )
        payload = _payload()
        payload["system"] = "plaid"
        with self.assertRaisesRegex(ConfigError, "system must be one of"):
            parse_evaluation_config(payload)
        payload = _payload()
        payload["suite"] = "private_v3"
        with self.assertRaisesRegex(ConfigError, "suite must be one of"):
            parse_evaluation_config(payload)

    def test_rejects_unknown_fields_at_every_level(self) -> None:
        payload = _payload()
        payload["result_cache"] = True
        with self.assertRaisesRegex(ConfigError, "unknown fields"):
            parse_evaluation_config(payload)

        payload = _payload()
        payload["datasets"][0]["path"] = "hidden"
        with self.assertRaisesRegex(ConfigError, "unknown fields"):
            parse_evaluation_config(payload)

        payload = _payload()
        payload["latency"]["repeats"] = 3
        with self.assertRaisesRegex(ConfigError, "unknown fields"):
            parse_evaluation_config(payload)

        payload = _payload()
        payload["retrieval"]["posting_budget"] = 1
        with self.assertRaisesRegex(ConfigError, "unknown fields"):
            parse_evaluation_config(payload)

        payload = _payload()
        payload["index"]["bm25"]["delta"] = 1
        with self.assertRaisesRegex(ConfigError, "unknown fields"):
            parse_evaluation_config(payload)

    def test_index_expectation_is_required_only_for_indexed_systems(self) -> None:
        for system in ("reli", "stored_dense"):
            payload = _payload()
            payload["system"] = system
            del payload["index"]
            with self.subTest(system=system):
                with self.assertRaisesRegex(
                    ConfigError,
                    "requires an index expectation",
                ):
                    parse_evaluation_config(payload)

        payload = _payload()
        payload["system"] = "uncompressed"
        with self.assertRaisesRegex(ConfigError, "not allowed"):
            parse_evaluation_config(payload)

    def test_index_expectation_is_strict_and_round_trips(self) -> None:
        config = parse_evaluation_config(_payload())
        self.assertEqual(config.to_dict(), _payload())
        assert config.index is not None
        self.assertEqual(config.index.access_budget, 8)
        self.assertEqual(config.index.recovery_budget, 32)
        self.assertEqual(config.index.page_feature_budget, 1500)
        self.assertEqual(config.index.aggregation.pooling, "sum_log1p")
        self.assertEqual(config.index.bm25.k1, 1.5)
        self.assertEqual(config.index.bm25.b, 0.75)

        invalid_cases = (
            ("access_budget", 0, "positive integer"),
            ("recovery_budget", True, "positive integer"),
            ("page_feature_budget", -1, "positive integer"),
        )
        for field, value, message in invalid_cases:
            payload = _payload()
            payload["index"][field] = value
            with self.subTest(field=field):
                with self.assertRaisesRegex(ConfigError, message):
                    parse_evaluation_config(payload)

        payload = _payload()
        payload["index"]["aggregation"]["pooling"] = "max"
        with self.assertRaisesRegex(ConfigError, "sum_log1p"):
            parse_evaluation_config(payload)

        payload = _payload()
        payload["index"]["bm25"]["k1"] = 0
        with self.assertRaisesRegex(ConfigError, "positive"):
            parse_evaluation_config(payload)

        payload = _payload()
        payload["index"]["bm25"]["b"] = 1.1
        with self.assertRaisesRegex(ConfigError, r"\[0, 1\]"):
            parse_evaluation_config(payload)

    def test_rejects_nonportable_dataset_paths(self) -> None:
        for invalid in (
            "/srv/dataset",
            "../dataset",
            "suite/../dataset",
            r"C:\datasets\private",
            "./dataset",
        ):
            payload = _payload()
            payload["datasets"][0]["artifact_subdir"] = invalid
            with self.subTest(path=invalid):
                with self.assertRaisesRegex(ConfigError, "relative path"):
                    parse_evaluation_config(payload)

        payload = _payload()
        payload["datasets"][0]["artifact_subdir"] = "vidore_v2/docvqa"
        with self.assertRaisesRegex(ConfigError, "belong to vidore_v1"):
            parse_evaluation_config(payload)

    def test_miracl_has_one_dataset_and_latency_has_three_repeats(self) -> None:
        payload = _payload()
        payload["suite"] = "miracl_vision_en"
        for index, dataset in enumerate(payload["datasets"]):
            dataset["artifact_subdir"] = (
                f"miracl_vision_en/dataset-{index}"
            )
        with self.assertRaisesRegex(ConfigError, "exactly one dataset"):
            parse_evaluation_config(payload)

        payload = _payload()
        payload["latency"]["repeat_seeds"] = [1, 2]
        with self.assertRaisesRegex(ConfigError, "exactly three"):
            parse_evaluation_config(payload)

        payload = _payload()
        payload["latency"]["repeat_seeds"] = [1, 1, 2]
        with self.assertRaisesRegex(ConfigError, "unique"):
            parse_evaluation_config(payload)

        payload = _payload()
        payload["retrieval"]["reconstruction_backend"] = "auto"
        with self.assertRaisesRegex(ConfigError, "torch or triton"):
            parse_evaluation_config(payload)


if __name__ == "__main__":
    unittest.main()
