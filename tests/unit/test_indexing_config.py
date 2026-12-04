from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from reli.config import ConfigError
from reli.indexing.config import BUILD_INDEX_SCHEMA, load_build_index_config


def _payload() -> dict:
    return {
        "schema": BUILD_INDEX_SCHEMA,
        "backbone": "nemotron4b",
        "access_budget": 8,
        "recovery_budget": 32,
        "page_feature_budget": 1500,
        "aggregation": {"pooling": "sum_log1p"},
        "bm25": {"k1": 1.5, "b": 0.75},
        "recovery_store": {
            "index_dtype": "int16",
            "value_dtype": "float16",
        },
    }


def _write(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


class IndexingConfigTest(unittest.TestCase):
    def test_loads_formal_index_configuration(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "index.yaml"
            config = load_build_index_config(_write(path, _payload()))

        self.assertEqual(config.backbone, "nemotron4b")
        self.assertEqual(config.access_budget, 8)
        self.assertEqual(config.recovery_budget, 32)
        self.assertEqual(config.page_feature_budget, 1500)
        self.assertEqual(config.aggregation.pooling, "sum_log1p")
        self.assertEqual(config.bm25.k1, 1.5)
        self.assertEqual(config.bm25.b, 0.75)

    def test_access_and_recovery_budgets_are_independent(self) -> None:
        payload = _payload()
        payload["access_budget"] = 64
        payload["recovery_budget"] = 16
        with TemporaryDirectory() as temporary:
            config = load_build_index_config(
                _write(Path(temporary) / "index.yaml", payload)
            )

        self.assertEqual(config.access_budget, 64)
        self.assertEqual(config.recovery_budget, 16)

    def test_rejects_unknown_fields(self) -> None:
        payload = _payload()
        payload["legacy_cache"] = True
        with TemporaryDirectory() as temporary:
            path = _write(Path(temporary) / "index.yaml", payload)
            with self.assertRaisesRegex(ConfigError, "unknown fields"):
                load_build_index_config(path)


if __name__ == "__main__":
    unittest.main()
