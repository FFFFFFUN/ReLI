from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from reli.config import ConfigError, load_yaml, strict_mapping


class ConfigTest(unittest.TestCase):
    def test_yaml_root_must_be_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.yaml"
            path.write_text("- item\n", encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "mapping"):
                load_yaml(path)

    def test_unknown_and_missing_fields_fail_closed(self) -> None:
        with self.assertRaisesRegex(ConfigError, "unknown"):
            strict_mapping(
                {"required": 1, "extra": 2},
                required={"required"},
                context="example",
            )
        with self.assertRaisesRegex(ConfigError, "missing"):
            strict_mapping(
                {},
                required={"required"},
                context="example",
            )


if __name__ == "__main__":
    unittest.main()
