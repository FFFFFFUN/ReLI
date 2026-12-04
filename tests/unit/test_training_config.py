from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

from reli.config import ConfigError
from reli.training.config import (
    BUILD_EVIDENCE_SCHEMA,
    TRAIN_SCHEMA,
    load_build_evidence_config,
    load_train_config,
)


ROOT = Path(__file__).resolve().parents[2]
TRAINING_CONFIG_DIR = ROOT / "configs" / "training"


class TrainingConfigTest(unittest.TestCase):
    def _temporary_config(self, body: str) -> Path:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "config.yaml"
        path.write_text(textwrap.dedent(body), encoding="utf-8")
        return path

    def test_four_paper_profiles_match_the_frozen_scientific_settings(self):
        expected = {
            "colqwen25": (128, 32, 8, 16),
            "argus9b": (1024, 64, 16, 32),
            "nemotron4b": (2560, 128, 16, 32),
            "nemotron8b": (4096, 128, 16, 32),
        }
        for backbone, (
            input_dim,
            start_budget,
            end_budget,
            selected_budget,
        ) in expected.items():
            with self.subTest(backbone=backbone):
                config = load_train_config(
                    TRAINING_CONFIG_DIR / f"{backbone}.yaml"
                )
                self.assertEqual(config.schema, TRAIN_SCHEMA)
                self.assertEqual(config.backbone, backbone)
                self.assertEqual(config.sae.input_dim, input_dim)
                self.assertEqual(config.sae.dictionary_size, 16_384)
                self.assertEqual(
                    config.sae.maximum_recovery_budget,
                    start_budget,
                )
                self.assertEqual(config.sae.dead_threshold_steps, 4_000)
                self.assertEqual(
                    config.boundary_adaptation.start_budget,
                    start_budget,
                )
                self.assertEqual(
                    config.boundary_adaptation.end_budget,
                    end_budget,
                )
                self.assertEqual(
                    config.selected_recovery_budget,
                    selected_budget,
                )

                self.assertEqual(
                    config.fixed_reconstruction.budgets,
                    (8, 16, 32),
                )
                self.assertEqual(
                    config.fixed_reconstruction.weights,
                    (1.0, 0.75, 0.35),
                )
                self.assertEqual(
                    config.fixed_reconstruction.coefficient,
                    1.0,
                )
                self.assertEqual(
                    config.boundary_adaptation.anneal_fraction,
                    0.7,
                )
                self.assertEqual(
                    config.boundary_adaptation.schedule,
                    "linear",
                )
                self.assertEqual(
                    config.boundary_adaptation.companion_multiplier,
                    4.0,
                )
                self.assertEqual(
                    config.boundary_adaptation.companion_weight,
                    0.125,
                )
                self.assertEqual(
                    config.evidence_guided_reconstruction.current_coefficient,
                    0.025,
                )
                self.assertEqual(
                    config.evidence_guided_reconstruction.fixed_coefficient,
                    0.05,
                )
                self.assertEqual(
                    config.evidence_guided_reconstruction.sampling_fraction,
                    0.1,
                )
                self.assertEqual(
                    config.evidence_guided_reconstruction.sampling_threshold,
                    1.0,
                )

                optimizer = config.optimization
                self.assertEqual(optimizer.optimizer, "adamw")
                self.assertEqual(optimizer.learning_rate, 3e-4)
                self.assertEqual(optimizer.betas, (0.9, 0.999))
                self.assertEqual(optimizer.weight_decay, 0.0)
                self.assertEqual(optimizer.batch_size, 4_096)
                self.assertEqual(optimizer.epochs, 5)
                self.assertEqual(optimizer.warmup_steps, 1_000)
                self.assertEqual(optimizer.gradient_clip_norm, 1.0)
                self.assertEqual(
                    optimizer.auxiliary_loss_coefficient,
                    0.03125,
                )
                self.assertEqual(optimizer.seed, 42)

    def test_evidence_schema_resolves_the_existing_canonical_defaults(self):
        path = TRAINING_CONFIG_DIR / "build_evidence.yaml"
        config = load_build_evidence_config(path)
        evidence = config.evidence

        self.assertEqual(
            path.read_text(encoding="utf-8"),
            "schema: reli.build-evidence.v1\nevidence: {}\n",
        )

        self.assertEqual(config.schema, BUILD_EVIDENCE_SCHEMA)
        self.assertEqual(evidence.method, "hybrid")
        self.assertTrue(evidence.normalize_embeddings)
        self.assertEqual(evidence.seed, 42)
        self.assertEqual(evidence.max_pairs_per_source, 500)
        self.assertEqual(evidence.score_floor, 0.0)
        self.assertEqual(evidence.beta, 2.0)
        self.assertEqual(evidence.max_weight, 8.0)
        self.assertEqual(evidence.score_normalization, "mean")
        self.assertEqual(evidence.within_pair_reduction, "max")
        self.assertEqual(evidence.pair_score_normalization, "sum")
        self.assertEqual(evidence.argmax_weight, 1.0)
        self.assertEqual(evidence.document_max_weight, 1.0)
        self.assertEqual(evidence.output_dtype, "float16")
        self.assertEqual(evidence.document_max_tokens, 64)
        self.assertEqual(evidence.document_max_fraction, 0.02)
        self.assertEqual(evidence.document_max_temperature, 0.05)

    def test_evidence_overrides_are_strict_and_validated(self):
        valid = self._temporary_config(
            """
            schema: reli.build-evidence.v1
            evidence:
              method: argmax
              max_pairs_per_source: 100
              beta: 1.5
            """
        )
        config = load_build_evidence_config(valid)
        self.assertEqual(config.evidence.method, "argmax")
        self.assertEqual(config.evidence.max_pairs_per_source, 100)
        self.assertEqual(config.evidence.beta, 1.5)
        self.assertEqual(config.evidence.max_weight, 8.0)

        unknown = self._temporary_config(
            """
            schema: reli.build-evidence.v1
            evidence:
              cache_path: /tmp/evidence
            """
        )
        with self.assertRaisesRegex(ConfigError, "unknown"):
            load_build_evidence_config(unknown)

        wrong_type = self._temporary_config(
            """
            schema: reli.build-evidence.v1
            evidence:
              normalize_embeddings: yes-please
            """
        )
        with self.assertRaisesRegex(ConfigError, "boolean"):
            load_build_evidence_config(wrong_type)

    def test_train_schema_rejects_unknown_runtime_and_nested_fields(self):
        source = (TRAINING_CONFIG_DIR / "colqwen25.yaml").read_text(
            encoding="utf-8"
        )
        root_runtime = self._temporary_config(
            source.replace(
                "backbone: colqwen25",
                "backbone: colqwen25\ndevice: cuda:0",
            )
        )
        with self.assertRaisesRegex(ConfigError, "unknown"):
            load_train_config(root_runtime)

        nested_unknown = self._temporary_config(
            source.replace(
                "  dictionary_size: 16384",
                "  dictionary_size: 16384\n  checkpoint_path: /tmp/model.pt",
            )
        )
        with self.assertRaisesRegex(ConfigError, "unknown"):
            load_train_config(nested_unknown)

    def test_train_cross_field_constraints_fail_closed(self):
        source = (TRAINING_CONFIG_DIR / "colqwen25.yaml").read_text(
            encoding="utf-8"
        )
        unsupported_recovery = self._temporary_config(
            source.replace(
                "selected_recovery_budget: 16",
                "selected_recovery_budget: 24",
            )
        )
        with self.assertRaisesRegex(ConfigError, "must appear"):
            load_train_config(unsupported_recovery)

        mismatched_weights = self._temporary_config(
            source.replace(
                "weights: [1.0, 0.75, 0.35]",
                "weights: [1.0, 0.75]",
            )
        )
        with self.assertRaisesRegex(ConfigError, "match"):
            load_train_config(mismatched_weights)

        mismatched_maximum = self._temporary_config(
            source.replace(
                "maximum_recovery_budget: 32",
                "maximum_recovery_budget: 16",
            )
        )
        with self.assertRaisesRegex(ConfigError, "start_budget"):
            load_train_config(mismatched_maximum)

    def test_build_evidence_and_train_schemas_are_not_interchangeable(self):
        evidence = self._temporary_config(
            """
            schema: reli.build-evidence.v1
            evidence: {}
            """
        )
        with self.assertRaises(ConfigError):
            load_train_config(evidence)

        with self.assertRaises(ConfigError):
            load_build_evidence_config(
                TRAINING_CONFIG_DIR / "colqwen25.yaml"
            )

    def test_paper_yaml_contains_no_runtime_path_or_device_keys(self):
        paths = (
            path
            for path in sorted(TRAINING_CONFIG_DIR.glob("*.yaml"))
            if not path.name.startswith(".")
        )
        for path in paths:
            text = path.read_text(encoding="utf-8")
            with self.subTest(path=path.name):
                for forbidden in (
                    "path:",
                    "dir:",
                    "device:",
                    "output:",
                    "checkpoint:",
                ):
                    self.assertNotIn(forbidden, text.lower())


if __name__ == "__main__":
    unittest.main()
