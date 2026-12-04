from __future__ import annotations

import tempfile
import unittest
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from reli.cli.build_evidence import run_build_evidence
from reli.cli.train import run_train


@dataclass(frozen=True)
class _TrainingResult:
    semantic_config_hash: str
    checkpoint: str
    epochs: int
    global_steps: int
    final_loss: float
    status: str = "COMPLETE"


class TrainingCLITests(unittest.TestCase):
    def test_build_evidence_loads_config_and_dispatches(self) -> None:
        config = SimpleNamespace(evidence=object())
        manifest = SimpleNamespace(
            schema="reli.evidence.v1",
            semantic_config_hash="a" * 64,
            counts={"pages": 1},
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = Namespace(
                config=root / "config.yaml",
                embedding_dir=root / "embeddings",
                output_dir=root / "evidence",
                device="cuda:1",
                resume=True,
            )
            with (
                patch(
                    "reli.cli.build_evidence.load_build_evidence_config",
                    return_value=config,
                ),
                patch(
                    "reli.cli.build_evidence.build_evidence_artifact",
                    return_value=manifest,
                ) as build,
            ):
                self.assertEqual(run_build_evidence(args), 0)
        build.assert_called_once_with(
            args.embedding_dir,
            args.output_dir,
            config=config.evidence,
            device="cuda:1",
            resume=True,
        )

    def test_train_loads_config_and_dispatches(self) -> None:
        config = object()
        result = _TrainingResult(
            semantic_config_hash="b" * 64,
            checkpoint="sae_final.pt",
            epochs=5,
            global_steps=10,
            final_loss=0.1,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = Namespace(
                config=root / "config.yaml",
                embedding_dir=root / "embeddings",
                evidence_dir=root / "evidence",
                output_dir=root / "checkpoints",
                device="cpu",
                resume=False,
            )
            with (
                patch(
                    "reli.cli.train.load_train_config",
                    return_value=config,
                ),
                patch(
                    "reli.cli.train.train_sae",
                    return_value=result,
                ) as train,
            ):
                self.assertEqual(run_train(args), 0)
        train.assert_called_once_with(
            config,
            embedding_dir=args.embedding_dir,
            evidence_dir=args.evidence_dir,
            output_dir=args.output_dir,
            device="cpu",
            resume=False,
        )


if __name__ == "__main__":
    unittest.main()
