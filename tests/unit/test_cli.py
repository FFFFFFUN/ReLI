from __future__ import annotations

import unittest
import importlib
from unittest.mock import patch

from reli.cli.main import COMMAND_HELP, build_parser, main


class CLITest(unittest.TestCase):
    def test_public_commands_are_registered(self) -> None:
        parser = build_parser()
        for command in COMMAND_HELP:
            argv = [command, "--config", "config.yaml"]
            if command in {
                "extract-embeddings",
                "build-evidence",
                "train",
                "build-index",
                "evaluate",
            }:
                argv.extend(["--output-dir", "outputs/embeddings"])
            if command == "evaluate":
                argv.extend(
                    [
                        "--embedding-root",
                        "artifacts/evaluation",
                    ]
                )
            if command == "build-evidence":
                argv.extend(["--embedding-dir", "artifacts/training"])
            if command == "train":
                argv.extend(
                    [
                        "--embedding-dir",
                        "artifacts/training",
                        "--evidence-dir",
                        "artifacts/evidence",
                    ]
                )
            if command == "build-index":
                argv.extend(
                    [
                        "--embedding-dir",
                        "artifacts/evaluation",
                        "--checkpoint",
                        "outputs/sae/sae_final.pt",
                    ]
                )
            args = parser.parse_args(argv)
            self.assertEqual(args.command, command)

    def test_runtime_overrides_parse(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "evaluate",
                "--config",
                "configs/evaluation/vidore_v1.yaml",
                "--device",
                "cuda:0",
                "--output-dir",
                "outputs/vidore_v1",
                "--embedding-root",
                "artifacts/evaluation",
                "--resume",
            ]
        )
        self.assertEqual(args.command, "evaluate")
        self.assertEqual(args.device, "cuda:0")
        self.assertTrue(args.resume)
        self.assertEqual(
            args.embedding_root.as_posix(),
            "artifacts/evaluation",
        )

    def test_extract_runtime_paths_parse(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "extract-embeddings",
                "--config",
                "configs/extraction/vidore.yaml",
                "--output-dir",
                "outputs/vidore",
                "--data-dir",
                "data/vidore",
                "--cache-dir",
                ".cache/huggingface",
            ]
        )
        self.assertEqual(args.output_dir.as_posix(), "outputs/vidore")
        self.assertEqual(args.data_dir.as_posix(), "data/vidore")
        self.assertEqual(args.cache_dir.as_posix(), ".cache/huggingface")

    def test_extract_requires_output_directory(self) -> None:
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(
                ["extract-embeddings", "--config", "config.yaml"]
            )

    def test_training_runtime_paths_parse(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "train",
                "--config",
                "configs/training/colqwen25.yaml",
                "--embedding-dir",
                "artifacts/training",
                "--evidence-dir",
                "artifacts/evidence",
                "--output-dir",
                "outputs/sae",
                "--device",
                "cuda:0",
            ]
        )
        self.assertEqual(args.embedding_dir.as_posix(), "artifacts/training")
        self.assertEqual(args.evidence_dir.as_posix(), "artifacts/evidence")
        self.assertEqual(args.output_dir.as_posix(), "outputs/sae")

    def test_extract_command_dispatches(self) -> None:
        main_module = importlib.import_module("reli.cli.main")
        with patch.object(
            main_module,
            "run_extract_embeddings",
            return_value=0,
        ) as run:
            result = main(
                [
                    "extract-embeddings",
                    "--config",
                    "config.yaml",
                    "--output-dir",
                    "outputs/embeddings",
                ]
            )
        self.assertEqual(result, 0)
        self.assertEqual(run.call_count, 1)

    def test_evidence_and_train_commands_dispatch(self) -> None:
        main_module = importlib.import_module("reli.cli.main")
        with (
            patch.object(
                main_module,
                "run_build_evidence",
                return_value=0,
            ) as evidence,
            patch.object(main_module, "run_train", return_value=0) as train,
        ):
            self.assertEqual(
                main(
                    [
                        "build-evidence",
                        "--config",
                        "config.yaml",
                        "--embedding-dir",
                        "embeddings",
                        "--output-dir",
                        "evidence",
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "train",
                        "--config",
                        "config.yaml",
                        "--embedding-dir",
                        "embeddings",
                        "--evidence-dir",
                        "evidence",
                        "--output-dir",
                        "checkpoints",
                    ]
                ),
                0,
            )
        evidence.assert_called_once()
        train.assert_called_once()

    def test_build_index_command_dispatches(self) -> None:
        main_module = importlib.import_module("reli.cli.main")
        with patch.object(
            main_module,
            "run_build_index",
            return_value=0,
        ) as build:
            result = main(
                [
                    "build-index",
                    "--config",
                    "configs/indexing/colqwen25.yaml",
                    "--embedding-dir",
                    "artifacts/vidore",
                    "--checkpoint",
                    "outputs/sae/sae_final.pt",
                    "--output-dir",
                    "outputs/index",
                ]
            )
        self.assertEqual(result, 0)
        build.assert_called_once()

    def test_evaluate_command_dispatches(self) -> None:
        main_module = importlib.import_module("reli.cli.main")
        with patch.object(
            main_module,
            "run_evaluate",
            return_value=0,
        ) as evaluate:
            result = main(
                [
                    "evaluate",
                    "--config",
                    "configs/evaluation/vidore_v1.yaml",
                    "--embedding-root",
                    "artifacts/evaluation",
                    "--output-dir",
                    "outputs/evaluation",
                ]
            )
        self.assertEqual(result, 0)
        evaluate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
