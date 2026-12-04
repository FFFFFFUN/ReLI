"""Top-level command-line interface."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .build_evidence import run_build_evidence
from .build_index import run_build_index
from .evaluate import run_evaluate
from .extract_embeddings import run_extract_embeddings
from .train import run_train


COMMAND_HELP = {
    "extract-embeddings": "Extract page and query embeddings from a frozen backbone.",
    "build-evidence": "Build retrieval-evidence weights for SAE training.",
    "train": "Train a Top-K sparse autoencoder.",
    "build-index": "Build sparse access and recovery-code stores.",
    "evaluate": "Evaluate ReLI or a supported control system.",
}


def build_parser() -> argparse.ArgumentParser:
    """Create the public ReLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="reli",
        description="Reconstructive Late Interaction for visual document retrieval.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, help_text in COMMAND_HELP.items():
        command = subparsers.add_parser(name, help=help_text, description=help_text)
        command.add_argument("--config", type=Path, required=True, help="Path to a YAML configuration.")
        command.add_argument("--device", help="Runtime device override, such as cuda:0 or cpu.")
        command.add_argument(
            "--output-dir",
            type=Path,
            required=name in {
                "extract-embeddings",
                "build-evidence",
                "train",
                "build-index",
                "evaluate",
            },
            help="Output-directory override.",
        )
        command.add_argument("--resume", action="store_true", help="Resume an interrupted compatible run.")
        if name == "extract-embeddings":
            command.add_argument(
                "--data-dir",
                type=Path,
                help=(
                    "Optional local dataset root. Omit for Hugging Face "
                    "ViDoRe or training sources."
                ),
            )
            command.add_argument(
                "--cache-dir",
                type=Path,
                help="Optional Hugging Face cache directory.",
            )
        elif name == "build-evidence":
            command.add_argument(
                "--embedding-dir",
                type=Path,
                required=True,
                help="Completed reli.embedding.v1 training artifact.",
            )
        elif name == "train":
            command.add_argument(
                "--embedding-dir",
                type=Path,
                required=True,
                help="Completed reli.embedding.v1 training artifact.",
            )
            command.add_argument(
                "--evidence-dir",
                type=Path,
                required=True,
                help="Completed reli.evidence.v1 artifact.",
            )
        elif name == "build-index":
            command.add_argument(
                "--embedding-dir",
                type=Path,
                required=True,
                help="Completed reli.embedding.v1 evaluation artifact.",
            )
            command.add_argument(
                "--checkpoint",
                type=Path,
                required=True,
                help="Completed ReLI SAE checkpoint.",
            )
        elif name == "evaluate":
            command.add_argument(
                "--embedding-root",
                type=Path,
                required=True,
                help=(
                    "Root containing evaluation embedding artifacts at the "
                    "configured relative dataset paths."
                ),
            )
            command.add_argument(
                "--index-root",
                type=Path,
                help=(
                    "Root containing ReLI index bundles. Required by ReLI "
                    "and Stored-Dense."
                ),
            )
            command.add_argument(
                "--checkpoint",
                type=Path,
                help=(
                    "SAE checkpoint used only when creating a missing minimal "
                    "serving artifact."
                ),
            )
            command.add_argument(
                "--serving-state-root",
                type=Path,
                help=(
                    "Minimal SAE serving artifact to load or create. Required "
                    "by ReLI and Stored-Dense."
                ),
            )
            command.add_argument(
                "--dense-store-root",
                type=Path,
                help=(
                    "Root containing normalized dense page stores. Required "
                    "by the uncompressed and Stored-Dense systems."
                ),
            )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse and dispatch a ReLI command."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "extract-embeddings":
        return run_extract_embeddings(args)
    if args.command == "build-evidence":
        return run_build_evidence(args)
    if args.command == "train":
        return run_train(args)
    if args.command == "build-index":
        return run_build_index(args)
    if args.command == "evaluate":
        return run_evaluate(args)
    parser.error(f"unsupported command: {args.command!r}")
    return 2
