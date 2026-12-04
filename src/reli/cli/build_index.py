"""Command handler for portable ReLI index construction."""

from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

from reli.indexing.build import build_index_bundle
from reli.indexing.config import load_build_index_config


def run_build_index(args: Namespace) -> int:
    """Build sparse access and packed recovery artifacts."""

    if args.output_dir is None:
        raise ValueError("build-index requires --output-dir")
    config = load_build_index_config(Path(args.config))
    result = build_index_bundle(
        config,
        embedding_dir=Path(args.embedding_dir),
        checkpoint=Path(args.checkpoint),
        output_dir=Path(args.output_dir),
        device=args.device,
        resume=bool(args.resume),
    )
    print(json.dumps(asdict(result), sort_keys=True))
    return 0


__all__ = ["run_build_index"]
