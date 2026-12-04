"""Command handler for retrieval-evidence construction."""

from __future__ import annotations

import json
from argparse import Namespace

from reli.training import build_evidence_artifact
from reli.training.config import load_build_evidence_config


def run_build_evidence(args: Namespace) -> int:
    """Build one evidence artifact and print its portable summary."""

    config = load_build_evidence_config(args.config)
    manifest = build_evidence_artifact(
        args.embedding_dir,
        args.output_dir,
        config=config.evidence,
        device=args.device or "cpu",
        resume=bool(args.resume),
    )
    print(
        json.dumps(
            {
                "schema": manifest.schema,
                "semantic_config_hash": manifest.semantic_config_hash,
                "counts": dict(manifest.counts),
            },
            sort_keys=True,
        )
    )
    return 0


__all__ = ["run_build_evidence"]
