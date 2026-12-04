"""Command handler for recovery-oriented SAE training."""

from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import asdict

from reli.training.config import load_train_config
from reli.training.trainer import train_sae


def run_train(args: Namespace) -> int:
    """Train one SAE from a strict paper-profile configuration."""

    config = load_train_config(args.config)
    result = train_sae(
        config,
        embedding_dir=args.embedding_dir,
        evidence_dir=args.evidence_dir,
        output_dir=args.output_dir,
        device=args.device,
        resume=bool(args.resume),
    )
    print(json.dumps(asdict(result), sort_keys=True))
    return 0


__all__ = ["run_train"]
