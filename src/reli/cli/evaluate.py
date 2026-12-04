"""CLI entry point for unified ReLI evaluation."""

from __future__ import annotations

from argparse import Namespace

from reli.evaluation.config import load_evaluation_config
from reli.evaluation.runner import run_evaluation


def run_evaluate(args: Namespace) -> int:
    """Run one system evaluation from portable config and runtime roots."""

    config = load_evaluation_config(args.config)
    run_evaluation(
        config,
        embedding_root=args.embedding_root,
        output_dir=args.output_dir,
        index_root=args.index_root,
        checkpoint=args.checkpoint,
        serving_state_root=args.serving_state_root,
        dense_store_root=args.dense_store_root,
        device=args.device,
        resume=bool(args.resume),
    )
    return 0


__all__ = ["run_evaluate"]
