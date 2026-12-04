"""Run one ReLI query from local serving artifacts.

The example does not load a VDR backbone. ``--query`` is a NumPy array
containing the precomputed dense query-token embeddings with shape
``[tokens, dimension]``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from reli import ReLIRetrievalConfig, ReLIRetriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--serving-state", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--access-budget", type=int, required=True)
    parser.add_argument("--recovery-budget", type=int, required=True)
    parser.add_argument("--candidate-budget", type=int, default=100)
    parser.add_argument("--query-feature-budget", type=int, default=70)
    parser.add_argument("--rank-limit", type=int, default=5)
    parser.add_argument(
        "--backend",
        choices=("torch", "triton", "auto"),
        default="auto",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser


def load_query(path: Path) -> torch.Tensor:
    values = np.load(path, allow_pickle=False)
    if values.ndim != 2 or min(values.shape) <= 0:
        raise ValueError("query array must have shape [tokens, dimension]")
    if not np.issubdtype(values.dtype, np.floating):
        raise TypeError("query array must use a floating-point dtype")
    if not bool(np.isfinite(values).all()):
        raise ValueError("query array contains NaN or Inf")
    return torch.from_numpy(
        np.ascontiguousarray(values, dtype=np.float32)
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    query = load_query(args.query)
    config = ReLIRetrievalConfig(
        access_budget=args.access_budget,
        recovery_budget=args.recovery_budget,
        candidate_budget=args.candidate_budget,
        query_feature_budget=args.query_feature_budget,
        candidate_page_batch_size=32,
        reconstruction_chunk_tokens=8192,
        reconstruction_backend=args.backend,
    )

    with ReLIRetriever.from_serving_artifacts(
        args.bundle,
        args.serving_state,
        config,
        device=args.device,
    ) as retriever:
        result = retriever.search(query, rank_limit=args.rank_limit)

    print(
        json.dumps(
            {
                "ranked_page_ids": list(result.ranked_page_ids),
                "ranked_scores": list(result.ranked_scores),
                "candidate_page_ids": list(result.candidate_page_ids),
                "reconstruction_backend": result.reconstruction_backend,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
