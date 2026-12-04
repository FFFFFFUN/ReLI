from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from reli.retrieval.maxsim import maxsim_scores, stable_rank
from reli.retrieval.reconstruction import reconstruct_shortlisted_pages
from reli.retrieval.reranking import streaming_rerank
from reli.storage.recovery import (
    PackedRecoveryCodeStore,
    RecoveryCodePage,
    write_recovery_code_store,
)


def _fixture(root: Path) -> tuple[PackedRecoveryCodeStore, torch.Tensor, torch.Tensor]:
    decoder_atoms = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.5],
        ],
        dtype=torch.float16,
    )
    pre_bias = torch.tensor([0.125, -0.25, 0.5], dtype=torch.float16)
    pages = [
        RecoveryCodePage(
            "page-a",
            torch.tensor([[0, 3], [1, 4]], dtype=torch.int16),
            torch.tensor([[0.75, 0.5], [1.0, 0.25]], dtype=torch.float16),
        ),
        RecoveryCodePage(
            "page-b",
            torch.tensor([[2, 4]], dtype=torch.int16),
            torch.tensor([[1.0, 0.125]], dtype=torch.float16),
        ),
        RecoveryCodePage(
            "page-c",
            torch.tensor([[3, 0], [4, 2], [1, 0]], dtype=torch.int16),
            torch.tensor(
                [[0.5, 0.125], [0.75, 0.25], [0.5, 0.25]],
                dtype=torch.float16,
            ),
        ),
        # Same codes as page-b provide an exact-score tie.
        RecoveryCodePage(
            "page-d",
            torch.tensor([[2, 4]], dtype=torch.int16),
            torch.tensor([[1.0, 0.125]], dtype=torch.float16),
        ),
    ]
    write_recovery_code_store(
        root,
        pages,
        recovery_k=2,
        dictionary_size=5,
        input_dim=3,
    )
    return PackedRecoveryCodeStore(root), decoder_atoms, pre_bias


def _query() -> torch.Tensor:
    query = torch.tensor(
        [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
        dtype=torch.float32,
    )
    return torch.nn.functional.normalize(query, dim=-1)


class StreamingRerankTest(unittest.TestCase):
    def test_streaming_batches_match_one_shot_reconstruction_and_maxsim(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store, decoder, bias = _fixture(Path(temporary) / "codes")
            candidates = ("page-c", "page-a", "page-d", "page-b")
            try:
                one_shot = reconstruct_shortlisted_pages(
                    store,
                    candidates,
                    decoder,
                    bias,
                    backend="torch",
                    chunk_tokens=100,
                    l2_normalize=True,
                )
                expected_scores = maxsim_scores(_query(), one_shot.pages).cpu()
                expected_ids, expected_ranked_scores = stable_rank(
                    candidates,
                    expected_scores,
                )
                with patch.object(store, "gather", wraps=store.gather) as gather:
                    result = streaming_rerank(
                        _query(),
                        candidates,
                        store,
                        decoder,
                        bias,
                        candidate_page_batch_size=2,
                        chunk_tokens=2,
                        backend="auto",
                    )
                self.assertEqual(
                    [tuple(call.args[0]) for call in gather.call_args_list],
                    [
                        ("page-c", "page-a"),
                        ("page-d", "page-b"),
                    ],
                )
                self.assertEqual(result.candidate_ids, candidates)
                self.assertEqual(result.backend, "torch")
                self.assertTrue(torch.equal(result.scores, expected_scores))
                self.assertEqual(result.ranked_ids, expected_ids)
                self.assertTrue(
                    torch.equal(result.ranked_scores, expected_ranked_scores)
                )
                tied = [
                    page_id
                    for page_id in result.ranked_ids
                    if page_id in {"page-d", "page-b"}
                ]
                self.assertEqual(tied, ["page-d", "page-b"])
            finally:
                store.close()

    def test_rank_limit_and_empty_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store, decoder, bias = _fixture(Path(temporary) / "codes")
            try:
                limited = streaming_rerank(
                    _query(),
                    ("page-a", "page-b", "page-c"),
                    store,
                    decoder,
                    bias,
                    rank_limit=2,
                )
                self.assertEqual(len(limited.ranked_ids), 2)
                self.assertEqual(limited.ranked_scores.shape, (2,))

                empty = streaming_rerank(
                    _query(),
                    (),
                    store,
                    decoder,
                    bias,
                )
                self.assertEqual(empty.candidate_ids, ())
                self.assertEqual(empty.ranked_ids, ())
                self.assertEqual(empty.scores.dtype, torch.float32)
                self.assertEqual(empty.scores.shape, (0,))
            finally:
                store.close()

    def test_invalid_query_candidates_and_batch_size_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store, decoder, bias = _fixture(Path(temporary) / "codes")
            try:
                with self.assertRaisesRegex(ValueError, "L2-normalized"):
                    streaming_rerank(
                        torch.ones(2, 3),
                        ("page-a",),
                        store,
                        decoder,
                        bias,
                    )
                with self.assertRaisesRegex(ValueError, "unique"):
                    streaming_rerank(
                        _query(),
                        ("page-a", "page-a"),
                        store,
                        decoder,
                        bias,
                    )
                with self.assertRaisesRegex(
                    ValueError,
                    "candidate_page_batch_size",
                ):
                    streaming_rerank(
                        _query(),
                        ("page-a",),
                        store,
                        decoder,
                        bias,
                        candidate_page_batch_size=0,
                    )
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
