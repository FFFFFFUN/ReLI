from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from reli.indexing.bm25 import CsrBm25Index
from reli.retrieval.system import ReLIRetrievalConfig, ReLIRetriever
from reli.sae.model import TopKSparseAutoencoder
from reli.storage.recovery import (
    PackedRecoveryCodeStore,
    RecoveryCodePage,
    write_recovery_code_store,
)


def _sae() -> TopKSparseAutoencoder:
    model = TopKSparseAutoencoder(
        input_dim=2,
        dict_size=4,
        top_k=2,
        dead_threshold_steps=10,
    )
    with torch.no_grad():
        model.pre_bias.zero_()
        model.encoder.weight.zero_()
        model.encoder.bias.zero_()
        model.encoder.weight[0] = torch.tensor([2.0, 0.0])
        model.encoder.weight[1] = torch.tensor([0.0, 1.0])
        model.decoder.weight.zero_()
        model.decoder.weight[:, 0] = torch.tensor([1.0, 0.0])
        model.decoder.weight[:, 1] = torch.tensor([0.0, 1.0])
    return model.eval()


def _store(root: Path) -> PackedRecoveryCodeStore:
    write_recovery_code_store(
        root,
        [
            RecoveryCodePage(
                "page-a",
                torch.tensor([[0]], dtype=torch.int64),
                torch.tensor([[1.0]], dtype=torch.float32),
            ),
            RecoveryCodePage(
                "page-b",
                torch.tensor([[0]], dtype=torch.int64),
                torch.tensor([[0.25]], dtype=torch.float32),
            ),
        ],
        recovery_k=1,
        dictionary_size=4,
        input_dim=2,
    )
    return PackedRecoveryCodeStore(root)


class ReLIRetrieverTest(unittest.TestCase):
    def test_sparse_access_then_dense_reranking(self) -> None:
        index = CsrBm25Index.from_page_bows(
            document_ids=["page-a", "page-b"],
            page_bows=[{0: 1.0}, {0: 0.25}],
            dictionary_size=4,
        )
        with tempfile.TemporaryDirectory() as temporary:
            store = _store(Path(temporary) / "recovery")
            retriever = ReLIRetriever(
                sae=_sae(),
                index=index,
                recovery_store=store,
                config=ReLIRetrievalConfig(
                    access_budget=1,
                    recovery_budget=1,
                    candidate_budget=2,
                    query_feature_budget=2,
                    reconstruction_backend="torch",
                ),
            )

            result = retriever.search(torch.tensor([[3.0, 0.0]]))

        self.assertEqual(result.candidate_ids, ("page-a", "page-b"))
        self.assertEqual(
            result.candidate_page_ids,
            result.candidate_ids,
        )
        self.assertEqual(result.ranked_page_ids, ("page-a", "page-b"))
        self.assertEqual(result.ranked_scores, (1.0, 1.0))
        self.assertEqual(result.reconstruction_backend, "torch")

    def test_rejects_page_order_mismatch(self) -> None:
        index = CsrBm25Index.from_page_bows(
            document_ids=["page-b", "page-a"],
            page_bows=[{0: 1.0}, {0: 1.0}],
            dictionary_size=4,
        )
        with tempfile.TemporaryDirectory() as temporary:
            store = _store(Path(temporary) / "recovery")

            with self.assertRaisesRegex(ValueError, "different page order"):
                ReLIRetriever(
                    sae=_sae(),
                    index=index,
                    recovery_store=store,
                    config=ReLIRetrievalConfig(
                        access_budget=1,
                        recovery_budget=1,
                    ),
                )


if __name__ == "__main__":
    unittest.main()
