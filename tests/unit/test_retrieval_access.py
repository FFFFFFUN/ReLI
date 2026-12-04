from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from reli.indexing.bm25 import (
    CsrBm25Index,
    SparseSearchConfig,
)
from reli.representation.aggregation import aggregate_query_access_codes
from reli.representation.codes import SparseTokenCodes
from reli.retrieval.access import (
    retrieve_candidates,
    retrieve_candidates_prepared,
)
from reli.sae.model import TopKSparseAutoencoder


def _sae() -> TopKSparseAutoencoder:
    model = TopKSparseAutoencoder(
        input_dim=3,
        dict_size=5,
        top_k=2,
        init_decoder_from_encoder=False,
    )
    with torch.no_grad():
        model.pre_bias.copy_(torch.tensor([0.1, -0.2, 0.3]))
        model.encoder.weight.copy_(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.5, 0.5, 0.0],
                    [-0.5, 0.0, 0.5],
                ]
            )
        )
        model.encoder.bias.copy_(
            torch.tensor([0.0, 0.1, -0.1, 0.2, 0.0])
        )
    return model


def _index() -> CsrBm25Index:
    return CsrBm25Index.from_page_bows(
        document_ids=["page-3", "page-1", "page-2", "page-4"],
        page_bows=[
            {0: 2.0, 3: 1.0},
            {1: 2.0, 2: 0.5},
            {0: 0.5, 2: 3.0, 4: 1.0},
            {1: 0.5, 3: 2.5},
        ],
        dictionary_size=5,
        k1=1.5,
        b=0.75,
    )


class OnlineQueryAccessTest(unittest.TestCase):
    def test_matches_manual_lower_level_composition(self) -> None:
        model = _sae()
        index = _index()
        query = torch.tensor(
            [[3.0, 4.0, 0.0], [0.0, 2.0, 1.0]],
            dtype=torch.float16,
        )
        original = query.clone()

        result = retrieve_candidates(
            query,
            sae=model,
            index=index,
            access_budget=3,
            candidate_budget=3,
            query_feature_budget=2,
        )

        normalized = F.normalize(query.float(), p=2, dim=-1)
        indices, values, _ = model.encode_topk(normalized, top_k=3)
        vector = aggregate_query_access_codes(
            SparseTokenCodes(indices, values, dict_size=5)
        )
        expected = index.search(
            vector.as_mapping(),
            top_m=3,
            config=SparseSearchConfig(
                query_top_m=2,
                query_prune_score="weight_idf_power",
                query_idf_power=1.0,
                posting_budget=None,
                query_min_idf_percentile=0.0,
                min_idf=0.0,
                max_df_ratio=1.0,
                max_posting_len=None,
            ),
        )

        self.assertTrue(torch.equal(query, original))
        self.assertEqual(
            result.normalized_query_embeddings.dtype,
            torch.float32,
        )
        self.assertTrue(
            torch.equal(result.normalized_query_embeddings, normalized)
        )
        self.assertTrue(
            torch.equal(result.query_access_codes.indices, indices)
        )
        self.assertTrue(
            torch.equal(result.query_access_codes.values, values)
        )
        np.testing.assert_array_equal(
            result.query_access_vector.feature_ids,
            vector.feature_ids,
        )
        np.testing.assert_array_equal(
            result.query_access_vector.weights,
            vector.weights,
        )
        self.assertEqual(
            result.candidates.candidate_ids,
            expected.candidate_ids,
        )
        self.assertEqual(
            result.candidates.document_indices,
            expected.document_indices,
        )
        self.assertEqual(result.candidates.scores, expected.scores)

    def test_formal_config_and_public_budgets_are_forwarded(self) -> None:
        model = _sae()
        index = _index()
        query = torch.tensor([[1.0, 2.0, 3.0]])

        with patch.object(index, "search", wraps=index.search) as search:
            result = retrieve_candidates(
                query,
                sae=model,
                index=index,
                access_budget=4,
                candidate_budget=2,
                query_feature_budget=1,
            )

        self.assertEqual(result.query_access_codes.budget, 4)
        self.assertEqual(search.call_count, 1)
        kwargs = search.call_args.kwargs
        self.assertEqual(kwargs["top_m"], 2)
        self.assertEqual(
            kwargs["config"],
            SparseSearchConfig(
                query_top_m=1,
                query_prune_score="weight_idf_power",
                query_idf_power=1.0,
                posting_budget=None,
                query_min_idf_percentile=0.0,
                min_idf=0.0,
                max_df_ratio=1.0,
                max_posting_len=None,
            ),
        )

    def test_retains_original_normalized_query_for_maxsim(self) -> None:
        result = retrieve_candidates(
            torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]]),
            sae=_sae(),
            index=_index(),
            access_budget=2,
            candidate_budget=4,
        )

        norms = result.normalized_query_embeddings.norm(dim=-1)
        self.assertTrue(torch.allclose(norms, torch.tensor([1.0, 0.0])))
        self.assertEqual(
            tuple(result.normalized_query_embeddings.shape),
            (2, 3),
        )

    def test_prepared_entry_does_not_normalize_again(self) -> None:
        model = _sae()
        index = _index()
        query = F.normalize(
            torch.tensor(
                [[3.0, 4.0, 0.0], [0.0, 2.0, 1.0]],
                dtype=torch.float32,
            ),
            p=2,
            dim=-1,
        ).contiguous()
        expected = retrieve_candidates(
            query,
            sae=model,
            index=index,
            access_budget=3,
            candidate_budget=3,
            query_feature_budget=2,
        )

        with patch(
            "reli.retrieval.access.F.normalize",
            side_effect=AssertionError("prepared query was normalized twice"),
        ):
            actual = retrieve_candidates_prepared(
                query,
                sae=model,
                index=index,
                access_budget=3,
                candidate_budget=3,
                query_feature_budget=2,
            )

        self.assertTrue(
            torch.equal(
                actual.normalized_query_embeddings,
                query,
            )
        )
        self.assertEqual(
            actual.candidates.candidate_ids,
            expected.candidates.candidate_ids,
        )
        self.assertEqual(
            actual.candidates.scores,
            expected.candidates.scores,
        )

    def test_invalid_inputs_fail_closed(self) -> None:
        model = _sae()
        index = _index()
        query = torch.ones(2, 3)

        wrong_index = CsrBm25Index.from_page_bows(
            document_ids=["page"],
            page_bows=[{0: 1.0}],
            dictionary_size=4,
        )
        with self.assertRaisesRegex(ValueError, "dictionary sizes"):
            retrieve_candidates(
                query,
                sae=model,
                index=wrong_index,
                access_budget=2,
                candidate_budget=1,
            )
        with self.assertRaisesRegex(ValueError, "access_budget"):
            retrieve_candidates(
                query,
                sae=model,
                index=index,
                access_budget=0,
                candidate_budget=1,
            )
        with self.assertRaisesRegex(ValueError, "candidate_budget"):
            retrieve_candidates(
                query,
                sae=model,
                index=index,
                access_budget=2,
                candidate_budget=0,
            )
        with self.assertRaisesRegex(ValueError, "query_feature_budget"):
            retrieve_candidates(
                query,
                sae=model,
                index=index,
                access_budget=2,
                candidate_budget=1,
                query_feature_budget=0,
            )
        with self.assertRaisesRegex(ValueError, "shape"):
            retrieve_candidates(
                torch.ones(3),
                sae=model,
                index=index,
                access_budget=2,
                candidate_budget=1,
            )
        with self.assertRaisesRegex(ValueError, "input dimension"):
            retrieve_candidates(
                torch.ones(2, 4),
                sae=model,
                index=index,
                access_budget=2,
                candidate_budget=1,
            )


if __name__ == "__main__":
    unittest.main()
