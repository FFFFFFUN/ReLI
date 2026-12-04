from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import unittest

import numpy as np

from reli.indexing.bm25 import (
    CsrBm25Index,
    SparseSearchConfig,
)


class CsrBm25IndexTest(unittest.TestCase):
    def setUp(self) -> None:
        self.document_ids = ["page-c", "page-a", "page-d", "page-b"]
        self.page_bows = [
            {0: 2.0, 1: 1.0},
            {0: 1.0, 2: 3.0},
            {1: 4.0, 2: 1.0},
            {3: 1.0},
        ]
        self.index = CsrBm25Index.from_page_bows(
            document_ids=self.document_ids,
            page_bows=self.page_bows,
            dictionary_size=5,
            k1=1.5,
            b=0.75,
        )

    def test_builds_expected_csr_arrays(self) -> None:
        np.testing.assert_array_equal(
            self.index.offsets,
            np.asarray([0, 2, 4, 6, 7, 7], dtype=np.int64),
        )
        np.testing.assert_array_equal(
            self.index.posting_document_indices,
            np.asarray([0, 1, 0, 2, 1, 2, 3], dtype=np.int32),
        )
        np.testing.assert_array_equal(
            self.index.document_frequencies,
            np.asarray([2, 2, 2, 1, 0], dtype=np.int32),
        )
        np.testing.assert_allclose(
            self.index.document_lengths,
            np.asarray([3, 4, 5, 1], dtype=np.float32),
            rtol=0,
            atol=0,
        )

    def test_weighted_bm25_matches_direct_float32_computation(self) -> None:
        query = {0: 1.2, 1: 0.7, 2: 0.5}
        result = self.index.search(
            query,
            top_m=4,
            config=SparseSearchConfig(query_top_m=None),
        )
        expected = np.zeros(4, dtype=np.float32)
        average_length = float(
            np.mean(self.index.document_lengths)
        )
        for feature, query_weight in query.items():
            start, end = (
                int(self.index.offsets[feature]),
                int(self.index.offsets[feature + 1]),
            )
            documents = self.index.posting_document_indices[start:end]
            tf = self.index.term_frequencies[start:end]
            denominator = tf + 1.5 * (
                1 - 0.75
                + 0.75
                * self.index.document_lengths[documents]
                / average_length
            )
            contribution = (
                query_weight
                * float(self.index.inverse_document_frequencies[feature])
                * tf
                * 2.5
                / denominator
            )
            expected[documents] += contribution.astype(np.float32)
        positive = np.flatnonzero(expected > 0)
        order = np.lexsort((positive, -expected[positive]))
        expected_documents = positive[order]
        expected_scores = expected[expected_documents]
        self.assertEqual(
            result.document_indices,
            tuple(expected_documents.tolist()),
        )
        self.assertEqual(
            result.candidate_ids,
            tuple(self.document_ids[index] for index in expected_documents),
        )
        np.testing.assert_allclose(
            np.asarray(result.scores, dtype=np.float32),
            expected_scores,
            rtol=0,
            atol=0,
        )

    def test_query_pruning_and_posting_budget_match_formal_order(self) -> None:
        query = {0: 0.5, 1: 2.0, 2: 1.0, 4: 100.0, 99: 1.0}
        config = SparseSearchConfig(
            query_top_m=2,
            query_prune_score="weight_idf",
            posting_budget=2,
        )
        result = self.index.search(query, top_m=4, config=config)
        self.assertEqual(result.stats.query_nnz_raw, 5)
        self.assertEqual(result.stats.query_nnz_after_filter, 2)
        self.assertEqual(result.stats.query_nnz_used, 1)
        self.assertEqual(result.stats.skipped_by_oov, 2)
        self.assertEqual(result.stats.skipped_by_posting_budget, 1)
        self.assertEqual(result.stats.postings_budget_used, 2)
        self.assertEqual(result.stats.postings_traversed, 2)

    def test_top_m_ties_are_resolved_by_source_document_order(self) -> None:
        index = CsrBm25Index.from_page_bows(
            document_ids=["z", "a", "m", "b"],
            page_bows=[{0: 1.0}] * 4,
            dictionary_size=2,
        )
        result = index.search({0: 1.0}, top_m=2)
        self.assertEqual(result.document_indices, (0, 1))
        self.assertEqual(result.candidate_ids, ("z", "a"))

    def test_reused_accumulators_do_not_leak_scores_between_queries(self) -> None:
        first = self.index.search({0: 1.0}, top_m=4)
        second = self.index.search({3: 1.0}, top_m=4)
        third = self.index.search({0: 1.0}, top_m=4)
        self.assertEqual(first.candidate_ids, third.candidate_ids)
        self.assertEqual(first.scores, third.scores)
        self.assertEqual(second.candidate_ids, ("page-b",))

    def test_concurrent_searches_do_not_share_partial_scores(self) -> None:
        queries = ({0: 1.0}, {1: 0.5, 2: 2.0}, {3: 1.0})
        expected = tuple(
            self.index.search(query, top_m=4).candidate_ids
            for query in queries
        )

        def run(position: int) -> tuple[str, ...]:
            return self.index.search(
                queries[position % len(queries)],
                top_m=4,
            ).candidate_ids

        with ThreadPoolExecutor(max_workers=8) as executor:
            actual = tuple(executor.map(run, range(96)))
        self.assertEqual(
            actual,
            tuple(expected[index % len(expected)] for index in range(96)),
        )

    def test_empty_and_oov_queries_return_empty_shortlists(self) -> None:
        self.assertEqual(
            self.index.search({}, top_m=10).candidate_ids, ()
        )
        result = self.index.search({99: 4.0}, top_m=10)
        self.assertEqual(result.candidate_ids, ())
        self.assertEqual(result.stats.skipped_by_oov, 1)

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unique"):
            CsrBm25Index.from_page_bows(
                document_ids=["same", "same"],
                page_bows=[{}, {}],
                dictionary_size=2,
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            CsrBm25Index.from_page_bows(
                document_ids=["page"],
                page_bows=[{0: float("nan")}],
                dictionary_size=2,
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            self.index.search({0: float("inf")}, top_m=2)
        with self.assertRaisesRegex(ValueError, "positive"):
            self.index.search({0: 1.0}, top_m=0)


if __name__ == "__main__":
    unittest.main()
