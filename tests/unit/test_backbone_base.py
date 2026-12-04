from __future__ import annotations

import unittest

import torch

from reli.backbones.base import FrozenVDRAdapter, PageEmbedding
from reli.backbones.utils import select_page_tokens, to_device


class _FakeModel:
    def __init__(self) -> None:
        self.eval_called = False
        self.requires_grad_value = True

    def eval(self):
        self.eval_called = True
        return self

    def requires_grad_(self, value: bool):
        self.requires_grad_value = value
        return self


class _FakeAdapter(FrozenVDRAdapter):
    model_key = "fake"
    model_family = "fake"

    def load(self):
        self.fake_model = _FakeModel()
        return self._finalize_load(
            model=self.fake_model,
            processor=object(),
            embed_dim=self.expected_dim,
        )

    def _encode_pages(self, images, page_token_mode):
        del page_token_mode
        return [
            PageEmbedding(
                embeddings=torch.ones(2, self.expected_dim, dtype=torch.bfloat16),
                visual_mask=torch.tensor([True, False]),
            )
            for _ in images
        ]

    def _encode_queries(self, query_texts):
        return [
            torch.ones(3, self.expected_dim, dtype=torch.bfloat16)
            for _ in query_texts
        ]


class FrozenVDRAdapterTest(unittest.TestCase):
    def adapter(self) -> _FakeAdapter:
        return _FakeAdapter(model_id="fake/model", device="cpu", expected_dim=4)

    def test_context_loads_freezes_and_closes(self) -> None:
        adapter = self.adapter()
        with adapter as loaded:
            self.assertTrue(loaded.is_loaded)
            self.assertTrue(loaded.fake_model.eval_called)
            self.assertFalse(loaded.fake_model.requires_grad_value)
            self.assertEqual(loaded.embed_dim, 4)
        self.assertFalse(adapter.is_loaded)
        self.assertIsNone(adapter.model)
        adapter.close()

    def test_page_and_query_output_contract(self) -> None:
        adapter = self.adapter().load()
        pages = adapter.encode_pages([object()], "all_valid")
        queries = adapter.encode_queries(["query"])
        self.assertEqual(pages[0].embeddings.shape, (2, 4))
        self.assertEqual(pages[0].visual_mask.dtype, torch.bool)
        self.assertEqual(queries[0].shape, (3, 4))

    def test_public_encoding_requires_loaded_adapter(self) -> None:
        adapter = self.adapter()
        with self.assertRaisesRegex(RuntimeError, "call load"):
            adapter.encode_pages([object()], "all_valid")
        with self.assertRaisesRegex(RuntimeError, "call load"):
            adapter.encode_queries(["query"])

    def test_page_validation_rejects_wrong_dimension_and_dtype(self) -> None:
        adapter = self.adapter()
        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            adapter.validate_page_outputs(
                [
                    PageEmbedding(
                        torch.ones(2, 3, dtype=torch.bfloat16),
                        torch.ones(2, dtype=torch.bool),
                    )
                ]
            )
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            adapter.validate_page_outputs(
                [
                    PageEmbedding(
                        torch.ones(2, 4),
                        torch.ones(2, dtype=torch.bool),
                    )
                ]
            )

    def test_query_validation_rejects_nonfinite_values(self) -> None:
        adapter = self.adapter()
        query = torch.ones(2, 4, dtype=torch.bfloat16)
        query[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            adapter.validate_query_outputs([query])

    def test_tensor_utilities_are_lightweight_and_validate_alignment(self) -> None:
        batch = {"tensor": torch.ones(1), "metadata": "kept"}
        moved = to_device(batch, "cpu")
        self.assertEqual(moved["tensor"].device.type, "cpu")
        self.assertEqual(moved["metadata"], "kept")

        embeddings = torch.arange(12).reshape(3, 4)
        selected, mask = select_page_tokens(
            embeddings, torch.tensor([True, False, True]), "visual_only"
        )
        self.assertEqual(selected.shape, (2, 4))
        self.assertTrue(bool(mask.all()))
        with self.assertRaisesRegex(ValueError, "align"):
            select_page_tokens(
                embeddings, torch.tensor([True, False]), "all_valid"
            )


if __name__ == "__main__":
    unittest.main()
