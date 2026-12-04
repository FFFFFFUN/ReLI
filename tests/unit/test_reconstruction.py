from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from reli.retrieval.reconstruction import (
    SUPPORTED_TRITON_TOP_K,
    decode_packed_tokens,
    reconstruct_shortlisted_pages,
    resolve_reconstruction_backend,
    triton_is_available,
)
from reli.storage.recovery import (
    PackedRecoveryCodeStore,
    RecoveryCodePage,
    write_recovery_code_store,
)


class ReconstructionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.decoder_atoms = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.5, 0.5, 0.0],
            ],
            dtype=torch.float16,
        )
        self.pre_bias = torch.tensor([0.125, -0.25, 0.5], dtype=torch.float16)
        self.indices = torch.tensor(
            [[0, 3], [2, 1], [3, 2]],
            dtype=torch.int16,
        )
        self.values = torch.tensor(
            [[0.75, 0.5], [1.0, 0.25], [0.5, 0.125]],
            dtype=torch.float16,
        )

    def reference(self) -> torch.Tensor:
        atoms = F.embedding(self.indices.long(), self.decoder_atoms)
        products = atoms * self.values.unsqueeze(-1)
        return products.float().sum(dim=1) + self.pre_bias.float()

    def test_torch_backend_matches_fp16_product_fp32_sum_reference(self) -> None:
        expected = self.reference()
        actual = decode_packed_tokens(
            self.indices,
            self.values,
            self.decoder_atoms,
            self.pre_bias,
            backend="torch",
            chunk_tokens=2,
            l2_normalize=False,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        normalized = decode_packed_tokens(
            self.indices,
            self.values,
            self.decoder_atoms,
            self.pre_bias,
            backend="torch",
            chunk_tokens=1,
            l2_normalize=True,
        )
        torch.testing.assert_close(
            normalized,
            F.normalize(expected, p=2, dim=-1),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            normalized.norm(dim=-1),
            torch.ones(3),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_shortlist_page_and_token_boundaries_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "codes"
            write_recovery_code_store(
                root,
                [
                    RecoveryCodePage(
                        "a",
                        self.indices[:2],
                        self.values[:2],
                    ),
                    RecoveryCodePage(
                        "empty",
                        torch.empty(0, 2, dtype=torch.int16),
                        torch.empty(0, 2, dtype=torch.float16),
                    ),
                    RecoveryCodePage(
                        "b",
                        self.indices[2:],
                        self.values[2:],
                    ),
                ],
                recovery_k=2,
                dictionary_size=4,
                input_dim=3,
            )
            with PackedRecoveryCodeStore(root) as store:
                result = reconstruct_shortlisted_pages(
                    store,
                    ["b", "empty", "a", "b"],
                    self.decoder_atoms,
                    self.pre_bias,
                    backend="auto",
                    chunk_tokens=2,
                    l2_normalize=False,
                )
            self.assertEqual(result.backend, "torch")
            self.assertEqual(result.page_ids, ("b", "empty", "a", "b"))
            self.assertEqual(result.page_positions, (2, 1, 0, 2))
            self.assertEqual([page.shape[0] for page in result.pages], [1, 0, 2, 1])
            expected = self.reference()
            torch.testing.assert_close(result.pages[0], expected[2:3], rtol=0, atol=0)
            torch.testing.assert_close(result.pages[2], expected[:2], rtol=0, atol=0)
            torch.testing.assert_close(result.pages[3], expected[2:3], rtol=0, atol=0)

    def test_auto_falls_back_and_explicit_triton_fails_clearly_on_cpu(self) -> None:
        for recovery_k in (64, 128):
            with self.subTest(recovery_k=recovery_k):
                self.assertEqual(
                    resolve_reconstruction_backend(
                        "auto",
                        decoder_atoms=self.decoder_atoms,
                        recovery_k=recovery_k,
                    ),
                    "torch",
                )
                with self.assertRaisesRegex(
                    RuntimeError,
                    "not installed|CUDA-resident",
                ):
                    resolve_reconstruction_backend(
                        "triton",
                        decoder_atoms=self.decoder_atoms,
                        recovery_k=recovery_k,
                    )

    def test_triton_top_k_contract(self) -> None:
        self.assertEqual(
            SUPPORTED_TRITON_TOP_K,
            frozenset({8, 16, 32, 64, 128}),
        )

    def test_input_validation_is_fail_closed(self) -> None:
        with self.assertRaisesRegex(TypeError, "int16"):
            decode_packed_tokens(
                self.indices.long(),
                self.values,
                self.decoder_atoms,
                self.pre_bias,
            )
        with self.assertRaisesRegex(TypeError, "float16"):
            decode_packed_tokens(
                self.indices,
                self.values.float(),
                self.decoder_atoms,
                self.pre_bias,
            )
        invalid = self.indices.clone()
        invalid[0, 0] = 10
        with self.assertRaisesRegex(ValueError, "exceeds"):
            decode_packed_tokens(
                invalid,
                self.values,
                self.decoder_atoms,
                self.pre_bias,
            )
        negative = self.values.clone()
        negative[0, 0] = -1
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            decode_packed_tokens(
                self.indices,
                negative,
                self.decoder_atoms,
                self.pre_bias,
            )

    @unittest.skipUnless(
        torch.cuda.is_available() and triton_is_available(),
        "CUDA and Triton are required for backend equivalence",
    )
    def test_triton_backend_matches_reference(self) -> None:
        torch.manual_seed(20260730)
        dictionary_size = 16_384
        token_count = 37
        for dimension in (1_024, 2_560, 4_096):
            decoder = torch.randn(
                (dictionary_size, dimension),
                device="cuda",
                dtype=torch.float16,
            ).contiguous()
            bias = torch.randn(dimension, device="cuda", dtype=torch.float16)
            for recovery_k in (8, 16, 32, 64, 128):
                with self.subTest(dimension=dimension, recovery_k=recovery_k):
                    indices = torch.randint(
                        0,
                        dictionary_size,
                        (token_count, recovery_k),
                        dtype=torch.int64,
                    ).to(torch.int16)
                    values = torch.rand(token_count, recovery_k).to(torch.float16)
                    self.assertEqual(
                        resolve_reconstruction_backend(
                            "auto",
                            decoder_atoms=decoder,
                            recovery_k=recovery_k,
                        ),
                        "triton",
                    )
                    for normalize in (False, True):
                        reference = decode_packed_tokens(
                            indices,
                            values,
                            decoder,
                            bias,
                            backend="torch",
                            chunk_tokens=11,
                            l2_normalize=normalize,
                        )
                        actual = decode_packed_tokens(
                            indices,
                            values,
                            decoder,
                            bias,
                            backend="triton",
                            chunk_tokens=11,
                            l2_normalize=normalize,
                        )
                        torch.testing.assert_close(
                            actual,
                            reference,
                            rtol=1e-5,
                            atol=1e-5,
                        )
        self.assertEqual(
            resolve_reconstruction_backend(
                "auto",
                decoder_atoms=decoder,
                recovery_k=256,
            ),
            "torch",
        )
        with self.assertRaisesRegex(ValueError, r"\[8, 16, 32, 64, 128\]"):
            resolve_reconstruction_backend(
                "triton",
                decoder_atoms=decoder,
                recovery_k=256,
            )


if __name__ == "__main__":
    unittest.main()
