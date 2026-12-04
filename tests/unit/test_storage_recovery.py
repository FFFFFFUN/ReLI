from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from reli.storage.recovery import (
    PackedRecoveryCodeStore,
    RecoveryCodePage,
    write_recovery_code_store,
)


def _pages() -> list[RecoveryCodePage]:
    return [
        RecoveryCodePage(
            "page-a",
            torch.tensor([[3, 1, 2], [0, 4, 2]], dtype=torch.int64),
            torch.tensor(
                [[0.75, 0.25, 9.0], [1.0, 0.5, 8.0]],
                dtype=torch.float32,
            ),
        ),
        RecoveryCodePage(
            "page-empty",
            torch.empty((0, 3), dtype=torch.int64),
            torch.empty((0, 3), dtype=torch.float32),
        ),
        RecoveryCodePage(
            "page-b",
            torch.tensor([[2, 0, 4]], dtype=torch.int64),
            torch.tensor([[0.125, 0.875, 7.0]], dtype=torch.float32),
        ),
    ]


class PackedRecoveryCodeStoreTest(unittest.TestCase):
    def test_portable_write_mmap_read_and_candidate_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "codes"
            manifest = write_recovery_code_store(
                root,
                _pages(),
                recovery_k=2,
                dictionary_size=5,
                input_dim=4,
                metadata={
                    "backbone": "example",
                    "checkpoint_sha256": "a" * 64,
                },
            )
            self.assertEqual(manifest["schema"], "reli.recovery_codes.v1")
            self.assertEqual(manifest["page_count"], 3)
            self.assertEqual(manifest["token_count"], 3)
            self.assertNotIn(str(Path(temporary)), json.dumps(manifest))

            with PackedRecoveryCodeStore(root) as store:
                self.assertEqual(store.page_ids, ("page-a", "page-empty", "page-b"))
                self.assertEqual(store.recovery_k, 2)
                self.assertEqual(store.dictionary_size, 5)
                self.assertEqual(store.input_dim, 4)
                self.assertIsInstance(store._indices, np.memmap)
                self.assertIsInstance(store._values, np.memmap)
                page_indices, page_values = store.page_codes("page-a")
                np.testing.assert_array_equal(
                    page_indices,
                    np.asarray([[3, 1], [0, 4]], dtype=np.int16),
                )
                np.testing.assert_array_equal(
                    page_values,
                    np.asarray([[0.75, 0.25], [1.0, 0.5]], dtype=np.float16),
                )

                gathered = store.gather(
                    ["page-b", "page-empty", "page-a", "page-b"]
                )
                self.assertEqual(
                    gathered.page_ids,
                    ("page-b", "page-empty", "page-a", "page-b"),
                )
                self.assertEqual(gathered.page_positions, (2, 1, 0, 2))
                self.assertEqual(gathered.lengths, (1, 0, 2, 1))
                self.assertEqual(gathered.token_offsets, (0, 1, 1, 3, 4))
                torch.testing.assert_close(
                    gathered.indices,
                    torch.tensor(
                        [[2, 0], [3, 1], [0, 4], [2, 0]],
                        dtype=torch.int16,
                    ),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    gathered.values,
                    torch.tensor(
                        [
                            [0.125, 0.875],
                            [0.75, 0.25],
                            [1.0, 0.5],
                            [0.125, 0.875],
                        ],
                        dtype=torch.float16,
                    ),
                    rtol=0,
                    atol=0,
                )

    def test_writer_fails_closed_on_invalid_codes_and_metadata(self) -> None:
        cases = [
            (
                RecoveryCodePage(
                    "page",
                    torch.tensor([[5, 0]], dtype=torch.int64),
                    torch.ones(1, 2),
                ),
                "index range",
            ),
            (
                RecoveryCodePage(
                    "page",
                    torch.ones(1, 2, dtype=torch.int64),
                    torch.tensor([[float("inf"), 1.0]]),
                ),
                "nonfinite",
            ),
            (
                RecoveryCodePage(
                    "page",
                    torch.ones(1, 2, dtype=torch.int64),
                    torch.tensor([[-0.5, 1.0]]),
                ),
                "negative",
            ),
            (
                RecoveryCodePage(
                    "page",
                    torch.ones(1, 1, dtype=torch.int64),
                    torch.ones(1, 1),
                ),
                "K>=recovery_k",
            ),
        ]
        for index, (page, message) in enumerate(cases):
            with self.subTest(case=index), tempfile.TemporaryDirectory() as temporary:
                with self.assertRaisesRegex((ValueError, TypeError), message):
                    write_recovery_code_store(
                        Path(temporary) / "codes",
                        [page],
                        recovery_k=2,
                        dictionary_size=5,
                        input_dim=4,
                    )

        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "absolute path"):
                write_recovery_code_store(
                    Path(temporary) / "codes",
                    _pages(),
                    recovery_k=2,
                    dictionary_size=5,
                    input_dim=4,
                    metadata={"checkpoint": "/private/checkpoint.pt"},
                )

        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "duplicate"):
                write_recovery_code_store(
                    Path(temporary) / "codes",
                    [_pages()[0], _pages()[0]],
                    recovery_k=2,
                    dictionary_size=5,
                    input_dim=4,
                )

    def test_reader_detects_payload_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "codes"
            write_recovery_code_store(
                root,
                _pages(),
                recovery_k=2,
                dictionary_size=5,
                input_dim=4,
            )
            values = root / "values.f16.bin"
            with values.open("r+b") as handle:
                byte = handle.read(1)
                handle.seek(0)
                handle.write(bytes([byte[0] ^ 1]))
            with self.assertRaisesRegex(ValueError, "checksum"):
                PackedRecoveryCodeStore(root, verify_sha256=True)

    def test_unknown_pages_and_existing_destination_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "codes"
            write_recovery_code_store(
                root,
                _pages(),
                recovery_k=2,
                dictionary_size=5,
                input_dim=4,
            )
            with self.assertRaises(FileExistsError):
                write_recovery_code_store(
                    root,
                    _pages(),
                    recovery_k=2,
                    dictionary_size=5,
                    input_dim=4,
                )
            with PackedRecoveryCodeStore(root) as store:
                with self.assertRaisesRegex(KeyError, "unknown"):
                    store.gather(["not-a-page"])
                with self.assertRaisesRegex(IndexError, "out of range"):
                    store.gather([3])


if __name__ == "__main__":
    unittest.main()
