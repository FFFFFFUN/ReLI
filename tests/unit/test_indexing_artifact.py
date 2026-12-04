from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from reli.indexing.artifact import (
    SparseIndexConfig,
    SparseIndexManifest,
    build_sparse_index,
    hash_page_bows,
    load_sparse_index,
)


class SparseIndexArtifactTest(unittest.TestCase):
    document_ids = ("page-2", "page-1", "page-3")
    page_bows = (
        {0: 2.0, 2: 1.0},
        {1: 3.0},
        {0: 1.0, 1: 1.0},
    )
    config = SparseIndexConfig(dictionary_size=4)

    def test_round_trip_is_portable_and_memory_mappable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "index"
            original, manifest = build_sparse_index(
                root,
                document_ids=self.document_ids,
                page_bows=self.page_bows,
                config=self.config,
            )
            loaded, loaded_manifest = load_sparse_index(root)
            self.assertEqual(manifest, loaded_manifest)
            self.assertEqual(loaded.document_ids, self.document_ids)
            self.assertIsInstance(loaded.offsets, np.memmap)
            self.assertEqual(
                original.search({0: 1.0, 1: 0.5}, top_m=3).candidate_ids,
                loaded.search({0: 1.0, 1: 0.5}, top_m=3).candidate_ids,
            )
            payload = json.loads(
                (root / "manifest.json").read_text(encoding="utf-8")
            )
            serialized = json.dumps(payload)
            self.assertNotIn(str(root), serialized)
            self.assertEqual(
                payload["schema"], "reli.sparse_index.v1"
            )

    def test_resume_requires_identical_scientific_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, first_manifest = build_sparse_index(
                root,
                document_ids=self.document_ids,
                page_bows=self.page_bows,
                config=self.config,
            )
            second, second_manifest = build_sparse_index(
                root,
                document_ids=self.document_ids,
                page_bows=self.page_bows,
                config=self.config,
                resume=True,
            )
            self.assertEqual(first_manifest, second_manifest)
            self.assertEqual(first.document_ids, second.document_ids)
            changed = list(self.page_bows)
            changed[0] = {0: 9.0}
            with self.assertRaisesRegex(
                ValueError, "different scientific identity"
            ):
                build_sparse_index(
                    root,
                    document_ids=self.document_ids,
                    page_bows=changed,
                    config=self.config,
                    resume=True,
                )

    def test_checksum_and_completion_gate_reject_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            build_sparse_index(
                root,
                document_ids=self.document_ids,
                page_bows=self.page_bows,
                config=self.config,
            )
            (root / "_SUCCESS").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "incomplete"):
                load_sparse_index(root)
            (root / "_SUCCESS").write_text(
                json.loads(
                    (root / "manifest.json").read_text(encoding="utf-8")
                )["semantic_config_hash"]
                + "\n",
                encoding="utf-8",
            )
            with (root / "term_frequencies.npy").open("ab") as handle:
                handle.write(b"corruption")
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                load_sparse_index(root)

    def test_status_must_match_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            build_sparse_index(
                root,
                document_ids=self.document_ids,
                page_bows=self.page_bows,
                config=self.config,
            )
            status = json.loads(
                (root / "status.json").read_text(encoding="utf-8")
            )
            status["state"] = "FAILED"
            (root / "status.json").write_text(
                json.dumps(status), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "status"):
                load_sparse_index(root)

    def test_loader_rejects_symlinked_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            root = parent / "index"
            build_sparse_index(
                root,
                document_ids=self.document_ids,
                page_bows=self.page_bows,
                config=self.config,
            )
            payload = root / "term_frequencies.npy"
            external = parent / "external.npy"
            external.write_bytes(payload.read_bytes())
            payload.unlink()
            try:
                payload.symlink_to(external)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks are unavailable")
            with self.assertRaisesRegex(ValueError, "symlink"):
                load_sparse_index(root)

    def test_manifest_rejects_nonportable_or_tampered_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, manifest = build_sparse_index(
                root,
                document_ids=self.document_ids,
                page_bows=self.page_bows,
                config=self.config,
            )
            payload = manifest.to_dict()
            file_name = next(iter(payload["files"]))
            payload["files"][file_name]["path"] = "/private/index.npy"
            with self.assertRaisesRegex(
                ValueError, "relative|artifact root"
            ):
                SparseIndexManifest.from_dict(payload)

            payload = manifest.to_dict()
            payload["config"]["k1"] = 2.0
            with self.assertRaisesRegex(ValueError, "semantic_config_hash"):
                SparseIndexManifest.from_dict(payload)

    def test_page_bow_hash_is_ordered_and_value_sensitive(self) -> None:
        original = hash_page_bows(self.document_ids, self.page_bows)
        reordered = hash_page_bows(
            tuple(reversed(self.document_ids)),
            tuple(reversed(self.page_bows)),
        )
        changed = hash_page_bows(
            self.document_ids,
            ({0: 2.1, 2: 1.0}, *self.page_bows[1:]),
        )
        self.assertNotEqual(original, reordered)
        self.assertNotEqual(original, changed)

    def test_existing_output_requires_resume_or_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "unrelated.txt").write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "not empty"):
                build_sparse_index(
                    root,
                    document_ids=self.document_ids,
                    page_bows=self.page_bows,
                    config=self.config,
                )
            build_sparse_index(
                root,
                document_ids=self.document_ids,
                page_bows=self.page_bows,
                config=self.config,
                overwrite=True,
            )
            self.assertTrue((root / "unrelated.txt").is_file())


if __name__ == "__main__":
    unittest.main()
