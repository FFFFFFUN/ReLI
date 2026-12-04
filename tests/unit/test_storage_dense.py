from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from reli.data.artifacts import (
    EmbeddingManifest,
    EmbeddingShardWriter,
    begin_artifact,
    commit_artifact,
)
from reli.data.readers import ShardedEmbeddingReader
from reli.storage.dense import DensePageStore, build_dense_page_store


def _write_source(
    root: Path,
    *,
    pages: list[tuple[str, torch.Tensor]],
) -> EmbeddingManifest:
    page_tokens = sum(int(page.shape[0]) for _, page in pages)
    manifest = EmbeddingManifest.create(
        artifact_type="evaluation",
        dataset={
            "kind": "vidore",
            "id": "vidore/dense-store-test",
            "split": "test",
            "revision": "0123456789abcdef",
        },
        backbone={
            "key": "test",
            "model_id": "test/model",
            "revision": "fedcba9876543210",
            "embed_dim": 4,
            "dtype": "bfloat16",
            "normalized": False,
            "page_token_mode": "all_valid",
        },
        selection={"mode": "full"},
        counts={
            "pages": len(pages),
            "queries": 1,
            "qrels": 0,
            "page_tokens": page_tokens,
            "query_tokens": 1,
        },
    )
    begin_artifact(root, semantic_config_hash=manifest.semantic_config_hash)
    with EmbeddingShardWriter(
        root,
        kind="page",
        embed_dim=4,
        tokens_per_shard=3,
    ) as page_writer:
        for page_id, page in pages:
            page_writer.add(
                page_id,
                page.to(torch.bfloat16),
                visual_mask=torch.ones(page.shape[0], dtype=torch.bool),
            )
    with EmbeddingShardWriter(
        root,
        kind="query",
        embed_dim=4,
        tokens_per_shard=8,
    ) as query_writer:
        query_writer.add("query-only", torch.ones(1, 4, dtype=torch.bfloat16))
    commit_artifact(
        root,
        manifest=manifest,
        page_index=page_writer.entries,
        query_index=query_writer.entries,
        qrels={},
    )
    return manifest


class DensePageStoreTest(unittest.TestCase):
    def test_build_normalizes_preserves_order_and_reopens(self) -> None:
        pages = [
            (
                "page-z",
                torch.tensor(
                    [[3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 6.0, 8.0]]
                ),
            ),
            (
                "page-a",
                torch.tensor([[1.0, 2.0, 2.0, 0.0]]),
            ),
            (
                "page-mid",
                torch.tensor([[1.0, 1.0, 1.0, 1.0]]),
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source_root = base / "source"
            source_manifest = _write_source(source_root, pages=pages)
            output = base / "dense"
            with ShardedEmbeddingReader(source_root) as source:
                manifest = build_dense_page_store(
                    output,
                    source,
                    page_batch_size=1,
                )
            self.assertEqual(
                manifest["source_embedding_semantic_hash"],
                source_manifest.semantic_config_hash,
            )
            self.assertEqual(manifest["page_count"], 3)
            self.assertEqual(manifest["token_count"], 4)
            self.assertEqual(manifest["input_dim"], 4)
            self.assertNotIn(str(base), json.dumps(manifest))

            with DensePageStore(output) as store:
                self.assertEqual(
                    store.page_ids,
                    ("page-z", "page-a", "page-mid"),
                )
                self.assertEqual(store.page_count, 3)
                self.assertEqual(store.token_count, 4)
                self.assertEqual(store.input_dim, 4)
                self.assertIsInstance(store._embeddings, np.memmap)
                first = store.load_page("page-z")
                self.assertEqual(first.dtype, torch.float16)
                torch.testing.assert_close(
                    first.float(),
                    torch.tensor(
                        [[0.6, 0.8, 0.0, 0.0], [0.0, 0.0, 0.6, 0.8]]
                    ),
                    rtol=1e-3,
                    atol=1e-3,
                )
                torch.testing.assert_close(
                    torch.linalg.vector_norm(first.float(), dim=1),
                    torch.ones(2),
                    rtol=1e-3,
                    atol=1e-3,
                )
                loaded = store.load_pages(["page-mid", 0, "page-mid"])
                self.assertEqual(tuple(page.shape[0] for page in loaded), (1, 2, 1))
                torch.testing.assert_close(loaded[0], loaded[2], rtol=0, atol=0)
                self.assertEqual(store.page_position("page-a"), 1)
                self.assertEqual(store.serialized_bytes, sum(
                    path.stat().st_size for path in output.iterdir()
                ))
                artifact_identity = store.artifact_identity

            with DensePageStore(output) as reopened:
                self.assertEqual(reopened.artifact_identity, artifact_identity)
                self.assertEqual(reopened.load_page_at(1).shape, (1, 4))
                reopened.close()
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    reopened.load_page("page-a")

    def test_builder_rejects_empty_nonfinite_and_zero_norm_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source_root = base / "source"
            _write_source(
                source_root,
                pages=[("page", torch.ones(1, 4))],
            )
            with ShardedEmbeddingReader(source_root) as source, mock.patch.object(
                source,
                "load_page_at",
                return_value=(
                    torch.tensor([[float("inf"), 0.0, 0.0, 0.0]]),
                    torch.ones(1, dtype=torch.bool),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    build_dense_page_store(base / "dense", source)
            self.assertFalse((base / "dense").exists())

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source_root = base / "source"
            _write_source(
                source_root,
                pages=[("page", torch.zeros(1, 4))],
            )
            with ShardedEmbeddingReader(source_root) as source:
                with self.assertRaisesRegex(ValueError, "zero-norm"):
                    build_dense_page_store(base / "dense", source)
            self.assertFalse((base / "dense").exists())

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source_root = base / "source"
            _write_source(source_root, pages=[])
            with ShardedEmbeddingReader(source_root) as source:
                with self.assertRaisesRegex(ValueError, "no pages"):
                    build_dense_page_store(base / "dense", source)

    def test_reader_rejects_checksum_incomplete_and_identity_mismatch(self) -> None:
        pages = [("page", torch.tensor([[3.0, 4.0, 0.0, 0.0]]))]
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source_root = base / "source"
            _write_source(source_root, pages=pages)
            output = base / "dense"
            with ShardedEmbeddingReader(source_root) as source:
                build_dense_page_store(output, source)
            payload = output / "embeddings.f16.bin"
            with payload.open("r+b") as handle:
                first = handle.read(1)
                handle.seek(0)
                handle.write(bytes([first[0] ^ 1]))
            with self.assertRaisesRegex(ValueError, "checksum"):
                DensePageStore(output)

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source_root = base / "source"
            _write_source(source_root, pages=pages)
            output = base / "dense"
            with ShardedEmbeddingReader(source_root) as source:
                build_dense_page_store(output, source)
            (output / "_SUCCESS").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "incomplete"):
                DensePageStore(output)

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source_root = base / "source"
            _write_source(source_root, pages=pages)
            output = base / "dense"
            with ShardedEmbeddingReader(source_root) as source:
                build_dense_page_store(output, source)
            status_path = output / "status.json"
            status = json.loads(status_path.read_text(encoding="utf-8"))
            status["artifact_identity"] = "0" * 64
            status_path.write_text(json.dumps(status), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disagree"):
                DensePageStore(output)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks are unavailable")
    def test_reader_rejects_symlinks_and_manifest_traversal(self) -> None:
        pages = [("page", torch.tensor([[3.0, 4.0, 0.0, 0.0]]))]
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source_root = base / "source"
            _write_source(source_root, pages=pages)
            output = base / "dense"
            with ShardedEmbeddingReader(source_root) as source:
                build_dense_page_store(output, source)
            payload = output / "embeddings.f16.bin"
            external = base / "external.bin"
            external.write_bytes(payload.read_bytes())
            payload.unlink()
            payload.symlink_to(external)
            with self.assertRaisesRegex(ValueError, "symlink"):
                DensePageStore(output)

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source_root = base / "source"
            _write_source(source_root, pages=pages)
            output = base / "dense"
            with ShardedEmbeddingReader(source_root) as source:
                build_dense_page_store(output, source)
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"]["embeddings.f16.bin"]["path"] = "../external.bin"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escape|match"):
                DensePageStore(output)

    def test_unknown_pages_bad_positions_and_existing_destination_fail(self) -> None:
        pages = [("page", torch.tensor([[3.0, 4.0, 0.0, 0.0]]))]
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source_root = base / "source"
            _write_source(source_root, pages=pages)
            output = base / "dense"
            with ShardedEmbeddingReader(source_root) as source:
                build_dense_page_store(output, source)
                with self.assertRaises(FileExistsError):
                    build_dense_page_store(output, source)
            with DensePageStore(output) as store:
                with self.assertRaisesRegex(KeyError, "unknown"):
                    store.load_page("missing")
                with self.assertRaisesRegex(IndexError, "out of range"):
                    store.load_page_at(1)
                with self.assertRaisesRegex(TypeError, "page ID"):
                    store.load_page(True)


if __name__ == "__main__":
    unittest.main()
