"""Readers for completed ``reli.embedding.v1`` artifacts."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping

import torch

from .artifacts import (
    EMBEDDING_SCHEMA,
    MANIFEST_FILE,
    STATUS_FILE,
    SUCCESS_FILE,
    EmbeddingManifest,
    ShardIndexEntry,
)


def _json_load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _safe_relative_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError(f"invalid artifact path: {relative!r}")
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"artifact path escapes its root: {relative!r}") from error
    return path


class ShardedEmbeddingReader:
    """Random-access reader over a completed portable embedding artifact.

    Returned tensors are read-only views into an in-memory or memory-mapped
    shard cache. Callers must not mutate them in place.
    """

    def __init__(self, root: Path, *, shard_cache_size: int = 4) -> None:
        self.root = Path(root)
        if int(shard_cache_size) <= 0:
            raise ValueError("shard_cache_size must be positive")
        required = [
            self.root / MANIFEST_FILE,
            self.root / STATUS_FILE,
            self.root / SUCCESS_FILE,
            self.root / "page_index.json",
            self.root / "query_index.json",
            self.root / "qrels.json",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "embedding artifact is incomplete: " + ", ".join(missing)
            )

        status = _json_load(self.root / STATUS_FILE)
        if (
            not isinstance(status, Mapping)
            or status.get("schema") != EMBEDDING_SCHEMA
            or status.get("status") != "COMPLETE"
        ):
            raise ValueError("embedding artifact status is not COMPLETE")
        self.manifest = EmbeddingManifest.from_dict(
            _json_load(self.root / MANIFEST_FILE)
        )
        success_hash = (self.root / SUCCESS_FILE).read_text(
            encoding="utf-8"
        ).strip()
        identities = {
            status.get("semantic_config_hash"),
            self.manifest.semantic_config_hash,
            success_hash,
        }
        if len(identities) != 1:
            raise ValueError("artifact status, manifest, and _SUCCESS disagree")

        self.page_index = self._load_index("page_index.json")
        self.query_index = self._load_index("query_index.json")
        self.page_ids = tuple(entry.item_id for entry in self.page_index)
        self.query_ids = tuple(entry.item_id for entry in self.query_index)
        self._page_positions = self._positions(self.page_ids, "page")
        self._query_positions = self._positions(self.query_ids, "query")
        self.qrels = self._load_qrels()
        self._validate_counts()
        self._cache_size = int(shard_cache_size)
        self._cache: OrderedDict[str, Mapping[str, Any]] = OrderedDict()

    @staticmethod
    def _positions(ids: tuple[str, ...], kind: str) -> dict[str, int]:
        positions = {item_id: index for index, item_id in enumerate(ids)}
        if len(positions) != len(ids):
            raise ValueError(f"{kind} index contains duplicate IDs")
        return positions

    def _load_index(self, name: str) -> tuple[ShardIndexEntry, ...]:
        payload = _json_load(self.root / name)
        if not isinstance(payload, list):
            raise ValueError(f"{name} must contain a list")
        return tuple(ShardIndexEntry(**row) for row in payload)

    def _load_qrels(self) -> dict[str, dict[str, int]]:
        payload = _json_load(self.root / "qrels.json")
        if not isinstance(payload, Mapping):
            raise ValueError("qrels.json must contain an object")
        qrels: dict[str, dict[str, int]] = {}
        for query_id, relevant in payload.items():
            if not isinstance(query_id, str) or not isinstance(relevant, Mapping):
                raise ValueError("qrels must map string query IDs to page maps")
            qrels[query_id] = {}
            for page_id, score in relevant.items():
                if (
                    not isinstance(page_id, str)
                    or not isinstance(score, int)
                    or isinstance(score, bool)
                ):
                    raise ValueError("qrels entries must use string IDs and integers")
                qrels[query_id][page_id] = score
        unknown_queries = set(qrels) - set(self.query_ids)
        unknown_pages = {
            page_id
            for relevant in qrels.values()
            for page_id in relevant
            if page_id not in self._page_positions
        }
        if unknown_queries or unknown_pages:
            raise ValueError(
                "qrels reference unknown IDs: "
                f"queries={sorted(unknown_queries)[:5]}, "
                f"pages={sorted(unknown_pages)[:5]}"
            )
        return qrels

    def _validate_counts(self) -> None:
        counts = self.manifest.counts
        qrel_count = sum(len(relevant) for relevant in self.qrels.values())
        actual = {
            "pages": len(self.page_index),
            "queries": len(self.query_index),
            "qrels": qrel_count,
            "page_tokens": sum(entry.n_tokens for entry in self.page_index),
            "query_tokens": sum(entry.n_tokens for entry in self.query_index),
        }
        if dict(counts) != actual:
            raise ValueError(f"manifest counts do not match indexes: {actual}")

    def _load_shard(self, relative: str) -> Mapping[str, Any]:
        cached = self._cache.get(relative)
        if cached is not None:
            self._cache.move_to_end(relative)
            return cached
        path = _safe_relative_path(self.root, relative)
        try:
            payload = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
        except TypeError:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, Mapping):
            raise ValueError(f"invalid embedding shard: {relative}")
        self._validate_shard_structure(relative, payload)
        self._cache[relative] = payload
        self._cache.move_to_end(relative)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return payload

    def _validate_shard_structure(
        self,
        relative: str,
        payload: Mapping[str, Any],
    ) -> None:
        kind = payload.get("kind")
        item_ids = payload.get("item_ids")
        offsets = payload.get("offsets")
        embeddings = payload.get("embeddings")
        embed_dim = int(self.manifest.backbone["embed_dim"])
        if (
            payload.get("schema") != EMBEDDING_SCHEMA
            or kind not in {"page", "query"}
            or payload.get("embed_dim") != embed_dim
            or not isinstance(item_ids, list)
            or any(not isinstance(item_id, str) or not item_id for item_id in item_ids)
            or len(set(item_ids)) != len(item_ids)
            or not isinstance(offsets, torch.Tensor)
            or offsets.dtype != torch.int64
            or offsets.ndim != 1
            or len(offsets) != len(item_ids) + 1
            or not isinstance(embeddings, torch.Tensor)
            or embeddings.ndim != 2
            or embeddings.dtype != torch.bfloat16
            or embeddings.device.type != "cpu"
            or embeddings.shape[1] != embed_dim
            or int(offsets[0]) != 0
            or int(offsets[-1]) != embeddings.shape[0]
            or bool(torch.any(offsets[1:] < offsets[:-1]))
        ):
            raise ValueError(f"invalid embedding shard structure: {relative}")
        visual_mask = payload.get("visual_mask")
        if kind == "page":
            if (
                not isinstance(visual_mask, torch.Tensor)
                or visual_mask.dtype != torch.bool
                or visual_mask.device.type != "cpu"
                or visual_mask.ndim != 1
                or visual_mask.shape[0] != embeddings.shape[0]
            ):
                raise ValueError(f"invalid page visual mask: {relative}")
        elif visual_mask is not None:
            raise ValueError(f"query shard contains a visual mask: {relative}")

    def _slice(
        self,
        entry: ShardIndexEntry,
        *,
        expected_kind: str,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        payload = self._load_shard(entry.shard)
        if payload.get("kind") != expected_kind:
            raise ValueError(
                f"{expected_kind} index references a {payload.get('kind')} shard"
            )
        item_ids = payload["item_ids"]
        offsets = payload["offsets"]
        embeddings = payload["embeddings"]
        if (
            entry.item_index >= len(item_ids)
            or item_ids[entry.item_index] != entry.item_id
        ):
            raise ValueError(f"shard identity mismatch for {entry.item_id!r}")
        start = int(entry.offset)
        stop = start + int(entry.n_tokens)
        if (
            start < 0
            or stop > embeddings.shape[0]
            or int(offsets[entry.item_index]) != start
            or int(offsets[entry.item_index + 1]) != stop
        ):
            raise ValueError(f"invalid shard bounds for {entry.item_id!r}")
        values = embeddings[start:stop]
        if not bool(torch.isfinite(values).all()):
            raise ValueError(f"nonfinite embeddings for {entry.item_id!r}")
        visual_mask = payload.get("visual_mask")
        if expected_kind == "page":
            assert isinstance(visual_mask, torch.Tensor)
            return values, visual_mask[start:stop]
        return values, None

    def load_page(self, page_id: str) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            entry = self.page_index[self._page_positions[str(page_id)]]
        except KeyError as error:
            raise KeyError(f"unknown page ID: {page_id!r}") from error
        embeddings, visual_mask = self._slice(entry, expected_kind="page")
        assert visual_mask is not None
        return embeddings, visual_mask

    def load_page_at(self, position: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.load_page(self.page_ids[int(position)])

    def load_query(self, query_id: str) -> torch.Tensor:
        try:
            entry = self.query_index[self._query_positions[str(query_id)]]
        except KeyError as error:
            raise KeyError(f"unknown query ID: {query_id!r}") from error
        embeddings, _ = self._slice(entry, expected_kind="query")
        return embeddings

    def load_query_at(self, position: int) -> torch.Tensor:
        return self.load_query(self.query_ids[int(position)])

    def close(self) -> None:
        self._cache.clear()

    def __enter__(self) -> "ShardedEmbeddingReader":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
