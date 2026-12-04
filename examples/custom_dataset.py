"""Adapt a local JSON manifest to ReLI's evaluation-dataset interface.

This example performs no network access. Image paths are resolved relative to
the manifest file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from reli.data import (
    DatasetIdentity,
    PageRecord,
    QueryRecord,
    RelevanceJudgment,
    RetrievalDataset,
)


def _records(payload: Any, name: str) -> list[Mapping[str, Any]]:
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{name} must be a nonempty list")
    if any(not isinstance(item, Mapping) for item in payload):
        raise TypeError(f"every {name} item must be an object")
    return list(payload)


def _text(record: Mapping[str, Any], field: str, context: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context}.{field} must be a nonempty string")
    return value


class LocalJsonDataset(RetrievalDataset):
    """A small local retrieval dataset with content-hash identity."""

    def __init__(self, manifest_path: str | Path) -> None:
        path = Path(manifest_path)
        raw = path.read_bytes()
        payload = json.loads(raw)
        if not isinstance(payload, Mapping):
            raise TypeError("dataset manifest must be a JSON object")

        self.root = path.parent
        self.pages = _records(payload.get("pages"), "pages")
        self.queries = _records(payload.get("queries"), "queries")
        self.qrels = _records(payload.get("qrels"), "qrels")
        self._page_paths = tuple(
            self._resolve_image(record, index)
            for index, record in enumerate(self.pages)
        )
        self._identity = DatasetIdentity(
            id=f"local/{path.stem}",
            split="evaluation",
            fingerprint=self._content_fingerprint(raw),
            kind="custom",
        )
        self._validate_references()

    @property
    def identity(self) -> DatasetIdentity:
        return self._identity

    def _resolve_image(
        self,
        record: Mapping[str, Any],
        index: int,
    ) -> Path:
        relative = Path(_text(record, "image", f"pages[{index}]"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("page image paths must stay inside the dataset")
        path = self.root / relative
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(
                f"page image is not a regular file: {relative}"
            )
        return path

    def _content_fingerprint(self, manifest_bytes: bytes) -> str:
        digest = hashlib.sha256()
        digest.update(b"manifest\0")
        digest.update(manifest_bytes)
        for path in self._page_paths:
            digest.update(b"\0image\0")
            digest.update(path.relative_to(self.root).as_posix().encode())
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
        return digest.hexdigest()

    def _validate_references(self) -> None:
        page_ids = {
            _text(record, "id", f"pages[{index}]")
            for index, record in enumerate(self.pages)
        }
        query_ids = {
            _text(record, "id", f"queries[{index}]")
            for index, record in enumerate(self.queries)
        }
        if len(page_ids) != len(self.pages):
            raise ValueError("page IDs must be unique")
        if len(query_ids) != len(self.queries):
            raise ValueError("query IDs must be unique")
        for index, record in enumerate(self.qrels):
            query_id = _text(record, "query_id", f"qrels[{index}]")
            page_id = _text(record, "page_id", f"qrels[{index}]")
            if query_id not in query_ids or page_id not in page_ids:
                raise ValueError(
                    f"qrels[{index}] references an unknown query or page"
                )

    def iter_pages(self) -> Iterator[PageRecord]:
        try:
            from PIL import Image
        except (ImportError, ModuleNotFoundError) as error:
            raise ModuleNotFoundError(
                'Install local image support with `pip install -e ".[data]"`.'
            ) from error

        for index, (record, path) in enumerate(
            zip(self.pages, self._page_paths)
        ):
            page_id = _text(record, "id", f"pages[{index}]")
            with Image.open(path) as image:
                yield PageRecord(
                    page_id=page_id,
                    image=image.convert("RGB").copy(),
                )

    def iter_queries(self) -> Iterator[QueryRecord]:
        for index, record in enumerate(self.queries):
            yield QueryRecord(
                query_id=_text(record, "id", f"queries[{index}]"),
                text=_text(record, "text", f"queries[{index}]"),
            )

    def iter_qrels(self) -> Iterator[RelevanceJudgment]:
        for index, record in enumerate(self.qrels):
            relevance = record.get("relevance")
            if not isinstance(relevance, int) or isinstance(relevance, bool):
                raise TypeError(f"qrels[{index}].relevance must be an integer")
            yield RelevanceJudgment(
                query_id=_text(record, "query_id", f"qrels[{index}]"),
                page_id=_text(record, "page_id", f"qrels[{index}]"),
                relevance=relevance,
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)

    dataset = LocalJsonDataset(args.manifest)
    counts = {
        "pages": sum(1 for _ in dataset.iter_pages()),
        "queries": sum(1 for _ in dataset.iter_queries()),
        "qrels": sum(1 for _ in dataset.iter_qrels()),
    }
    print(json.dumps({"identity": dataset.identity.to_dict(), **counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
