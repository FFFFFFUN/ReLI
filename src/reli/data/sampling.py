"""Deterministic sampling for the four public ReLI training repositories."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Protocol


class RowDataset(Protocol):
    """Minimal random-access interface required from a training source."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Mapping[str, Any]: ...


class SamplingError(RuntimeError):
    """Raised when a source row cannot be sampled under the selected policy."""


@dataclass(frozen=True, slots=True)
class SampledPage:
    """One unique page selected from a logical training component."""

    page_id: str
    source_row: int
    fingerprint: str


@dataclass(frozen=True, slots=True)
class SampledQuery:
    """One query and its positive selected page."""

    query_id: str
    source_row: int
    page_id: str
    text: str


@dataclass(frozen=True, slots=True)
class SkippedRow:
    """A source row skipped by the compatibility error policy."""

    source_row: int
    error_type: str


@dataclass(frozen=True)
class SamplingPlan:
    """Frozen identities produced by deterministic source sampling."""

    source_name: str
    dataset_id: str
    dataset_revision: str | None
    dataset_fingerprint: str | None
    input_rows: int
    rows_scanned: int
    seed: int
    target_pages: int
    max_queries_per_target_page: int
    query_key: str
    image_key: str
    invalid_row_policy: str
    pages: tuple[SampledPage, ...]
    queries: tuple[SampledQuery, ...]
    skipped_rows: tuple[SkippedRow, ...]
    algorithm: str = "reli.training-sampling.v1"

    def __post_init__(self) -> None:
        for field, value in (
            ("source_name", self.source_name),
            ("dataset_id", self.dataset_id),
            ("query_key", self.query_key),
            ("image_key", self.image_key),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field} must be a nonempty string")
        if not self.dataset_revision and not self.dataset_fingerprint:
            raise ValueError("sampling plans require a dataset revision or fingerprint")
        if self.invalid_row_policy not in {"error", "skip"}:
            raise ValueError("invalid_row_policy must be 'error' or 'skip'")

    @property
    def qrels(self) -> dict[str, dict[str, int]]:
        """Return the one-positive-page relevance map used for EGR."""

        return {query.query_id: {query.page_id: 1} for query in self.queries}

    @property
    def reached_page_quota(self) -> bool:
        return len(self.pages) >= self.target_pages

    def identity_payload(self) -> dict[str, Any]:
        """Return the compact, content-free identity used by manifests."""

        return {
            "algorithm": self.algorithm,
            "source_name": self.source_name,
            "dataset_id": self.dataset_id,
            "dataset_revision": self.dataset_revision,
            "dataset_fingerprint": self.dataset_fingerprint,
            "input_rows": self.input_rows,
            "rows_scanned": self.rows_scanned,
            "seed": self.seed,
            "target_pages": self.target_pages,
            "max_queries_per_target_page": self.max_queries_per_target_page,
            "query_key": self.query_key,
            "image_key": self.image_key,
            "invalid_row_policy": self.invalid_row_policy,
            "pages": [asdict(page) for page in self.pages],
            "queries": [
                {
                    "query_id": query.query_id,
                    "source_row": query.source_row,
                    "page_id": query.page_id,
                }
                for query in self.queries
            ],
            "skipped_rows": [asdict(row) for row in self.skipped_rows],
        }

    @property
    def semantic_hash(self) -> str:
        encoded = json.dumps(
            self.identity_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self, *, include_query_text: bool = False) -> dict[str, Any]:
        payload = self.identity_payload()
        payload["sampling_plan_hash"] = self.semantic_hash
        if include_query_text:
            text_by_id = {query.query_id: query.text for query in self.queries}
            for query in payload["queries"]:
                query["text"] = text_by_id[query["query_id"]]
        payload["qrels"] = self.qrels
        return payload


def image_fingerprint(image: Any) -> str:
    """Return the exact image deduplication key used in the paper pipeline."""

    try:
        import numpy as np
        from PIL import Image

        rgb = image.convert("RGB") if hasattr(image, "convert") else image
        global_image = rgb.resize((128, 128), Image.BILINEAR)
        width, height = rgb.size
        center_crop = rgb.crop(
            (width // 4, height // 4, 3 * width // 4, 3 * height // 4)
        )
        local_image = center_crop.resize((64, 64), Image.BILINEAR)
        grayscale = global_image.convert("L")
        mean = float(np.mean(grayscale))
        std = float(np.std(grayscale))
        payload = (
            global_image.tobytes()
            + local_image.tobytes()
            + f"{rgb.size}_{mean:.2f}_{std:.2f}".encode()
        )
    except Exception as error:
        raise SamplingError("Could not fingerprint a source image") from error
    return hashlib.md5(payload).hexdigest()


def _namespaced_id(source_name: str, kind: str, index: int) -> str:
    return f"{source_name}:{kind}:{index}"


def build_sampling_plan(
    rows: RowDataset,
    *,
    source_name: str,
    dataset_id: str,
    dataset_revision: str | None,
    dataset_fingerprint: str | None,
    target_pages: int,
    seed: int = 42,
    max_queries_per_target_page: int = 3,
    query_key: str = "query",
    image_key: str = "image",
    invalid_row_policy: str = "skip",
) -> SamplingPlan:
    """Select unique pages and associated queries with the paper's stopping rule.

    The default ``skip`` policy matches the reference training-data builder.
    Skipped row identities and error types are recorded so the behavior is not
    silent. ``error`` is available for custom datasets that prefer fail-closed
    validation.
    """

    if not isinstance(source_name, str) or not source_name:
        raise ValueError("source_name must be a nonempty string")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ValueError("dataset_id must be a nonempty string")
    if not dataset_revision and not dataset_fingerprint:
        raise ValueError("dataset_revision or dataset_fingerprint is required")
    if target_pages <= 0:
        raise ValueError("target_pages must be positive")
    if max_queries_per_target_page <= 0:
        raise ValueError("max_queries_per_target_page must be positive")
    if invalid_row_policy not in {"error", "skip"}:
        raise ValueError("invalid_row_policy must be 'error' or 'skip'")

    shuffled_rows = list(range(len(rows)))
    random.Random(seed).shuffle(shuffled_rows)
    query_cap = target_pages * max_queries_per_target_page

    fingerprint_to_page: dict[str, str] = {}
    pages: list[SampledPage] = []
    queries: list[SampledQuery] = []
    skipped_rows: list[SkippedRow] = []
    rows_scanned = 0

    for source_row in shuffled_rows:
        rows_scanned += 1
        try:
            row = rows[source_row]
            query_text = row[query_key]
            if not query_text:
                continue
            if not isinstance(query_text, str):
                raise TypeError(f"{query_key!r} must contain text")
            fingerprint = image_fingerprint(row[image_key])
        except Exception as error:
            if invalid_row_policy == "error":
                raise SamplingError(
                    f"Invalid source row at index {source_row}"
                ) from error
            skipped_rows.append(
                SkippedRow(
                    source_row=source_row,
                    error_type=error.__class__.__name__,
                )
            )
            continue

        page_id = fingerprint_to_page.get(fingerprint)
        if page_id is None:
            if len(pages) >= target_pages:
                if len(queries) > query_cap:
                    break
                continue
            page_id = _namespaced_id(source_name, "page", len(pages))
            fingerprint_to_page[fingerprint] = page_id
            pages.append(
                SampledPage(
                    page_id=page_id,
                    source_row=source_row,
                    fingerprint=fingerprint,
                )
            )

        queries.append(
            SampledQuery(
                query_id=_namespaced_id(source_name, "query", len(queries)),
                source_row=source_row,
                page_id=page_id,
                text=query_text,
            )
        )

    return SamplingPlan(
        source_name=source_name,
        dataset_id=dataset_id,
        dataset_revision=dataset_revision,
        dataset_fingerprint=dataset_fingerprint,
        input_rows=len(rows),
        rows_scanned=rows_scanned,
        seed=seed,
        target_pages=target_pages,
        max_queries_per_target_page=max_queries_per_target_page,
        query_key=query_key,
        image_key=image_key,
        invalid_row_policy=invalid_row_policy,
        pages=tuple(pages),
        queries=tuple(queries),
        skipped_rows=tuple(skipped_rows),
    )


__all__ = [
    "SampledPage",
    "SampledQuery",
    "SamplingError",
    "SamplingPlan",
    "SkippedRow",
    "build_sampling_plan",
    "image_fingerprint",
]
