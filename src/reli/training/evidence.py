"""Token evidence for ReLI's Evidence-Guided Reconstruction Loss.

Winner evidence records page tokens selected by dense MaxSim, while response
evidence covers additional page tokens with strong query similarity. Their
normalized aggregate supplies the token weights used by EGR in Eq. (8); the
construction details correspond to the supplementary training configuration.
"""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from reli.data.artifacts import (
    ShardIndexEntry,
    atomic_json_dump,
    canonical_sha256,
)
from reli.data.readers import ShardedEmbeddingReader


EVIDENCE_SCHEMA = "reli.evidence.v1"
MANIFEST_FILE = "manifest.json"
STATUS_FILE = "status.json"
SUCCESS_FILE = "_SUCCESS"


@dataclass(frozen=True, slots=True)
class EvidenceConfig:
    """Scientific configuration for evidence construction."""

    method: str = "hybrid"
    normalize_embeddings: bool = True
    seed: int = 42
    max_pairs_per_source: int | None = 500
    score_floor: float = 0.0
    beta: float = 2.0
    max_weight: float = 8.0
    score_normalization: str = "mean"
    within_pair_reduction: str = "max"
    pair_score_normalization: str = "sum"
    argmax_weight: float = 1.0
    document_max_weight: float = 1.0
    output_dtype: str = "float16"
    document_max_tokens: int = 64
    document_max_fraction: float = 0.02
    document_max_temperature: float = 0.05

    def __post_init__(self) -> None:
        if self.method not in {"argmax", "document_max", "hybrid"}:
            raise ValueError("method must be argmax, document_max, or hybrid")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer")
        if (
            self.max_pairs_per_source is not None
            and (
                not isinstance(self.max_pairs_per_source, int)
                or isinstance(self.max_pairs_per_source, bool)
                or self.max_pairs_per_source <= 0
            )
        ):
            raise ValueError("max_pairs_per_source must be positive or None")
        finite_fields = (
            "score_floor",
            "beta",
            "max_weight",
            "argmax_weight",
            "document_max_weight",
            "document_max_fraction",
            "document_max_temperature",
        )
        if any(
            not isinstance(getattr(self, field), (int, float))
            or isinstance(getattr(self, field), bool)
            or not math.isfinite(float(getattr(self, field)))
            for field in finite_fields
        ):
            raise ValueError("evidence numeric parameters must be finite")
        if self.score_normalization not in {"mean", "max", "none"}:
            raise ValueError("unsupported score_normalization")
        if self.within_pair_reduction not in {"sum", "max", "mean"}:
            raise ValueError("unsupported within_pair_reduction")
        if self.pair_score_normalization not in {"none", "sum", "max", "mean"}:
            raise ValueError("unsupported pair_score_normalization")
        if self.output_dtype not in {"float16", "float32"}:
            raise ValueError("output_dtype must be float16 or float32")
        if self.beta < 0 or self.max_weight < 1:
            raise ValueError("beta must be nonnegative and max_weight at least one")
        if self.argmax_weight < 0 or self.document_max_weight < 0:
            raise ValueError("evidence component weights must be nonnegative")
        if (
            not isinstance(self.document_max_tokens, int)
            or isinstance(self.document_max_tokens, bool)
            or self.document_max_tokens <= 0
        ):
            raise ValueError("document_max_tokens must be positive")
        if not 0 <= self.document_max_fraction <= 1:
            raise ValueError("document_max_fraction must be in [0, 1]")
        if self.document_max_temperature <= 0:
            raise ValueError("document_max_temperature must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EvidenceManifest:
    """Portable identity and counts for one evidence artifact."""

    source_embedding_hash: str
    config: Mapping[str, Any]
    counts: Mapping[str, int]
    semantic_config_hash: str
    schema: str = EVIDENCE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != EVIDENCE_SCHEMA:
            raise ValueError("unsupported evidence schema")
        _validate_hash(self.source_embedding_hash, "source_embedding_hash")
        _validate_hash(self.semantic_config_hash, "semantic_config_hash")
        if not isinstance(self.config, Mapping):
            raise ValueError("evidence config must be a mapping")
        try:
            canonical_config = EvidenceConfig(**dict(self.config)).to_dict()
        except (TypeError, ValueError) as error:
            raise ValueError("invalid evidence config") from error
        if dict(self.config) != canonical_config:
            raise ValueError("evidence config is not canonical")
        required_counts = {
            "pages",
            "page_tokens",
            "pairs_seen",
            "pairs_used",
            "evidence_hits",
        }
        if set(self.counts) != required_counts or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
            for value in self.counts.values()
        ):
            raise ValueError("invalid evidence counts")
        if self.semantic_config_hash != canonical_sha256(
            {
                "schema": self.schema,
                "source_embedding_hash": self.source_embedding_hash,
                "config": dict(self.config),
            }
        ):
            raise ValueError("evidence semantic_config_hash mismatch")

    @classmethod
    def create(
        cls,
        *,
        source_embedding_hash: str,
        config: EvidenceConfig,
        counts: Mapping[str, int],
    ) -> "EvidenceManifest":
        payload = {
            "schema": EVIDENCE_SCHEMA,
            "source_embedding_hash": source_embedding_hash,
            "config": config.to_dict(),
        }
        return cls(
            source_embedding_hash=source_embedding_hash,
            config=config.to_dict(),
            counts=dict(counts),
            semantic_config_hash=canonical_sha256(payload),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EvidenceManifest":
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_hash(value: str, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{field} must be a SHA-256 digest") from error


def reduce_token_scores(
    token_indices: torch.Tensor,
    scores: torch.Tensor,
    *,
    reduction: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge repeated page-token evidence within one query--page pair."""

    if token_indices.numel() == 0:
        return token_indices.long(), scores.float()
    indices = token_indices.long()
    values = scores.float()
    unique, inverse = torch.unique(indices, sorted=True, return_inverse=True)
    if reduction == "sum":
        reduced = torch.zeros(
            unique.numel(),
            dtype=values.dtype,
            device=values.device,
        )
        reduced.scatter_add_(0, inverse, values)
    elif reduction == "mean":
        reduced = torch.zeros(
            unique.numel(),
            dtype=values.dtype,
            device=values.device,
        )
        counts = torch.zeros_like(reduced)
        reduced.scatter_add_(0, inverse, values)
        counts.scatter_add_(0, inverse, torch.ones_like(values))
        reduced = reduced / counts.clamp_min(1)
    elif reduction == "max":
        reduced = torch.full(
            (unique.numel(),),
            -float("inf"),
            dtype=values.dtype,
            device=values.device,
        )
        if hasattr(reduced, "scatter_reduce_"):
            reduced.scatter_reduce_(
                0,
                inverse,
                values,
                reduce="amax",
                include_self=False,
            )
        else:
            for index, value in zip(inverse.tolist(), values.tolist()):
                reduced[index] = max(reduced[index], float(value))
    else:
        raise ValueError(f"unknown token-score reduction: {reduction}")
    return unique, reduced.clamp_min(0)


def normalize_pair_scores(scores: torch.Tensor, mode: str) -> torch.Tensor:
    """Normalize the evidence mass contributed by one positive pair."""

    if scores.numel() == 0 or mode == "none":
        return scores
    if mode == "sum":
        return scores / scores.sum().clamp_min(1e-6)
    if mode == "max":
        return scores / scores.max().clamp_min(1e-6)
    if mode == "mean":
        positive = scores[scores > 0]
        if positive.numel() == 0:
            return scores
        return scores / positive.mean().clamp_min(1e-6)
    raise ValueError(f"unknown pair-score normalization: {mode}")


@torch.no_grad()
def maxsim_argmax_evidence(
    query: torch.Tensor,
    page: torch.Tensor,
    *,
    score_floor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return winner evidence from page tokens selected by query-token MaxSim."""

    similarities = query @ page.T
    scores, token_indices = similarities.max(dim=1)
    keep = scores > float(score_floor)
    return token_indices[keep], scores[keep].clamp_min(0)


@torch.no_grad()
def document_max_evidence(
    query: torch.Tensor,
    page: torch.Tensor,
    *,
    top_tokens: int,
    top_fraction: float,
    temperature: float,
    score_floor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return response evidence from strongly query-aligned page tokens."""

    scores = (query @ page.T).max(dim=0).values
    scores = torch.where(
        scores > float(score_floor),
        scores,
        torch.zeros_like(scores),
    )
    n_tokens = int(scores.shape[0])
    count = max(int(top_tokens), int(round(n_tokens * float(top_fraction))))
    count = min(max(1, count), n_tokens)
    values, token_indices = torch.topk(scores, k=count, dim=0)
    keep = values > 0
    values = values[keep]
    token_indices = token_indices[keep]
    if values.numel() > 0:
        values = torch.softmax(values / float(temperature), dim=0)
    return token_indices, values


@torch.no_grad()
def evidence_for_pair(
    query: torch.Tensor,
    page: torch.Tensor,
    config: EvidenceConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine winner and response evidence for one positive query--page pair."""

    parts: list[tuple[torch.Tensor, torch.Tensor]] = []
    if config.method in {"argmax", "hybrid"} and config.argmax_weight > 0:
        indices, scores = maxsim_argmax_evidence(
            query,
            page,
            score_floor=config.score_floor,
        )
        parts.append((indices, scores * config.argmax_weight))
    if (
        config.method in {"document_max", "hybrid"}
        and config.document_max_weight > 0
    ):
        indices, scores = document_max_evidence(
            query,
            page,
            top_tokens=config.document_max_tokens,
            top_fraction=config.document_max_fraction,
            temperature=config.document_max_temperature,
            score_floor=config.score_floor,
        )
        parts.append((indices, scores * config.document_max_weight))
    if not parts:
        return (
            torch.empty(0, dtype=torch.long, device=page.device),
            torch.empty(0, dtype=torch.float32, device=page.device),
        )
    indices = torch.cat([part[0] for part in parts])
    scores = torch.cat([part[1] for part in parts])
    indices, scores = reduce_token_scores(
        indices,
        scores,
        reduction=config.within_pair_reduction,
    )
    return indices, normalize_pair_scores(
        scores,
        config.pair_score_normalization,
    )


def _item_source(item_id: str, *, kind: str) -> str:
    marker = f":{kind}:"
    if marker not in item_id:
        raise ValueError(
            f"{kind} ID does not encode its logical source: {item_id!r}"
        )
    source, local_id = item_id.rsplit(marker, 1)
    if not source or not local_id:
        raise ValueError(f"invalid source-qualified {kind} ID: {item_id!r}")
    return source


def _positive_pairs_by_source(
    reader: ShardedEmbeddingReader,
) -> dict[str, list[tuple[str, str]]]:
    grouped: dict[str, list[tuple[str, str]]] = {}
    for query_id in reader.query_ids:
        query_source = _item_source(query_id, kind="query")
        for page_id, relevance in reader.qrels.get(query_id, {}).items():
            page_source = _item_source(page_id, kind="page")
            if query_source != page_source:
                raise ValueError(
                    "qrel crosses logical sources: "
                    f"{query_id!r} -> {page_id!r}"
                )
            if relevance > 0:
                grouped.setdefault(query_source, []).append((query_id, page_id))
    return grouped


def _capped_pairs_by_source(
    grouped: Mapping[str, Sequence[tuple[str, str]]],
    *,
    seed: int,
    cap: int | None,
) -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
    selected: list[tuple[str, tuple[tuple[str, str], ...]]] = []
    for source_name, source_pairs in grouped.items():
        pairs = list(source_pairs)
        random.Random(seed).shuffle(pairs)
        if cap is not None:
            pairs = pairs[:cap]
        selected.append((source_name, tuple(pairs)))
    return tuple(selected)


def _atomic_torch_save(payload: Mapping[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(descriptor)
    try:
        torch.save(dict(payload), temporary)
        with Path(temporary).open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _fsync_directory(directory: Path) -> None:
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_success(root: Path, semantic_hash: str) -> None:
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{SUCCESS_FILE}.",
        suffix=".tmp",
        dir=root,
    )
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(semantic_hash + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, root / SUCCESS_FILE)
        _fsync_directory(root)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _weight_path(source_shard: str) -> str:
    path = PurePosixPath(source_shard)
    if (
        not source_shard
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
        or "\\" in source_shard
        or path.as_posix() != source_shard
    ):
        raise ValueError("source embedding shard path is not portable")
    return str(PurePosixPath("weights") / path)


def _group_page_entries(
    entries: Sequence[ShardIndexEntry],
) -> "OrderedDict[str, tuple[ShardIndexEntry, ...]]":
    grouped: "OrderedDict[str, list[ShardIndexEntry]]" = OrderedDict()
    closed_shards: set[str] = set()
    previous_shard: str | None = None
    seen_ids: set[str] = set()
    for entry in entries:
        if entry.item_id in seen_ids:
            raise ValueError("source page index contains duplicate IDs")
        seen_ids.add(entry.item_id)
        if entry.shard != previous_shard:
            if entry.shard in closed_shards:
                raise ValueError("source page shard order is not contiguous")
            if previous_shard is not None:
                closed_shards.add(previous_shard)
            grouped[entry.shard] = []
            previous_shard = entry.shard
        grouped[entry.shard].append(entry)
    canonical: "OrderedDict[str, tuple[ShardIndexEntry, ...]]" = OrderedDict()
    for shard, shard_entries in grouped.items():
        expected_offset = 0
        for item_index, entry in enumerate(shard_entries):
            if (
                entry.item_index != item_index
                or entry.offset != expected_offset
            ):
                raise ValueError(
                    f"source page index is not contiguous within {shard!r}"
                )
            expected_offset += entry.n_tokens
        canonical[shard] = tuple(shard_entries)
    return canonical


def _validate_source_page_layout(
    source: ShardedEmbeddingReader,
    grouped: Mapping[str, Sequence[ShardIndexEntry]],
) -> None:
    for shard, entries in grouped.items():
        payload = source._load_shard(shard)
        expected_ids = [entry.item_id for entry in entries]
        expected_offsets = torch.tensor(
            [entry.offset for entry in entries]
            + [entries[-1].offset + entries[-1].n_tokens],
            dtype=torch.int64,
        )
        if (
            payload.get("kind") != "page"
            or payload.get("item_ids") != expected_ids
            or not torch.equal(payload["offsets"], expected_offsets)
        ):
            raise ValueError(
                f"source page index does not match embedding shard {shard!r}"
            )


def _semantic_hash(
    source_embedding_hash: str,
    config: EvidenceConfig,
) -> str:
    return canonical_sha256(
        {
            "schema": EVIDENCE_SCHEMA,
            "source_embedding_hash": source_embedding_hash,
            "config": config.to_dict(),
        }
    )


def _prepare_output(
    root: Path,
    *,
    semantic_hash: str,
    resume: bool,
) -> bool:
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / STATUS_FILE
    contents = tuple(root.iterdir())
    if contents and not status_path.is_file():
        raise FileExistsError("evidence output is nonempty and unrecognized")
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if not isinstance(status, Mapping):
            raise ValueError("existing evidence status is not a JSON object")
        if status.get("schema") != EVIDENCE_SCHEMA:
            raise ValueError("existing output uses another evidence schema")
        if status.get("semantic_config_hash") != semantic_hash:
            raise ValueError("existing evidence output has another identity")
        if not resume:
            raise FileExistsError("evidence output exists; use --resume")
        if (
            status.get("status") == "COMPLETE"
            and (root / SUCCESS_FILE).is_file()
            and (root / SUCCESS_FILE).read_text(encoding="utf-8").strip()
            == semantic_hash
        ):
            return False
    (root / SUCCESS_FILE).unlink(missing_ok=True)
    for temporary in root.rglob(".*.tmp"):
        if temporary.is_file():
            temporary.unlink()
    atomic_json_dump(
        {
            "schema": EVIDENCE_SCHEMA,
            "status": "RUNNING",
            "semantic_config_hash": semantic_hash,
        },
        status_path,
    )
    return True


def build_evidence_artifact(
    embedding_dir: Path,
    output_dir: Path,
    *,
    config: EvidenceConfig,
    device: str | torch.device = "cpu",
    resume: bool = False,
) -> EvidenceManifest:
    """Build the fixed token-evidence weights consumed by EGR in Eq. (8)."""

    source = ShardedEmbeddingReader(Path(embedding_dir))
    root = Path(output_dir)
    phase = "initialization"
    semantic_hash: str | None = None
    output_claimed = False
    try:
        if source.manifest.artifact_type != "training":
            raise ValueError("evidence construction requires a training artifact")
        source_hash = source.manifest.semantic_config_hash
        grouped_entries = _group_page_entries(source.page_index)
        if not grouped_entries:
            raise ValueError("source training artifact contains no pages")
        _validate_source_page_layout(source, grouped_entries)
        selected_pairs = _capped_pairs_by_source(
            _positive_pairs_by_source(source),
            seed=config.seed,
            cap=config.max_pairs_per_source,
        )

        semantic_hash = _semantic_hash(source_hash, config)
        if not _prepare_output(
            root,
            semantic_hash=semantic_hash,
            resume=resume,
        ):
            reader = EvidenceReader(root, source=source)
            try:
                return reader.manifest
            finally:
                reader.close()
        output_claimed = True

        page_entries = {entry.item_id: entry for entry in source.page_index}
        accumulated = {
            shard: torch.zeros(
                entries[-1].offset + entries[-1].n_tokens,
                dtype=torch.float32,
            )
            for shard, entries in grouped_entries.items()
        }

        phase = "pair scoring"
        pairs_seen = 0
        pairs_used = 0
        evidence_hits = 0
        resolved_device = torch.device(device)
        for _, pairs in selected_pairs:
            pairs_seen += len(pairs)
            for query_id, page_id in pairs:
                query = source.load_query(query_id).to(
                    resolved_device,
                    dtype=torch.float32,
                )
                page, _ = source.load_page(page_id)
                page = page.to(resolved_device, dtype=torch.float32)
                if config.normalize_embeddings:
                    query = F.normalize(query, dim=-1)
                    page = F.normalize(page, dim=-1)
                if query.numel() == 0 or page.numel() == 0:
                    continue
                indices, scores = evidence_for_pair(query, page, config)
                if scores.numel() == 0:
                    continue
                entry = page_entries[page_id]
                accumulated[entry.shard].narrow(
                    0,
                    entry.offset,
                    entry.n_tokens,
                ).index_add_(
                    0,
                    indices.detach().cpu().long(),
                    scores.detach().cpu().float(),
                )
                pairs_used += 1
                evidence_hits += int(indices.numel())

        phase = "weight serialization"
        output_entries: list[ShardIndexEntry] = []
        output_dtype = (
            torch.float16
            if config.output_dtype == "float16"
            else torch.float32
        )
        for source_shard, shard_entries in grouped_entries.items():
            scores = accumulated[source_shard]
            positive = scores > 0
            weights = torch.ones_like(scores)
            if bool(positive.any()):
                positives = scores[positive]
                if config.score_normalization == "mean":
                    scaled = scores / positives.mean().clamp_min(1e-6)
                elif config.score_normalization == "max":
                    scaled = scores / positives.max().clamp_min(1e-6)
                else:
                    scaled = scores
                weights = (1 + config.beta * scaled).clamp(
                    min=1,
                    max=config.max_weight,
                )
            relative = _weight_path(source_shard)
            _atomic_torch_save(
                {
                    "schema": EVIDENCE_SCHEMA,
                    "source_embedding_hash": source_hash,
                    "source_shard": source_shard,
                    "item_ids": [entry.item_id for entry in shard_entries],
                    "offsets": torch.tensor(
                        [entry.offset for entry in shard_entries]
                        + [
                            shard_entries[-1].offset
                            + shard_entries[-1].n_tokens
                        ],
                        dtype=torch.int64,
                    ),
                    "weights": weights.to(output_dtype),
                },
                root / relative,
            )
            output_entries.extend(
                ShardIndexEntry(
                    item_id=entry.item_id,
                    shard=relative,
                    item_index=entry.item_index,
                    offset=entry.offset,
                    n_tokens=entry.n_tokens,
                )
                for entry in shard_entries
            )

        counts = {
            "pages": len(source.page_index),
            "page_tokens": sum(entry.n_tokens for entry in source.page_index),
            "pairs_seen": pairs_seen,
            "pairs_used": pairs_used,
            "evidence_hits": evidence_hits,
        }
        manifest = EvidenceManifest.create(
            source_embedding_hash=source_hash,
            config=config,
            counts=counts,
        )
        if manifest.semantic_config_hash != semantic_hash:
            raise RuntimeError("evidence identity changed during construction")
        atomic_json_dump(
            [asdict(entry) for entry in output_entries],
            root / "page_index.json",
        )
        atomic_json_dump(manifest.to_dict(), root / MANIFEST_FILE)
        atomic_json_dump(
            {
                "schema": EVIDENCE_SCHEMA,
                "status": "COMPLETE",
                "semantic_config_hash": semantic_hash,
            },
            root / STATUS_FILE,
        )
        _atomic_success(root, semantic_hash)
        reader = EvidenceReader(root, source=source)
        reader.close()
        return manifest
    except BaseException as error:
        if output_claimed and semantic_hash is not None:
            atomic_json_dump(
                {
                    "schema": EVIDENCE_SCHEMA,
                    "status": "FAILED",
                    "phase": phase,
                    "error_type": error.__class__.__name__,
                    "message": f"Evidence construction failed during {phase}.",
                    "semantic_config_hash": semantic_hash,
                },
                root / STATUS_FILE,
            )
            (root / SUCCESS_FILE).unlink(missing_ok=True)
            _fsync_directory(root)
        raise
    finally:
        source.close()


class EvidenceReader:
    """Random-access reader for token weights aligned to page embeddings."""

    def __init__(
        self,
        root: Path,
        *,
        source: ShardedEmbeddingReader | None = None,
        cache_size: int = 4,
    ) -> None:
        self.root = Path(root)
        if cache_size <= 0:
            raise ValueError("cache_size must be positive")
        required = (
            self.root / MANIFEST_FILE,
            self.root / STATUS_FILE,
            self.root / SUCCESS_FILE,
            self.root / "page_index.json",
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "incomplete evidence artifact: " + ", ".join(missing)
            )
        status = json.loads((self.root / STATUS_FILE).read_text(encoding="utf-8"))
        self.manifest = EvidenceManifest.from_dict(
            json.loads((self.root / MANIFEST_FILE).read_text(encoding="utf-8"))
        )
        success = (self.root / SUCCESS_FILE).read_text(encoding="utf-8").strip()
        if (
            not isinstance(status, Mapping)
            or
            status.get("schema") != EVIDENCE_SCHEMA
            or status.get("status") != "COMPLETE"
            or status.get("semantic_config_hash")
            != self.manifest.semantic_config_hash
            or success != self.manifest.semantic_config_hash
        ):
            raise ValueError("evidence completion records disagree")
        payload = json.loads(
            (self.root / "page_index.json").read_text(encoding="utf-8")
        )
        if not isinstance(payload, list):
            raise ValueError("evidence page index must contain a list")
        self.page_index = tuple(ShardIndexEntry(**row) for row in payload)
        self._positions = {
            entry.item_id: index for index, entry in enumerate(self.page_index)
        }
        if len(self._positions) != len(self.page_index):
            raise ValueError("evidence page index contains duplicate IDs")
        counts = self.manifest.counts
        if (
            counts["pages"] != len(self.page_index)
            or counts["page_tokens"]
            != sum(entry.n_tokens for entry in self.page_index)
            or counts["pairs_used"] > counts["pairs_seen"]
        ):
            raise ValueError("evidence manifest counts do not match the index")
        self._entries_by_shard = _group_page_entries(self.page_index)
        self._cache_size = int(cache_size)
        self._cache: "OrderedDict[str, Mapping[str, Any]]" = OrderedDict()
        if source is not None:
            self._validate_source_alignment(source)
        for relative in self._entries_by_shard:
            self._load_shard(relative)

    def _validate_source_alignment(
        self,
        source: ShardedEmbeddingReader,
    ) -> None:
        if (
            source.manifest.semantic_config_hash
            != self.manifest.source_embedding_hash
            or len(source.page_index) != len(self.page_index)
        ):
            raise ValueError("evidence artifact is not aligned to the source")
        for source_entry, evidence_entry in zip(
            source.page_index,
            self.page_index,
        ):
            if (
                source_entry.item_id != evidence_entry.item_id
                or _weight_path(source_entry.shard) != evidence_entry.shard
                or source_entry.item_index != evidence_entry.item_index
                or source_entry.offset != evidence_entry.offset
                or source_entry.n_tokens != evidence_entry.n_tokens
            ):
                raise ValueError("evidence artifact is not aligned to the source")

    def _load_shard(self, relative: str) -> Mapping[str, Any]:
        cached = self._cache.get(relative)
        if cached is not None:
            self._cache.move_to_end(relative)
            return cached
        path = (self.root / relative).resolve()
        try:
            path.relative_to(self.root.resolve())
        except ValueError as error:
            raise ValueError("evidence shard escapes artifact root") from error
        try:
            payload = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
        except TypeError:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        expected_entries = self._entries_by_shard.get(relative)
        if expected_entries is None:
            raise ValueError(f"unindexed evidence shard: {relative}")
        expected_ids = [entry.item_id for entry in expected_entries]
        expected_offsets = torch.tensor(
            [entry.offset for entry in expected_entries]
            + [
                expected_entries[-1].offset
                + expected_entries[-1].n_tokens
            ],
            dtype=torch.int64,
        )
        expected_dtype = (
            torch.float16
            if self.manifest.config["output_dtype"] == "float16"
            else torch.float32
        )
        source_shard = payload.get("source_shard") if isinstance(payload, Mapping) else None
        offsets = payload.get("offsets") if isinstance(payload, Mapping) else None
        weights = payload.get("weights") if isinstance(payload, Mapping) else None
        if (
            not isinstance(payload, Mapping)
            or payload.get("schema") != EVIDENCE_SCHEMA
            or payload.get("source_embedding_hash")
            != self.manifest.source_embedding_hash
            or not isinstance(source_shard, str)
            or _weight_path(source_shard) != relative
            or payload.get("item_ids") != expected_ids
            or not isinstance(offsets, torch.Tensor)
            or offsets.dtype != torch.int64
            or offsets.device.type != "cpu"
            or offsets.ndim != 1
            or len(offsets) != len(expected_ids) + 1
            or not torch.equal(offsets, expected_offsets)
            or int(offsets[0]) != 0
            or bool(torch.any(offsets[1:] < offsets[:-1]))
            or not isinstance(weights, torch.Tensor)
            or weights.dtype != expected_dtype
            or weights.device.type != "cpu"
            or weights.ndim != 1
            or int(offsets[-1]) != weights.shape[0]
            or not bool(torch.isfinite(weights).all())
            or bool(torch.any(weights < 1))
            or bool(torch.any(weights > float(self.manifest.config["max_weight"])))
        ):
            raise ValueError(f"invalid evidence shard: {relative}")
        self._cache[relative] = payload
        self._cache.move_to_end(relative)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return payload

    def load_page(self, page_id: str) -> torch.Tensor:
        try:
            entry = self.page_index[self._positions[str(page_id)]]
        except KeyError as error:
            raise KeyError(f"unknown evidence page ID: {page_id!r}") from error
        payload = self._load_shard(entry.shard)
        if (
            entry.item_index >= len(payload["item_ids"])
            or payload["item_ids"][entry.item_index] != entry.item_id
            or int(payload["offsets"][entry.item_index]) != entry.offset
            or int(payload["offsets"][entry.item_index + 1])
            != entry.offset + entry.n_tokens
        ):
            raise ValueError(f"evidence shard identity mismatch for {page_id!r}")
        weights = payload["weights"][
            entry.offset : entry.offset + entry.n_tokens
        ]
        return weights

    def close(self) -> None:
        self._cache.clear()

    def __enter__(self) -> "EvidenceReader":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


__all__ = [
    "EVIDENCE_SCHEMA",
    "EvidenceConfig",
    "EvidenceManifest",
    "EvidenceReader",
    "build_evidence_artifact",
    "document_max_evidence",
    "evidence_for_pair",
    "maxsim_argmax_evidence",
    "normalize_pair_scores",
    "reduce_token_scores",
]
