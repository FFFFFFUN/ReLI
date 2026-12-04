"""Portable, identity-bound result artifacts for ``reli evaluate``."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Mapping, Sequence

from reli.data.artifacts import atomic_json_dump, canonical_sha256

from .config import EvaluationConfig, parse_evaluation_config
from .sampling import LatencySampleManifest


EVALUATION_OUTPUT_SCHEMA = "reli.evaluation_output.v1"
SAMPLE_COLLECTION_SCHEMA = "reli.latency_samples.v1"

RUN_MANIFEST_FILE = "run_manifest.json"
RESOLVED_CONFIG_FILE = "resolved_config.json"
SAMPLE_MANIFEST_FILE = "sample_manifest.json"
STATUS_FILE = "status.json"
SUCCESS_FILE = "_SUCCESS"

_TABLE_NAMES = (
    "per_query",
    "per_dataset",
    "per_repeat",
    "aggregate",
    "storage",
)
_TABLE_FILES = tuple(
    f"{name}.{suffix}"
    for name in _TABLE_NAMES
    for suffix in ("json", "csv")
)
_PAYLOAD_FILES = {
    RESOLVED_CONFIG_FILE,
    SAMPLE_MANIFEST_FILE,
    *_TABLE_FILES,
}
_OWNED_FILES = {
    RUN_MANIFEST_FILE,
    STATUS_FILE,
    SUCCESS_FILE,
    *_PAYLOAD_FILES,
}


@dataclass(frozen=True, slots=True)
class EvaluationFile:
    path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        _relative_file(self.path, field="file.path")
        _sha256(self.sha256, field="file.sha256")
        if (
            not isinstance(self.size_bytes, int)
            or isinstance(self.size_bytes, bool)
            or self.size_bytes < 0
        ):
            raise ValueError("file.size_bytes must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


@dataclass(slots=True)
class LoadedEvaluationArtifact:
    """Validated configuration, samples, and JSON result tables."""

    root: Path
    config: EvaluationConfig
    manifest: Mapping[str, Any]
    sample_manifests: tuple[LatencySampleManifest, ...]
    tables: Mapping[str, tuple[Mapping[str, Any], ...]]


def write_evaluation_artifact(
    root: str | Path,
    *,
    config: EvaluationConfig,
    input_identities: Mapping[str, str],
    sample_manifests: Sequence[LatencySampleManifest],
    per_query: Sequence[Mapping[str, Any]],
    per_dataset: Sequence[Mapping[str, Any]],
    per_repeat: Sequence[Mapping[str, Any]],
    aggregate: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    storage: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    resume: bool = False,
    overwrite: bool = False,
) -> LoadedEvaluationArtifact:
    """Write a logically atomic evaluation result directory.

    JSON and CSV views are emitted for every result level. ``_SUCCESS`` is
    written last, so interrupted outputs are recoverable with ``resume=True``.
    """

    if resume and overwrite:
        raise ValueError("resume and overwrite are mutually exclusive")
    config = parse_evaluation_config(config.to_dict())
    inputs = _validate_input_identities(input_identities)
    samples = _validate_samples(config, sample_manifests)
    tables = {
        "per_query": _normalize_records(per_query, table="per_query"),
        "per_dataset": _normalize_records(
            per_dataset,
            table="per_dataset",
        ),
        "per_repeat": _normalize_records(
            per_repeat,
            table="per_repeat",
        ),
        "aggregate": _normalize_records(aggregate, table="aggregate"),
        "storage": _normalize_records(storage, table="storage"),
    }
    resolved = config.to_dict()
    sample_payload = _sample_collection(samples)
    identity_payload = {
        "schema": EVALUATION_OUTPUT_SCHEMA,
        "resolved_config_hash": canonical_sha256(resolved),
        "input_identities": inputs,
        "sample_manifest_hash": canonical_sha256(sample_payload),
    }
    identity = canonical_sha256(identity_payload)

    output = Path(root)
    if output.is_symlink():
        raise ValueError("evaluation output must not be a symlink")
    existing = set()
    if output.exists():
        if not output.is_dir():
            raise ValueError("evaluation output must be a directory")
        existing = {child.name for child in output.iterdir()}
        unknown = existing - _OWNED_FILES
        if unknown:
            raise ValueError(
                f"evaluation output contains unowned files: {sorted(unknown)}"
            )
    if existing:
        if resume and _looks_complete(output):
            loaded = load_evaluation_artifact(output)
            if loaded.manifest["semantic_config_hash"] != identity:
                raise ValueError(
                    "completed evaluation has a different scientific identity"
                )
            return loaded
        if resume:
            prior_identity = _status_identity(output)
            if prior_identity is not None and prior_identity != identity:
                raise ValueError(
                    "partial evaluation has a different scientific identity"
                )
        elif not overwrite:
            raise FileExistsError(
                f"evaluation output is not empty: {output}"
            )
        _remove_owned_files(output)

    output.mkdir(parents=True, exist_ok=True)
    _write_status(output, state="BUILDING", identity=identity)
    try:
        atomic_json_dump(resolved, output / RESOLVED_CONFIG_FILE)
        atomic_json_dump(sample_payload, output / SAMPLE_MANIFEST_FILE)
        for table_name, records in tables.items():
            atomic_json_dump(
                list(records),
                output / f"{table_name}.json",
            )
            _atomic_csv_dump(
                records,
                output / f"{table_name}.csv",
            )
        files = {
            name: _file_record(output / name)
            for name in sorted(_PAYLOAD_FILES)
        }
        manifest = {
            "schema": EVALUATION_OUTPUT_SCHEMA,
            "artifact_type": "evaluation_results",
            "semantic_config_hash": identity,
            "resolved_config_hash": identity_payload[
                "resolved_config_hash"
            ],
            "input_identities": inputs,
            "sample_manifest_hash": identity_payload[
                "sample_manifest_hash"
            ],
            "counts": {
                name: len(records) for name, records in tables.items()
            },
            "files": {
                name: record.to_dict()
                for name, record in files.items()
            },
        }
        _validate_run_manifest(manifest)
        atomic_json_dump(manifest, output / RUN_MANIFEST_FILE)
        _write_status(output, state="COMPLETE", identity=identity)
        _atomic_text(output / SUCCESS_FILE, f"{identity}\n")
        return load_evaluation_artifact(output)
    except BaseException:
        (output / SUCCESS_FILE).unlink(missing_ok=True)
        _write_status(output, state="FAILED", identity=identity)
        raise


def load_evaluation_artifact(
    root: str | Path,
) -> LoadedEvaluationArtifact:
    """Load a complete result artifact after identity and checksum checks."""

    output = Path(root)
    if output.is_symlink():
        raise ValueError("refusing to load evaluation output through a symlink")
    if not output.is_dir():
        raise FileNotFoundError(f"evaluation output does not exist: {output}")
    children = {child.name for child in output.iterdir()}
    if children != _OWNED_FILES:
        missing = _OWNED_FILES - children
        unknown = children - _OWNED_FILES
        raise ValueError(
            "evaluation output file set is invalid "
            f"(missing={sorted(missing)}, unknown={sorted(unknown)})"
        )
    paths = {
        name: _safe_file(output, name) for name in _OWNED_FILES
    }
    manifest = _read_mapping(paths[RUN_MANIFEST_FILE])
    _validate_run_manifest(manifest)
    identity = manifest["semantic_config_hash"]
    status = _read_mapping(paths[STATUS_FILE])
    if status != {
        "schema": EVALUATION_OUTPUT_SCHEMA,
        "state": "COMPLETE",
        "semantic_config_hash": identity,
    }:
        raise ValueError("evaluation status is not complete or compatible")
    if paths[SUCCESS_FILE].read_text(encoding="utf-8").strip() != identity:
        raise ValueError("evaluation success marker is incompatible")

    for name, payload in manifest["files"].items():
        record = EvaluationFile(**dict(payload))
        if name != record.path:
            raise ValueError("evaluation file key and path differ")
        path = paths[name]
        if path.stat().st_size != record.size_bytes:
            raise ValueError(f"evaluation file size mismatch: {name}")
        if _sha256_file(path) != record.sha256:
            raise ValueError(f"evaluation file checksum mismatch: {name}")

    resolved = _read_mapping(paths[RESOLVED_CONFIG_FILE])
    config = parse_evaluation_config(resolved)
    if canonical_sha256(config.to_dict()) != manifest["resolved_config_hash"]:
        raise ValueError("resolved evaluation configuration hash mismatch")
    sample_payload = _read_mapping(paths[SAMPLE_MANIFEST_FILE])
    samples = _parse_sample_collection(sample_payload)
    if canonical_sha256(sample_payload) != manifest["sample_manifest_hash"]:
        raise ValueError("latency sample collection hash mismatch")
    _validate_samples(config, samples)
    expected_identity = canonical_sha256(
        {
            "schema": EVALUATION_OUTPUT_SCHEMA,
            "resolved_config_hash": manifest["resolved_config_hash"],
            "input_identities": dict(manifest["input_identities"]),
            "sample_manifest_hash": manifest["sample_manifest_hash"],
        }
    )
    if identity != expected_identity:
        raise ValueError("evaluation semantic identity mismatch")

    tables: dict[str, tuple[Mapping[str, Any], ...]] = {}
    for name in _TABLE_NAMES:
        payload = json.loads(
            paths[f"{name}.json"].read_text(encoding="utf-8")
        )
        records = _normalize_records(payload, table=name)
        if len(records) != manifest["counts"][name]:
            raise ValueError(f"evaluation count mismatch for {name}")
        tables[name] = records
    return LoadedEvaluationArtifact(
        root=output,
        config=config,
        manifest=manifest,
        sample_manifests=samples,
        tables=tables,
    )


def _sample_collection(
    samples: Sequence[LatencySampleManifest],
) -> dict[str, Any]:
    return {
        "schema": SAMPLE_COLLECTION_SCHEMA,
        "datasets": [sample.to_dict() for sample in samples],
    }


def _parse_sample_collection(
    payload: Mapping[str, Any],
) -> tuple[LatencySampleManifest, ...]:
    if set(payload) != {"schema", "datasets"}:
        raise ValueError("latency sample collection has unexpected fields")
    if payload["schema"] != SAMPLE_COLLECTION_SCHEMA:
        raise ValueError("unsupported latency sample collection schema")
    datasets = payload["datasets"]
    if not isinstance(datasets, list):
        raise ValueError("latency sample collection datasets must be a list")
    return tuple(
        LatencySampleManifest.from_dict(item) for item in datasets
    )


def _validate_samples(
    config: EvaluationConfig,
    sample_manifests: Sequence[LatencySampleManifest],
) -> tuple[LatencySampleManifest, ...]:
    samples = tuple(sample_manifests)
    expected = tuple(dataset.name for dataset in config.datasets)
    actual = tuple(sample.dataset for sample in samples)
    if actual != expected:
        raise ValueError(
            "latency sample manifests must follow configured dataset order"
        )
    for sample in samples:
        latency = config.latency
        if (
            sample.suite != config.suite
            or sample.query_limit != latency.query_limit
            or sample.warmup_limit != latency.warmup_limit
            or sample.selection_seed != latency.selection_seed
            or sample.repeat_seeds != latency.repeat_seeds
        ):
            raise ValueError(
                "latency sample manifest disagrees with evaluation config"
            )
    return samples


def _normalize_records(
    value: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    table: str,
) -> tuple[dict[str, Any], ...]:
    if isinstance(value, Mapping):
        source: Sequence[Mapping[str, Any]] = (value,)
    elif isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        source = value
    else:
        raise ValueError(f"{table} records must be a mapping or sequence")
    records: list[dict[str, Any]] = []
    fields: set[str] | None = None
    for index, record in enumerate(source):
        if not isinstance(record, Mapping):
            raise ValueError(f"{table}[{index}] must be a mapping")
        normalized = {str(key): child for key, child in record.items()}
        if not normalized or any(not key for key in normalized):
            raise ValueError(f"{table}[{index}] must have named fields")
        if fields is None:
            fields = set(normalized)
        elif set(normalized) != fields:
            raise ValueError(
                f"all {table} records must contain the same fields"
            )
        _validate_portable_json(normalized, location=f"{table}[{index}]")
        records.append(normalized)
    return tuple(records)


def _validate_run_manifest(payload: Mapping[str, Any]) -> None:
    expected = {
        "schema",
        "artifact_type",
        "semantic_config_hash",
        "resolved_config_hash",
        "input_identities",
        "sample_manifest_hash",
        "counts",
        "files",
    }
    if set(payload) != expected:
        raise ValueError("evaluation run manifest has unexpected fields")
    if (
        payload["schema"] != EVALUATION_OUTPUT_SCHEMA
        or payload["artifact_type"] != "evaluation_results"
    ):
        raise ValueError("unsupported evaluation output schema")
    for field in (
        "semantic_config_hash",
        "resolved_config_hash",
        "sample_manifest_hash",
    ):
        _sha256(payload[field], field=field)
    _validate_input_identities(payload["input_identities"])
    counts = payload["counts"]
    if (
        not isinstance(counts, Mapping)
        or set(counts) != set(_TABLE_NAMES)
        or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
            for value in counts.values()
        )
    ):
        raise ValueError("evaluation output counts are invalid")
    files = payload["files"]
    if not isinstance(files, Mapping) or set(files) != _PAYLOAD_FILES:
        raise ValueError("evaluation output file manifest is incomplete")
    for name, record in files.items():
        parsed = EvaluationFile(**dict(record))
        if parsed.path != name:
            raise ValueError("evaluation file key and path differ")
    _validate_portable_json(payload, location="run_manifest")


def _validate_input_identities(
    payload: Mapping[str, str],
) -> dict[str, str]:
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError("input_identities must be a nonempty mapping")
    normalized: dict[str, str] = {}
    for name, identity in payload.items():
        if not isinstance(name, str) or not name:
            raise ValueError("input identity names must be nonempty strings")
        _sha256(identity, field=f"input_identities.{name}")
        normalized[name] = identity
    return dict(sorted(normalized.items()))


def _write_status(root: Path, *, state: str, identity: str) -> None:
    if state not in {"BUILDING", "COMPLETE", "FAILED"}:
        raise ValueError("invalid evaluation state")
    atomic_json_dump(
        {
            "schema": EVALUATION_OUTPUT_SCHEMA,
            "state": state,
            "semantic_config_hash": identity,
        },
        root / STATUS_FILE,
    )


def _status_identity(root: Path) -> str | None:
    path = root / STATUS_FILE
    if not path.is_file() or path.is_symlink():
        return None
    payload = _read_mapping(path)
    if set(payload) != {"schema", "state", "semantic_config_hash"}:
        raise ValueError("partial evaluation status has unexpected fields")
    if payload["schema"] != EVALUATION_OUTPUT_SCHEMA:
        raise ValueError("partial evaluation has an unsupported schema")
    _sha256(payload["semantic_config_hash"], field="semantic_config_hash")
    return payload["semantic_config_hash"]


def _looks_complete(root: Path) -> bool:
    return all(
        (root / name).is_file()
        for name in (RUN_MANIFEST_FILE, STATUS_FILE, SUCCESS_FILE)
    )


def _remove_owned_files(root: Path) -> None:
    for name in _OWNED_FILES:
        path = root / name
        if path.is_symlink():
            raise ValueError(f"evaluation output file must not be a symlink: {name}")
        path.unlink(missing_ok=True)


def _file_record(path: Path) -> EvaluationFile:
    return EvaluationFile(
        path=path.name,
        sha256=_sha256_file(path),
        size_bytes=path.stat().st_size,
    )


def _safe_file(root: Path, name: str) -> Path:
    _relative_file(name, field="artifact file")
    path = root / name
    if path.is_symlink():
        raise ValueError(f"evaluation output file must not be a symlink: {name}")
    if not path.is_file():
        raise FileNotFoundError(f"evaluation output is missing {name}")
    return path


def _relative_file(value: str, *, field: str) -> None:
    if (
        not isinstance(value, str)
        or not value
        or "/" in value
        or "\\" in value
        or Path(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
    ):
        raise ValueError(f"{field} must be a relative file name")


def _read_mapping(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path.name} must contain a JSON mapping")
    return {str(key): value for key, value in payload.items()}


def _atomic_csv_dump(
    records: Sequence[Mapping[str, Any]],
    destination: Path,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    try:
        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8",
            newline="",
        ) as handle:
            fields = sorted(records[0]) if records else []
            writer = csv.DictWriter(handle, fieldnames=fields)
            if fields:
                writer.writeheader()
                for record in records:
                    writer.writerow(
                        {
                            key: _csv_value(record[key])
                            for key in fields
                        }
                    )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _atomic_text(destination: Path, value: str) -> None:
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256(value: Any, *, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a SHA-256 hex digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{field} must be a SHA-256 hex digest") from error


def _validate_portable_json(value: Any, *, location: str) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{location} contains a nonfinite number")
        return
    if isinstance(value, str):
        if Path(value).is_absolute() or PureWindowsPath(value).is_absolute():
            raise ValueError(f"{location} contains an absolute path")
        return
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"{location} contains an invalid mapping key")
            _validate_portable_json(child, location=f"{location}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _validate_portable_json(
                child,
                location=f"{location}[{index}]",
            )
        return
    raise ValueError(
        f"{location} contains a non-JSON value: {type(value).__name__}"
    )


__all__ = [
    "EVALUATION_OUTPUT_SCHEMA",
    "LoadedEvaluationArtifact",
    "load_evaluation_artifact",
    "write_evaluation_artifact",
]
