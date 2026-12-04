"""Minimal, checksummed SAE artifacts for ReLI serving.

Training checkpoints intentionally contain optimizer state and other metadata
that are irrelevant at serving time.  This module exports one of two strict
inference roles:

``access``
    The encoder tensors needed to produce sparse query codes.
``reli``
    The access tensors plus the atom-major FP16 decoder tensors needed for
    candidate-page reconstruction.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from reli.sae.checkpoint import load_sae_checkpoint


SAE_SERVING_SCHEMA = "reli.sae_serving.v1"
MANIFEST_FILE = "manifest.json"
STATUS_FILE = "status.json"
SUCCESS_FILE = "_SUCCESS"
STATE_FILE = "state.pt"

_ROLES = {"access", "reli"}
_ARTIFACT_FILES = {
    MANIFEST_FILE,
    STATUS_FILE,
    SUCCESS_FILE,
    STATE_FILE,
}
_ACCESS_TENSORS = {
    "pre_bias",
    "encoder.weight",
    "encoder.bias",
}
_RELI_TENSORS = {
    *_ACCESS_TENSORS,
    "decoder_atoms",
    "decoder_pre_bias",
}
_CHECKPOINT_MODEL_CONFIG_FIELDS = {
    "input_dim",
    "dict_size",
    "top_k",
    "dead_threshold_steps",
    "architecture",
}
_CHECKPOINT_STATE_FIELDS = {
    "pre_bias",
    "encoder.weight",
    "encoder.bias",
    "decoder.weight",
    "steps_since_fired",
}
_MANIFEST_FIELDS = {
    "schema",
    "artifact_type",
    "role",
    "backbone_key",
    "input_dim",
    "dictionary_size",
    "checkpoint_sha256",
    "tensors",
    "files",
    "artifact_identity",
}
_TENSOR_SPEC_FIELDS = {
    "dtype",
    "shape",
    "layout",
    "sha256",
}
_FILE_RECORD_FIELDS = {
    "path",
    "size_bytes",
    "sha256",
}


@dataclass(frozen=True, slots=True)
class SAETensorSpec:
    """Portable shape, dtype, layout, and content identity for one tensor."""

    dtype: str
    shape: tuple[int, ...]
    layout: str
    sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.dtype, str) or self.dtype not in {
            "float16",
            "bfloat16",
            "float32",
            "float64",
        }:
            raise ValueError(f"unsupported SAE tensor dtype: {self.dtype!r}")
        if (
            not isinstance(self.shape, tuple)
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
                for value in self.shape
            )
        ):
            raise ValueError("SAE tensor shape must contain nonnegative integers")
        if self.layout != "contiguous":
            raise ValueError("SAE serving tensors must use contiguous layout")
        _validate_sha256(self.sha256, field="tensor.sha256")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["shape"] = list(self.shape)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SAETensorSpec":
        values = _strict_mapping(
            payload,
            expected=_TENSOR_SPEC_FIELDS,
            context="tensor specification",
        )
        shape = values["shape"]
        if not isinstance(shape, list):
            raise ValueError("tensor specification shape must be a list")
        return cls(
            dtype=values["dtype"],
            shape=tuple(shape),
            layout=values["layout"],
            sha256=values["sha256"],
        )


@dataclass(frozen=True, slots=True)
class SAEFileRecord:
    """Checksum and size of one serialized artifact payload."""

    path: str
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        if self.path != STATE_FILE:
            raise ValueError("SAE serving artifacts support only state.pt")
        if (
            not isinstance(self.size_bytes, int)
            or isinstance(self.size_bytes, bool)
            or self.size_bytes < 0
        ):
            raise ValueError("file size_bytes must be a nonnegative integer")
        _validate_sha256(self.sha256, field="file.sha256")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SAEFileRecord":
        return cls(
            **_strict_mapping(
                payload,
                expected=_FILE_RECORD_FIELDS,
                context="file record",
            )
        )


@dataclass(frozen=True, slots=True)
class SAEServingManifest:
    """Strict portable metadata for one serving-only SAE artifact."""

    role: str
    backbone_key: str
    input_dim: int
    dictionary_size: int
    checkpoint_sha256: str
    tensors: Mapping[str, Mapping[str, Any]]
    files: Mapping[str, Mapping[str, Any]]
    artifact_identity: str
    schema: str = SAE_SERVING_SCHEMA
    artifact_type: str = "sae_serving"

    def __post_init__(self) -> None:
        if (
            self.schema != SAE_SERVING_SCHEMA
            or self.artifact_type != "sae_serving"
        ):
            raise ValueError("unsupported SAE serving artifact schema")
        _validate_role(self.role)
        if not isinstance(self.backbone_key, str) or not self.backbone_key:
            raise ValueError("backbone_key must be a nonempty string")
        _positive_integer(self.input_dim, field="input_dim")
        _positive_integer(self.dictionary_size, field="dictionary_size")
        _validate_sha256(
            self.checkpoint_sha256,
            field="checkpoint_sha256",
        )
        _validate_sha256(
            self.artifact_identity,
            field="artifact_identity",
        )

        expected_tensors = _tensor_names(self.role)
        if (
            not isinstance(self.tensors, Mapping)
            or set(self.tensors) != expected_tensors
        ):
            raise ValueError(
                f"{self.role} SAE artifact tensors must be "
                f"{sorted(expected_tensors)}"
            )
        parsed_specs = {
            key: SAETensorSpec.from_dict(value)
            for key, value in self.tensors.items()
        }
        _validate_serving_shapes(
            parsed_specs,
            input_dim=self.input_dim,
            dictionary_size=self.dictionary_size,
            role=self.role,
        )
        if not isinstance(self.files, Mapping) or set(self.files) != {STATE_FILE}:
            raise ValueError("SAE serving artifact must contain one state.pt record")
        record = SAEFileRecord.from_dict(self.files[STATE_FILE])
        if record.path != STATE_FILE:
            raise ValueError("SAE serving file key and path differ")

        expected_identity = _artifact_identity(
            role=self.role,
            backbone_key=self.backbone_key,
            input_dim=self.input_dim,
            dictionary_size=self.dictionary_size,
            checkpoint_sha256=self.checkpoint_sha256,
            tensors={
                key: parsed_specs[key].to_dict()
                for key in sorted(parsed_specs)
            },
        )
        if expected_identity != self.artifact_identity:
            raise ValueError("SAE serving artifact identity mismatch")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "artifact_type": self.artifact_type,
            "role": self.role,
            "backbone_key": self.backbone_key,
            "input_dim": self.input_dim,
            "dictionary_size": self.dictionary_size,
            "checkpoint_sha256": self.checkpoint_sha256,
            "tensors": {
                key: dict(value) for key, value in self.tensors.items()
            },
            "files": {
                key: dict(value) for key, value in self.files.items()
            },
            "artifact_identity": self.artifact_identity,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SAEServingManifest":
        return cls(
            **_strict_mapping(
                payload,
                expected=_MANIFEST_FIELDS,
                context="SAE serving manifest",
            )
        )


@dataclass(frozen=True, slots=True)
class SAEServingArtifact:
    """Validated CPU tensors loaded from one SAE serving artifact."""

    root: Path
    manifest: SAEServingManifest
    pre_bias: torch.Tensor
    encoder_weight: torch.Tensor
    encoder_bias: torch.Tensor
    decoder_atoms: torch.Tensor | None = None
    decoder_pre_bias: torch.Tensor | None = None

    @property
    def role(self) -> str:
        return self.manifest.role

    @property
    def backbone_key(self) -> str:
        return self.manifest.backbone_key

    @property
    def input_dim(self) -> int:
        return self.manifest.input_dim

    @property
    def dictionary_size(self) -> int:
        return self.manifest.dictionary_size

    @property
    def checkpoint_sha256(self) -> str:
        return self.manifest.checkpoint_sha256

    @property
    def artifact_identity(self) -> str:
        return self.manifest.artifact_identity

    @property
    def serialized_bytes(self) -> int:
        """Total bytes occupied by the complete serialized artifact."""

        return sum(
            (self.root / name).stat().st_size
            for name in sorted(_ARTIFACT_FILES)
        )

    @property
    def tensors(self) -> dict[str, torch.Tensor]:
        """Return the role-specific tensor mapping without moving devices."""

        values = {
            "pre_bias": self.pre_bias,
            "encoder.weight": self.encoder_weight,
            "encoder.bias": self.encoder_bias,
        }
        if self.role == "reli":
            if self.decoder_atoms is None or self.decoder_pre_bias is None:
                raise AssertionError("validated ReLI artifact lacks decoder tensors")
            values["decoder_atoms"] = self.decoder_atoms
            values["decoder_pre_bias"] = self.decoder_pre_bias
        return values


def export_sae_serving_artifact(
    checkpoint: str | Path,
    root: str | Path,
    *,
    role: str,
) -> SAEServingArtifact:
    """Export a training checkpoint as one atomic serving-only directory."""

    resolved_role = _validate_role(role)
    checkpoint_path = _regular_file(
        Path(checkpoint),
        context="SAE checkpoint",
    )
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    checkpoint_payload = load_sae_checkpoint(
        checkpoint_path,
        map_location="cpu",
    )
    backbone_key, input_dim, dictionary_size, tensors = _serving_tensors(
        checkpoint_payload,
        role=resolved_role,
    )

    destination = Path(root)
    if destination.is_symlink():
        raise ValueError("SAE serving destination must not be a symlink")
    if destination.exists():
        raise FileExistsError(
            f"SAE serving destination already exists: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )
    )
    try:
        state_path = temporary / STATE_FILE
        _save_state(tensors, state_path)
        tensor_specs = {
            key: _tensor_spec(tensor).to_dict()
            for key, tensor in sorted(tensors.items())
        }
        artifact_identity = _artifact_identity(
            role=resolved_role,
            backbone_key=backbone_key,
            input_dim=input_dim,
            dictionary_size=dictionary_size,
            checkpoint_sha256=checkpoint_sha256,
            tensors=tensor_specs,
        )
        state_record = SAEFileRecord(
            path=STATE_FILE,
            size_bytes=state_path.stat().st_size,
            sha256=_sha256_file(state_path),
        )
        manifest = SAEServingManifest(
            role=resolved_role,
            backbone_key=backbone_key,
            input_dim=input_dim,
            dictionary_size=dictionary_size,
            checkpoint_sha256=checkpoint_sha256,
            tensors=tensor_specs,
            files={STATE_FILE: state_record.to_dict()},
            artifact_identity=artifact_identity,
        )
        _write_json(temporary / MANIFEST_FILE, manifest.to_dict())
        _write_json(
            temporary / STATUS_FILE,
            {
                "schema": SAE_SERVING_SCHEMA,
                "state": "COMPLETE",
                "artifact_identity": artifact_identity,
            },
        )
        _write_text(
            temporary / SUCCESS_FILE,
            f"{artifact_identity}\n",
        )
        _fsync_directory(temporary)
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    return load_sae_serving_artifact(
        destination,
        expected_checkpoint=checkpoint_path,
        expected_role=resolved_role,
    )


def load_sae_serving_artifact(
    root: str | Path,
    *,
    expected_checkpoint: str | Path | None = None,
    expected_checkpoint_sha256: str | None = None,
    expected_backbone: str | None = None,
    expected_role: str | None = None,
) -> SAEServingArtifact:
    """Load CPU serving tensors after strict identity and integrity checks."""

    artifact_root = Path(root)
    if artifact_root.is_symlink():
        raise ValueError("refusing to load an SAE artifact through a symlink")
    if not artifact_root.is_dir():
        raise FileNotFoundError(
            f"SAE serving artifact does not exist: {artifact_root}"
        )
    actual_entries = {entry.name for entry in artifact_root.iterdir()}
    if actual_entries != _ARTIFACT_FILES:
        missing = sorted(_ARTIFACT_FILES - actual_entries)
        unexpected = sorted(actual_entries - _ARTIFACT_FILES)
        raise ValueError(
            "SAE serving artifact file set is invalid "
            f"(missing={missing}, unexpected={unexpected})"
        )
    paths = {
        name: _artifact_file(artifact_root, name)
        for name in _ARTIFACT_FILES
    }
    manifest_payload = _read_json(paths[MANIFEST_FILE])
    manifest = SAEServingManifest.from_dict(manifest_payload)
    status = _read_json(paths[STATUS_FILE])
    if status != {
        "schema": SAE_SERVING_SCHEMA,
        "state": "COMPLETE",
        "artifact_identity": manifest.artifact_identity,
    }:
        raise ValueError("SAE serving status is incomplete or incompatible")
    if (
        paths[SUCCESS_FILE].read_text(encoding="utf-8").strip()
        != manifest.artifact_identity
    ):
        raise ValueError("SAE serving manifest, status, and _SUCCESS disagree")

    record = SAEFileRecord.from_dict(manifest.files[STATE_FILE])
    state_path = paths[STATE_FILE]
    if state_path.stat().st_size != record.size_bytes:
        raise ValueError("SAE serving state.pt size mismatch")
    if _sha256_file(state_path) != record.sha256:
        raise ValueError("SAE serving state.pt checksum mismatch")

    _validate_expectations(
        manifest,
        expected_checkpoint=expected_checkpoint,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_backbone=expected_backbone,
        expected_role=expected_role,
    )
    state = _safe_torch_load(state_path)
    expected_names = _tensor_names(manifest.role)
    if not isinstance(state, Mapping) or set(state) != expected_names:
        raise ValueError(
            f"{manifest.role} state.pt tensors must be "
            f"{sorted(expected_names)}"
        )
    tensors: dict[str, torch.Tensor] = {}
    for name in sorted(expected_names):
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"SAE serving state {name!r} must be a tensor")
        if tensor.device.type != "cpu":
            raise ValueError("SAE serving tensors must load on CPU")
        if not tensor.is_contiguous():
            raise ValueError(f"SAE serving tensor {name!r} is not contiguous")
        if tensor.requires_grad:
            raise ValueError(
                f"SAE serving tensor {name!r} must not require gradients"
            )
        if not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
            raise ValueError(
                f"SAE serving tensor {name!r} must contain finite floats"
            )
        expected_spec = SAETensorSpec.from_dict(manifest.tensors[name])
        actual_spec = _tensor_spec(tensor)
        if actual_spec != expected_spec:
            raise ValueError(f"SAE serving tensor mismatch: {name}")
        tensors[name] = tensor

    return SAEServingArtifact(
        root=artifact_root,
        manifest=manifest,
        pre_bias=tensors["pre_bias"],
        encoder_weight=tensors["encoder.weight"],
        encoder_bias=tensors["encoder.bias"],
        decoder_atoms=tensors.get("decoder_atoms"),
        decoder_pre_bias=tensors.get("decoder_pre_bias"),
    )


def _serving_tensors(
    checkpoint: Mapping[str, Any],
    *,
    role: str,
) -> tuple[str, int, int, dict[str, torch.Tensor]]:
    model_config = _strict_mapping(
        checkpoint["model_config"],
        expected=_CHECKPOINT_MODEL_CONFIG_FIELDS,
        context="SAE model_config",
    )
    if model_config["architecture"] != "topk_sae":
        raise ValueError("unsupported SAE checkpoint architecture")
    input_dim = _positive_integer(
        model_config["input_dim"],
        field="model_config.input_dim",
    )
    dictionary_size = _positive_integer(
        model_config["dict_size"],
        field="model_config.dict_size",
    )
    top_k = _positive_integer(
        model_config["top_k"],
        field="model_config.top_k",
    )
    _positive_integer(
        model_config["dead_threshold_steps"],
        field="model_config.dead_threshold_steps",
    )
    if top_k > dictionary_size:
        raise ValueError("model_config.top_k exceeds dictionary size")

    args = checkpoint["args"]
    if not isinstance(args, Mapping):
        raise ValueError("SAE checkpoint args must be a mapping")
    training_config = args.get("config")
    if not isinstance(training_config, Mapping):
        raise ValueError("SAE checkpoint args.config must be a mapping")
    backbone_key = training_config.get("backbone")
    if not isinstance(backbone_key, str) or not backbone_key:
        raise ValueError(
            "SAE checkpoint args.config.backbone must be a nonempty string"
        )

    state = _strict_mapping(
        checkpoint["model_state_dict"],
        expected=_CHECKPOINT_STATE_FIELDS,
        context="SAE model_state_dict",
    )
    expected_shapes = {
        "pre_bias": (input_dim,),
        "encoder.weight": (dictionary_size, input_dim),
        "encoder.bias": (dictionary_size,),
        "decoder.weight": (input_dim, dictionary_size),
        "steps_since_fired": (dictionary_size,),
    }
    for key, shape in expected_shapes.items():
        value = state[key]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError(
                f"SAE checkpoint tensor {key!r} must have shape {shape}"
            )
    for key in {
        "pre_bias",
        "encoder.weight",
        "encoder.bias",
        "decoder.weight",
    }:
        value = state[key]
        if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
            raise ValueError(
                f"SAE checkpoint tensor {key!r} must contain finite floats"
            )

    tensors = {
        "pre_bias": _cpu_contiguous(state["pre_bias"]),
        "encoder.weight": _cpu_contiguous(state["encoder.weight"]),
        "encoder.bias": _cpu_contiguous(state["encoder.bias"]),
    }
    if role == "reli":
        tensors["decoder_atoms"] = (
            state["decoder.weight"]
            .detach()
            .to(device="cpu", dtype=torch.float16)
            .T.contiguous()
        )
        tensors["decoder_pre_bias"] = (
            state["pre_bias"]
            .detach()
            .to(device="cpu", dtype=torch.float16)
            .contiguous()
        )
        if not bool(torch.isfinite(tensors["decoder_atoms"]).all()) or not bool(
            torch.isfinite(tensors["decoder_pre_bias"]).all()
        ):
            raise ValueError("SAE decoder tensors overflowed FP16")
    return backbone_key, input_dim, dictionary_size, tensors


def _validate_serving_shapes(
    specs: Mapping[str, SAETensorSpec],
    *,
    input_dim: int,
    dictionary_size: int,
    role: str,
) -> None:
    expected = {
        "pre_bias": (input_dim,),
        "encoder.weight": (dictionary_size, input_dim),
        "encoder.bias": (dictionary_size,),
    }
    if role == "reli":
        expected.update(
            {
                "decoder_atoms": (dictionary_size, input_dim),
                "decoder_pre_bias": (input_dim,),
            }
        )
    for key, shape in expected.items():
        if specs[key].shape != shape:
            raise ValueError(
                f"SAE serving tensor {key!r} must have shape {shape}"
            )
    if role == "reli" and (
        specs["decoder_atoms"].dtype != "float16"
        or specs["decoder_pre_bias"].dtype != "float16"
    ):
        raise ValueError("ReLI decoder serving tensors must use float16")


def _validate_expectations(
    manifest: SAEServingManifest,
    *,
    expected_checkpoint: str | Path | None,
    expected_checkpoint_sha256: str | None,
    expected_backbone: str | None,
    expected_role: str | None,
) -> None:
    checkpoint_hash = expected_checkpoint_sha256
    if checkpoint_hash is not None:
        _validate_sha256(
            checkpoint_hash,
            field="expected_checkpoint_sha256",
        )
    if expected_checkpoint is not None:
        computed = _sha256_file(
            _regular_file(
                Path(expected_checkpoint),
                context="expected SAE checkpoint",
            )
        )
        if checkpoint_hash is not None and computed != checkpoint_hash:
            raise ValueError(
                "expected checkpoint path and SHA-256 describe different files"
            )
        checkpoint_hash = computed
    if (
        checkpoint_hash is not None
        and checkpoint_hash != manifest.checkpoint_sha256
    ):
        raise ValueError("SAE serving artifact checkpoint does not match")
    if (
        expected_backbone is not None
        and expected_backbone != manifest.backbone_key
    ):
        raise ValueError("SAE serving artifact backbone does not match")
    if expected_role is not None:
        _validate_role(expected_role)
        if expected_role != manifest.role:
            raise ValueError("SAE serving artifact role does not match")


def _artifact_identity(
    *,
    role: str,
    backbone_key: str,
    input_dim: int,
    dictionary_size: int,
    checkpoint_sha256: str,
    tensors: Mapping[str, Mapping[str, Any]],
) -> str:
    return _canonical_sha256(
        {
            "schema": SAE_SERVING_SCHEMA,
            "artifact_type": "sae_serving",
            "role": role,
            "backbone_key": backbone_key,
            "input_dim": input_dim,
            "dictionary_size": dictionary_size,
            "checkpoint_sha256": checkpoint_sha256,
            "tensors": {
                key: dict(tensors[key]) for key in sorted(tensors)
            },
        }
    )


def _tensor_spec(tensor: torch.Tensor) -> SAETensorSpec:
    return SAETensorSpec(
        dtype=str(tensor.dtype).removeprefix("torch."),
        shape=tuple(tensor.shape),
        layout="contiguous" if tensor.is_contiguous() else "strided",
        sha256=_tensor_sha256(tensor),
    )


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().to("cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(value.view(torch.uint8).numpy().tobytes(order="C"))
    return digest.hexdigest()


def _cpu_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to(device="cpu").contiguous().clone()


def _save_state(
    tensors: Mapping[str, torch.Tensor],
    destination: Path,
) -> None:
    ordered = {key: tensors[key] for key in sorted(tensors)}
    torch.save(ordered, destination)
    with destination.open("rb") as handle:
        os.fsync(handle.fileno())


def _safe_torch_load(path: Path) -> Any:
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError as error:
        raise RuntimeError(
            "loading SAE serving artifacts requires a PyTorch version that "
            "supports torch.load(weights_only=True)"
        ) from error


def _tensor_names(role: str) -> set[str]:
    return set(_ACCESS_TENSORS if role == "access" else _RELI_TENSORS)


def _validate_role(role: str) -> str:
    if not isinstance(role, str) or role not in _ROLES:
        raise ValueError(f"role must be one of {sorted(_ROLES)}")
    return role


def _positive_integer(value: Any, *, field: str) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value <= 0
    ):
        raise ValueError(f"{field} must be a positive integer")
    return int(value)


def _strict_mapping(
    payload: Any,
    *,
    expected: set[str],
    context: str,
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{context} must be a mapping")
    keys = set(payload)
    if any(not isinstance(key, str) for key in keys):
        raise ValueError(f"{context} keys must be strings")
    if keys != expected:
        missing = sorted(expected - keys)
        unknown = sorted(keys - expected)
        raise ValueError(
            f"{context} fields are invalid "
            f"(missing={missing}, unknown={unknown})"
        )
    return dict(payload)


def _validate_sha256(value: Any, *, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{field} must be a SHA-256 digest") from error


def _regular_file(path: Path, *, context: str) -> Path:
    if path.is_symlink():
        raise ValueError(f"{context} must not be a symlink")
    if not path.is_file():
        raise FileNotFoundError(f"{context} does not exist: {path}")
    return path


def _artifact_file(root: Path, name: str) -> Path:
    path = root / name
    if path.is_symlink():
        raise ValueError(f"SAE serving artifact file must not be a symlink: {name}")
    if not path.is_file():
        raise FileNotFoundError(
            f"SAE serving artifact is incomplete: missing {name}"
        )
    resolved_root = root.resolve(strict=True)
    resolved_path = path.resolve(strict=True)
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(
            f"SAE serving artifact file escapes its root: {name}"
        ) from error
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    _validate_portable(payload)
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_portable(value: Any, *, location: str = "metadata") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{location} keys must be strings")
            _validate_portable(child, location=f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _validate_portable(child, location=f"{location}[{index}]")
    elif isinstance(value, str):
        if Path(value).is_absolute():
            raise ValueError(f"{location} contains an absolute path")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{location} contains a nonfinite number")
    elif value is not None and not isinstance(value, (bool, int, float)):
        raise ValueError(f"{location} contains a non-JSON value")


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_text(path: Path, value: str) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = [
    "SAE_SERVING_SCHEMA",
    "SAEServingArtifact",
    "SAEServingManifest",
    "SAETensorSpec",
    "export_sae_serving_artifact",
    "load_sae_serving_artifact",
]
