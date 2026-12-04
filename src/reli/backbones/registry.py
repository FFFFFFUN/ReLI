"""Lazy registry for the four frozen backbones evaluated with ReLI."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Type

from .base import FrozenVDRAdapter


@dataclass(frozen=True)
class BackboneSpec:
    key: str
    family: str
    model_id: str
    expected_dim: int
    module: str
    class_name: str
    install_extra: str


BACKBONES: dict[str, BackboneSpec] = {
    "colqwen25": BackboneSpec(
        key="colqwen25",
        family="colqwen25",
        model_id="vidore/colqwen2.5-v0.2",
        expected_dim=128,
        module="reli.backbones.colqwen25",
        class_name="ColQwen25Adapter",
        install_extra="colqwen",
    ),
    "argus9b": BackboneSpec(
        key="argus9b",
        family="argus",
        model_id="DataScience-UIBK/Argus-Colqwen3.5-9b-v0-bf16",
        expected_dim=1024,
        module="reli.backbones.argus",
        class_name="ArgusAdapter",
        install_extra="argus",
    ),
    "nemotron4b": BackboneSpec(
        key="nemotron4b",
        family="nemotron",
        model_id="nvidia/nemotron-colembed-vl-4b-v2",
        expected_dim=2560,
        module="reli.backbones.nemotron",
        class_name="NemotronAdapter",
        install_extra="nemotron",
    ),
    "nemotron8b": BackboneSpec(
        key="nemotron8b",
        family="nemotron",
        model_id="nvidia/nemotron-colembed-vl-8b-v2",
        expected_dim=4096,
        module="reli.backbones.nemotron",
        class_name="NemotronAdapter",
        install_extra="nemotron",
    ),
}


def list_backbones() -> tuple[str, ...]:
    return tuple(BACKBONES)


def infer_backbone_key(identifier: str) -> str:
    """Resolve a registered key or model ID without guessing a family."""

    raw = str(identifier).strip()
    lowered = raw.lower()
    basename = Path(raw).name.lower()
    for key, spec in BACKBONES.items():
        if lowered in {key.lower(), spec.model_id.lower()}:
            return key
        if basename == spec.model_id.rsplit("/", 1)[-1].lower():
            return key
    choices = ", ".join(list_backbones())
    raise ValueError(
        f"unknown backbone {identifier!r}; use one of {choices} or a registered model ID"
    )


def get_backbone_spec(identifier: str) -> BackboneSpec:
    return BACKBONES[infer_backbone_key(identifier)]


def load_adapter_class(identifier: str) -> Type[FrozenVDRAdapter]:
    """Import only the adapter selected by ``identifier``."""

    spec = get_backbone_spec(identifier)
    try:
        module = importlib.import_module(spec.module)
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            f"{spec.key} support is unavailable. Install the optional dependencies "
            f"with `pip install -e \".[{spec.install_extra}]\"`."
        ) from error
    adapter_class = getattr(module, spec.class_name, None)
    if not isinstance(adapter_class, type) or not issubclass(
        adapter_class, FrozenVDRAdapter
    ):
        raise TypeError(
            f"{spec.module}.{spec.class_name} is not a FrozenVDRAdapter subclass"
        )
    return adapter_class


def build_adapter(
    identifier: str,
    *,
    model_id: str | None = None,
    device: str = "cuda",
    load: bool = True,
    **kwargs: Any,
) -> FrozenVDRAdapter:
    """Construct one registered adapter and optionally load its weights."""

    spec = get_backbone_spec(identifier)
    adapter_class = load_adapter_class(spec.key)
    adapter = adapter_class(
        model_id=model_id or spec.model_id,
        backbone_key=spec.key,
        device=device,
        expected_dim=spec.expected_dim,
        **kwargs,
    )
    if load:
        adapter.load()
    return adapter
