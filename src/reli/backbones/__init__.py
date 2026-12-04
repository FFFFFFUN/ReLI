"""Adapters for frozen visual document retrieval backbones."""

from .base import FrozenVDRAdapter, PageEmbedding
from .registry import (
    BACKBONES,
    BackboneSpec,
    build_adapter,
    get_backbone_spec,
    infer_backbone_key,
    list_backbones,
    load_adapter_class,
)

__all__ = [
    "BACKBONES",
    "BackboneSpec",
    "FrozenVDRAdapter",
    "PageEmbedding",
    "build_adapter",
    "get_backbone_spec",
    "infer_backbone_key",
    "list_backbones",
    "load_adapter_class",
]
