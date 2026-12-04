"""Public interface for frozen visual-document-retrieval backbones."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence

import torch


@dataclass(frozen=True)
class PageEmbedding:
    """One page's token embeddings and aligned visual-token mask."""

    embeddings: torch.Tensor
    visual_mask: torch.Tensor

    def validate(self, *, expected_dim: int) -> "PageEmbedding":
        """Validate the portable feature contract used by ReLI."""

        if not isinstance(self.embeddings, torch.Tensor):
            raise TypeError("page embeddings must be a torch.Tensor")
        if self.embeddings.ndim != 2:
            raise ValueError("page embeddings must be a rank-2 tensor")
        if self.embeddings.shape[0] <= 0:
            raise ValueError("page embeddings must contain at least one token")
        if self.embeddings.shape[1] != int(expected_dim):
            raise ValueError(
                "page embedding dimension mismatch: "
                f"got {self.embeddings.shape[1]}, expected {expected_dim}"
            )
        if self.embeddings.device.type != "cpu":
            raise ValueError("page embeddings must be returned on CPU")
        if self.embeddings.dtype != torch.bfloat16:
            raise ValueError(
                f"page embeddings must use torch.bfloat16, got {self.embeddings.dtype}"
            )
        if not bool(torch.isfinite(self.embeddings).all()):
            raise ValueError("page embeddings contain NaN or Inf")

        if not isinstance(self.visual_mask, torch.Tensor):
            raise TypeError("page visual mask must be a torch.Tensor")
        if self.visual_mask.ndim != 1:
            raise ValueError("page visual mask must be a rank-1 tensor")
        if self.visual_mask.shape[0] != self.embeddings.shape[0]:
            raise ValueError("page visual mask must align with page embeddings")
        if self.visual_mask.device.type != "cpu":
            raise ValueError("page visual mask must be returned on CPU")
        if self.visual_mask.dtype != torch.bool:
            raise ValueError(
                f"page visual mask must use torch.bool, got {self.visual_mask.dtype}"
            )
        return self


class FrozenVDRAdapter(ABC):
    """Common lifecycle and output contract for frozen VDR backbones.

    Concrete adapters own only model loading and feature extraction. They
    return raw CPU BF16 embeddings; shared ReLI preprocessing applies L2
    normalization before SAE training, indexing, or retrieval.
    """

    model_key: str = "base"
    model_family: str = "base"
    uses_max_num_visual_tokens: bool = False

    def __init__(
        self,
        *,
        model_id: str,
        backbone_key: str | None = None,
        revision: str = "main",
        device: str | torch.device = "cuda",
        expected_dim: int,
        use_fast: bool = True,
        attention_impl: str = "flash_attention_2",
        max_num_visual_tokens: int = 1280,
    ) -> None:
        if int(expected_dim) <= 0:
            raise ValueError("expected_dim must be positive")
        self.model_id = str(model_id)
        self.backbone_key = backbone_key or self.model_key
        if not isinstance(revision, str) or not revision:
            raise ValueError("revision must be a nonempty string")
        self.revision = revision
        self.resolved_revision = revision
        self.device = torch.device(device)
        self.expected_dim = int(expected_dim)
        self.embed_dim: int | None = None
        self.use_fast = bool(use_fast)
        self.attention_impl = str(attention_impl)
        self.max_num_visual_tokens = int(max_num_visual_tokens)
        self.model: Any | None = None
        self.processor: Any | None = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @abstractmethod
    def load(self) -> "FrozenVDRAdapter":
        """Load and freeze the model and processor."""

    @abstractmethod
    def _encode_pages(
        self,
        images: Sequence[Any],
        page_token_mode: str,
    ) -> list[PageEmbedding]:
        """Implement model-specific page encoding."""

    @abstractmethod
    def _encode_queries(
        self,
        query_texts: Sequence[str],
    ) -> list[torch.Tensor]:
        """Implement model-specific query encoding."""

    @torch.inference_mode()
    def encode_pages(
        self,
        images: Sequence[Any],
        page_token_mode: str,
    ) -> list[PageEmbedding]:
        """Encode pages and enforce ReLI's portable feature contract."""

        self.require_loaded()
        if not images:
            raise ValueError("images must contain at least one page")
        if page_token_mode not in {"all_valid", "visual_only"}:
            raise ValueError(
                "page_token_mode must be 'all_valid' or 'visual_only'"
            )
        outputs = self._encode_pages(images, page_token_mode)
        return self.validate_page_outputs(
            outputs,
            expected_batch_size=len(images),
        )

    @torch.inference_mode()
    def encode_queries(
        self,
        query_texts: Sequence[str],
    ) -> list[torch.Tensor]:
        """Encode queries and enforce ReLI's portable feature contract."""

        self.require_loaded()
        if not query_texts:
            raise ValueError("query_texts must contain at least one query")
        for index, text in enumerate(query_texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"query_texts[{index}] must be a nonempty string"
                )
        outputs = self._encode_queries(query_texts)
        return self.validate_query_outputs(
            outputs,
            expected_batch_size=len(query_texts),
        )

    def _finalize_load(
        self,
        *,
        model: Any,
        processor: Any,
        embed_dim: int,
    ) -> "FrozenVDRAdapter":
        """Freeze a concrete model and publish its validated loaded state."""

        if int(embed_dim) != self.expected_dim:
            raise ValueError(
                f"{self.model_key} embedding dimension mismatch: "
                f"got {embed_dim}, expected {self.expected_dim}"
            )
        if hasattr(model, "eval"):
            model.eval()
        if hasattr(model, "requires_grad_"):
            model.requires_grad_(False)
        self.model = model
        self.processor = processor
        self.embed_dim = int(embed_dim)
        config = getattr(model, "config", None)
        commit_hash = getattr(config, "_commit_hash", None)
        if isinstance(commit_hash, str) and commit_hash:
            self.resolved_revision = commit_hash
        self._loaded = True
        return self

    def require_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError(
                f"{self.__class__.__name__} is not loaded; call load() first"
            )

    def validate_page_outputs(
        self,
        outputs: Sequence[PageEmbedding],
        *,
        expected_batch_size: int | None = None,
    ) -> list[PageEmbedding]:
        """Validate and materialize a page-extraction batch."""

        values = list(outputs)
        if expected_batch_size is not None and len(values) != int(expected_batch_size):
            raise ValueError(
                f"page output batch has {len(values)} items, "
                f"expected {expected_batch_size}"
            )
        for value in values:
            if not isinstance(value, PageEmbedding):
                raise TypeError("page outputs must contain PageEmbedding instances")
            value.validate(expected_dim=self.expected_dim)
        return values

    def validate_query_outputs(
        self,
        outputs: Sequence[torch.Tensor],
        *,
        expected_batch_size: int | None = None,
    ) -> list[torch.Tensor]:
        """Validate and materialize a query-extraction batch."""

        values = list(outputs)
        if expected_batch_size is not None and len(values) != int(expected_batch_size):
            raise ValueError(
                f"query output batch has {len(values)} items, "
                f"expected {expected_batch_size}"
            )
        for value in values:
            if not isinstance(value, torch.Tensor) or value.ndim != 2:
                raise ValueError("query embeddings must be rank-2 tensors")
            if value.shape[0] <= 0:
                raise ValueError("query embeddings must contain at least one token")
            if value.shape[1] != self.expected_dim:
                raise ValueError(
                    "query embedding dimension mismatch: "
                    f"got {value.shape[1]}, expected {self.expected_dim}"
                )
            if value.device.type != "cpu":
                raise ValueError("query embeddings must be returned on CPU")
            if value.dtype != torch.bfloat16:
                raise ValueError(
                    f"query embeddings must use torch.bfloat16, got {value.dtype}"
                )
            if not bool(torch.isfinite(value).all()):
                raise ValueError("query embeddings contain NaN or Inf")
        return values

    def close(self) -> None:
        """Release model-owned state. Calling this method repeatedly is safe."""

        self.model = None
        self.processor = None
        self.embed_dim = None
        self.resolved_revision = self.revision
        self._loaded = False
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "FrozenVDRAdapter":
        if not self.is_loaded:
            self.load()
        self.require_loaded()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
