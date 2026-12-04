"""Nemotron ColEmbed-VL adapter for raw late-interaction embeddings."""

from __future__ import annotations

import importlib
import warnings
from typing import Any, Sequence

import torch

from .base import FrozenVDRAdapter, PageEmbedding
from .utils import maybe_autocast, select_page_tokens, to_device


class NemotronAdapter(FrozenVDRAdapter):
    """Extract Nemotron retrieval vectors from ``last_hidden_state``."""

    model_key = "nemotron"
    model_family = "nemotron"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.image_pad_id: int | None = None

    def load(self) -> "NemotronAdapter":
        try:
            from transformers import AutoModel, AutoProcessor
        except (ImportError, ModuleNotFoundError) as error:
            raise ModuleNotFoundError(
                "Nemotron support requires transformers and its remote-code "
                "dependencies. Install the optional dependencies with "
                '`pip install -e ".[nemotron]"`.'
            ) from error

        _patch_auto_docstring_for_remote_models()
        model_kwargs: dict[str, Any] = {
            "device_map": str(self.device),
            "trust_remote_code": True,
            "revision": self.revision,
            "dtype": (
                torch.bfloat16 if self.device.type == "cuda" else torch.float32
            ),
        }
        if self.device.type == "cuda" and self.attention_impl:
            model_kwargs["attn_implementation"] = self.attention_impl

        model = AutoModel.from_pretrained(self.model_id, **model_kwargs)
        processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            revision=self.revision,
            use_fast=self.use_fast,
            fix_mistral_regex=True,
        )
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None or not hasattr(tokenizer, "convert_tokens_to_ids"):
            raise AttributeError(
                "Nemotron processor tokenizer cannot resolve the image padding token."
            )
        image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        if not isinstance(image_pad_id, int) or image_pad_id < 0:
            raise ValueError(
                "Nemotron image padding token ID must be a nonnegative integer."
            )

        self.image_pad_id = image_pad_id
        return self._finalize_load(
            model=model,
            processor=processor,
            embed_dim=_infer_embed_dim(model, fallback=self.expected_dim),
        )

    def _encode_pages(
        self,
        images: Sequence[Any],
        page_token_mode: str,
    ) -> list[PageEmbedding]:
        if not hasattr(self.processor, "process_documents"):
            raise AttributeError(
                "Nemotron processor does not provide process_documents()."
            )
        documents = [{"image": image, "text": ""} for image in images]
        batch = to_device(self.processor.process_documents(documents), self.device)
        attention_mask = _attention_mask(batch)
        input_ids = batch.get("input_ids")
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
            raise ValueError(
                "Nemotron processor output must contain rank-2 input_ids."
            )
        if self.image_pad_id is None:
            raise RuntimeError("Nemotron image padding token ID is not initialized.")

        with maybe_autocast(self.device):
            hidden = self._forward_hidden_state(batch)

        results: list[PageEmbedding] = []
        for index in range(hidden.shape[0]):
            valid_mask = attention_mask[index].bool()
            valid_embeddings = hidden[index][valid_mask]
            valid_visual_mask = input_ids[index][valid_mask].eq(self.image_pad_id)
            selected_embeddings, selected_visual_mask = select_page_tokens(
                valid_embeddings,
                valid_visual_mask,
                page_token_mode,
            )
            results.append(
                PageEmbedding(
                    embeddings=selected_embeddings.detach()
                    .cpu()
                    .to(torch.bfloat16),
                    visual_mask=selected_visual_mask.detach().cpu().bool(),
                )
            )
        return results

    def _encode_queries(
        self,
        query_texts: Sequence[str],
    ) -> list[torch.Tensor]:
        if not hasattr(self.processor, "process_queries"):
            raise AttributeError(
                "Nemotron processor does not provide process_queries()."
            )
        batch = to_device(self.processor.process_queries(query_texts), self.device)
        attention_mask = _attention_mask(batch)
        with maybe_autocast(self.device):
            hidden = self._forward_hidden_state(batch)
        return [
            hidden[index][attention_mask[index].bool()]
            .detach()
            .cpu()
            .to(torch.bfloat16)
            for index in range(hidden.shape[0])
        ]

    def _forward_hidden_state(self, batch: dict[str, Any]) -> torch.Tensor:
        outputs = self.model(**batch)
        hidden = getattr(outputs, "last_hidden_state", None)
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
            raise AttributeError(
                "Nemotron forward output must provide rank-3 "
                "`outputs.last_hidden_state`."
            )
        return hidden

    def close(self) -> None:
        self.image_pad_id = None
        super().close()


def _attention_mask(batch: dict[str, Any]) -> torch.Tensor:
    mask = batch.get("attention_mask")
    if not isinstance(mask, torch.Tensor) or mask.ndim != 2:
        raise ValueError(
            "Nemotron processor output must contain a rank-2 attention_mask."
        )
    return mask


def _infer_embed_dim(model: Any, *, fallback: int) -> int:
    config = getattr(model, "config", None)
    candidates = (
        getattr(config, "embed_dim", None),
        getattr(config, "projection_dim", None),
        getattr(config, "hidden_size", None),
        getattr(getattr(config, "text_config", None), "hidden_size", None),
        getattr(getattr(config, "vision_config", None), "out_hidden_size", None),
        getattr(getattr(config, "vision_config", None), "hidden_size", None),
        fallback,
    )
    for value in candidates:
        if isinstance(value, int) and value > 0:
            if value == fallback and all(candidate is None for candidate in candidates[:-1]):
                warnings.warn(
                    "Nemotron does not expose an embedding dimension in model "
                    "metadata; the configured dimension will be checked against "
                    "the first extracted batch.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return value
    raise AttributeError(
        "Could not infer the Nemotron embedding dimension from the loaded model."
    )


def _patch_auto_docstring_for_remote_models() -> None:
    """Keep compatible remote model code importable across Transformers versions."""

    def identity_auto_docstring(obj=None, **kwargs):
        del kwargs

        def decorator(inner_obj):
            return inner_obj

        if obj is not None:
            return decorator(obj)
        return decorator

    try:
        transformers_utils = importlib.import_module("transformers.utils")
    except ModuleNotFoundError:
        return
    transformers_utils.auto_docstring = identity_auto_docstring

    for module_name in (
        "transformers.utils.auto_docstring",
        "transformers.models.qwen3_vl.modeling_qwen3_vl",
    ):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue
        except Exception as error:
            raise RuntimeError(
                f"Could not apply the Nemotron compatibility patch to {module_name}"
            ) from error
        module.auto_docstring = identity_auto_docstring
