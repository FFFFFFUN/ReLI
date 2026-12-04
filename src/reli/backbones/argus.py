"""Argus-9B adapter for raw late-interaction embeddings."""

from __future__ import annotations

import warnings
from typing import Any, Optional, Sequence

import torch

from .base import FrozenVDRAdapter, PageEmbedding
from .utils import maybe_autocast, select_page_tokens, to_device


class ArgusAdapter(FrozenVDRAdapter):
    """Extract Argus retrieval vectors from ``outputs.embeddings``."""

    model_key = "argus9b"
    model_family = "argus"
    uses_max_num_visual_tokens = True

    def load(self) -> "ArgusAdapter":
        try:
            from transformers import AutoModel, AutoProcessor
        except (ImportError, ModuleNotFoundError) as error:
            raise ModuleNotFoundError(
                "Argus support requires transformers and its remote-code dependencies. "
                'Install the optional dependencies with `pip install -e ".[argus]"`.'
            ) from error

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "device_map": str(self.device),
            "revision": self.revision,
            "torch_dtype": (
                torch.bfloat16 if self.device.type == "cuda" else torch.float32
            ),
        }
        if self.device.type == "cuda" and self.attention_impl:
            model_kwargs["attn_implementation"] = self.attention_impl

        try:
            model = AutoModel.from_pretrained(self.model_id, **model_kwargs)
        except TypeError as error:
            if (
                "attn_implementation" not in model_kwargs
                or "attn_implementation" not in str(error)
            ):
                raise
            warnings.warn(
                "This Argus checkpoint does not accept attn_implementation; "
                "retrying with the checkpoint's default attention backend.",
                RuntimeWarning,
                stacklevel=2,
            )
            model_kwargs.pop("attn_implementation")
            model = AutoModel.from_pretrained(self.model_id, **model_kwargs)

        processor_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "revision": self.revision,
            "use_fast": self.use_fast,
        }
        if self.max_num_visual_tokens > 0:
            processor_kwargs["max_num_visual_tokens"] = self.max_num_visual_tokens
        try:
            processor = AutoProcessor.from_pretrained(
                self.model_id,
                **processor_kwargs,
            )
        except TypeError as error:
            if "use_fast" not in str(error):
                raise
            warnings.warn(
                "This Argus processor does not accept use_fast; retrying with "
                "the processor's default tokenizer implementation.",
                RuntimeWarning,
                stacklevel=2,
            )
            processor_kwargs.pop("use_fast", None)
            processor = AutoProcessor.from_pretrained(
                self.model_id,
                **processor_kwargs,
            )

        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        return self._finalize_load(
            model=model,
            processor=processor,
            embed_dim=self._infer_retrieval_dim(model),
        )

    def _infer_retrieval_dim(self, model: Any) -> int:
        candidates = (
            getattr(model, "retrieval_dim", None),
            getattr(getattr(model, "config", None), "retrieval_dim", None),
            self.expected_dim,
        )
        for value in candidates:
            if isinstance(value, int) and value > 0:
                if value == self.expected_dim and all(
                    candidate is None for candidate in candidates[:-1]
                ):
                    warnings.warn(
                        "Argus does not expose retrieval_dim in model metadata; "
                        "the configured dimension will be checked against the "
                        "first extracted batch.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                return value
        raise AttributeError(
            "Could not infer the Argus retrieval dimension from the loaded model."
        )

    def _get_image_mask(
        self,
        batch_cpu: dict[str, Any],
        batch_device: dict[str, Any],
    ) -> torch.Tensor:
        if hasattr(self.processor, "get_image_mask"):
            try:
                mask = self.processor.get_image_mask(batch_cpu)
            except (RuntimeError, TypeError, ValueError):
                warnings.warn(
                    "Argus image-mask extraction required a device batch; "
                    "retrying without changing token-selection semantics.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                mask = self.processor.get_image_mask(batch_device)
            if not isinstance(mask, torch.Tensor):
                raise TypeError("Argus get_image_mask() must return a tensor.")
            return mask.to(self.device).bool()

        image_token_id: Optional[int] = getattr(
            self.processor,
            "image_token_id",
            None,
        )
        if image_token_id is None:
            tokenizer = getattr(self.processor, "tokenizer", None)
            if tokenizer is None or not hasattr(tokenizer, "convert_tokens_to_ids"):
                raise AttributeError(
                    "Argus processor provides neither get_image_mask() nor an "
                    "image-token ID."
                )
            image_token = getattr(self.processor, "image_token", "<|image_pad|>")
            image_token_id = tokenizer.convert_tokens_to_ids(image_token)
        if not isinstance(image_token_id, int):
            raise ValueError("Argus image-token ID must be an integer.")
        input_ids = batch_device.get("input_ids")
        if not isinstance(input_ids, torch.Tensor):
            raise ValueError(
                "Argus processor output must contain input_ids to infer image tokens."
            )
        return input_ids.eq(image_token_id).bool()

    def _encode_pages(
        self,
        images: Sequence[Any],
        page_token_mode: str,
    ) -> list[PageEmbedding]:
        if not hasattr(self.processor, "process_images"):
            raise AttributeError("Argus processor does not provide process_images().")
        rgb_images = [
            image.convert("RGB") if hasattr(image, "convert") else image
            for image in images
        ]
        batch_cpu = self.processor.process_images(rgb_images)
        batch = to_device(batch_cpu, self.device)
        image_mask = self._get_image_mask(batch_cpu, batch)
        attention_mask = _attention_mask(batch)

        with maybe_autocast(self.device):
            embeddings = self._forward_embeddings(batch)

        results: list[PageEmbedding] = []
        for index in range(embeddings.shape[0]):
            valid_mask = attention_mask[index].bool()
            valid_embeddings = embeddings[index][valid_mask]
            valid_visual_mask = image_mask[index][valid_mask].bool()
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
            raise AttributeError("Argus processor does not provide process_queries().")
        batch = to_device(self.processor.process_queries(query_texts), self.device)
        attention_mask = _attention_mask(batch)
        with maybe_autocast(self.device):
            embeddings = self._forward_embeddings(batch)
        return [
            embeddings[index][attention_mask[index].bool()]
            .detach()
            .cpu()
            .to(torch.bfloat16)
            for index in range(embeddings.shape[0])
        ]

    def _forward_embeddings(self, batch: dict[str, Any]) -> torch.Tensor:
        outputs = self.model(**batch)
        embeddings = getattr(outputs, "embeddings", None)
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 3:
            raise AttributeError(
                "Argus forward output must provide rank-3 `outputs.embeddings`."
            )
        return embeddings


def _attention_mask(batch: dict[str, Any]) -> torch.Tensor:
    mask = batch.get("attention_mask")
    if not isinstance(mask, torch.Tensor) or mask.ndim != 2:
        raise ValueError(
            "Argus processor output must contain a rank-2 attention_mask."
        )
    return mask
