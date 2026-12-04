"""ColQwen2.5 adapter for raw late-interaction embeddings."""

from __future__ import annotations

from typing import Any, Sequence

import torch

from .base import FrozenVDRAdapter, PageEmbedding
from .utils import maybe_autocast, select_page_tokens, to_device


class ColQwen25Adapter(FrozenVDRAdapter):
    """Extract raw ColQwen2.5 page and query token embeddings."""

    model_key = "colqwen25"
    model_family = "colqwen25"

    def load(self) -> "ColQwen25Adapter":
        try:
            from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
        except (ImportError, ModuleNotFoundError) as error:
            raise ModuleNotFoundError(
                "ColQwen2.5 support requires colpali-engine. "
                'Install the optional dependencies with `pip install -e ".[colqwen]"`.'
            ) from error

        model_kwargs: dict[str, Any] = {
            "device_map": str(self.device),
            "revision": self.revision,
            "torch_dtype": (
                torch.bfloat16 if self.device.type == "cuda" else torch.float32
            ),
        }
        if self.device.type == "cuda" and self.attention_impl:
            model_kwargs["attn_implementation"] = self.attention_impl

        model = ColQwen2_5.from_pretrained(self.model_id, **model_kwargs)
        processor = ColQwen2_5_Processor.from_pretrained(
            self.model_id,
            revision=self.revision,
            use_fast=self.use_fast,
        )
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        return self._finalize_load(
            model=model,
            processor=processor,
            embed_dim=128,
        )

    def _encode_pages(
        self,
        images: Sequence[Any],
        page_token_mode: str,
    ) -> list[PageEmbedding]:
        if not hasattr(self.processor, "process_images"):
            raise AttributeError(
                "ColQwen2.5 processor does not provide process_images()."
            )
        if not hasattr(self.processor, "get_image_mask"):
            raise AttributeError(
                "ColQwen2.5 processor does not provide get_image_mask()."
            )

        batch_cpu = self.processor.process_images(images)
        image_mask = self.processor.get_image_mask(batch_cpu)
        batch = to_device(batch_cpu, self.device)
        image_mask = image_mask.to(self.device)
        attention_mask = _attention_mask(batch, model_name="ColQwen2.5")

        with maybe_autocast(self.device):
            embeddings = self.model(**batch, normalize=False)
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 3:
            raise TypeError(
                "ColQwen2.5 forward must return a rank-3 embedding tensor."
            )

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
            raise AttributeError(
                "ColQwen2.5 processor does not provide process_queries()."
            )

        batch = to_device(self.processor.process_queries(query_texts), self.device)
        attention_mask = _attention_mask(batch, model_name="ColQwen2.5")
        with maybe_autocast(self.device):
            embeddings = self.model(**batch, normalize=False)
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 3:
            raise TypeError(
                "ColQwen2.5 forward must return a rank-3 embedding tensor."
            )
        return [
            embeddings[index][attention_mask[index].bool()]
            .detach()
            .cpu()
            .to(torch.bfloat16)
            for index in range(embeddings.shape[0])
        ]


def _attention_mask(batch: dict[str, Any], *, model_name: str) -> torch.Tensor:
    mask = batch.get("attention_mask")
    if not isinstance(mask, torch.Tensor) or mask.ndim != 2:
        raise ValueError(
            f"{model_name} processor output must contain a rank-2 attention_mask."
        )
    return mask
