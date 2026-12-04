from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

import torch

from reli.backbones.argus import ArgusAdapter
from reli.backbones.colqwen25 import ColQwen25Adapter
from reli.backbones.nemotron import NemotronAdapter


class _FrozenFakeModel:
    def __init__(self) -> None:
        self.eval_called = False
        self.requires_grad_value = True
        self.calls: list[dict] = []

    def eval(self):
        self.eval_called = True
        return self

    def requires_grad_(self, value: bool):
        self.requires_grad_value = value
        return self


class _Tokenizer:
    def __init__(self) -> None:
        self.pad_token_id = None
        self.eos_token_id = 7

    def convert_tokens_to_ids(self, token: str) -> int:
        if token != "<|image_pad|>":
            raise AssertionError(token)
        return 99


def _raw_embeddings(batch_size: int, tokens: int, dim: int) -> torch.Tensor:
    values = torch.arange(
        1,
        batch_size * tokens * dim + 1,
        dtype=torch.float32,
    )
    return values.reshape(batch_size, tokens, dim).to(torch.bfloat16)


class _ColModel(_FrozenFakeModel):
    last_instance = None

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.load_args = (model_id, kwargs)
        cls.last_instance = cls()
        return cls.last_instance

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        batch_size, tokens = kwargs["attention_mask"].shape
        return _raw_embeddings(batch_size, tokens, 128)


class _ColProcessor:
    last_instance = None

    def __init__(self) -> None:
        self.tokenizer = _Tokenizer()

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.load_args = (model_id, kwargs)
        cls.last_instance = cls()
        return cls.last_instance

    def process_images(self, images):
        self.images = list(images)
        return {
            "attention_mask": torch.tensor([[1, 1, 0]] * len(images)),
            "input_ids": torch.tensor([[10, 11, 0]] * len(images)),
        }

    def get_image_mask(self, batch):
        return batch["input_ids"].eq(10)

    def process_queries(self, query_texts):
        self.queries = list(query_texts)
        return {
            "attention_mask": torch.tensor([[1, 0, 1]] * len(query_texts)),
            "input_ids": torch.tensor([[20, 0, 21]] * len(query_texts)),
        }


class _ArgusModel(_FrozenFakeModel):
    retrieval_dim = 1024
    last_instance = None

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.load_args = (model_id, kwargs)
        cls.last_instance = cls()
        cls.last_instance.return_missing_output = False
        return cls.last_instance

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.return_missing_output:
            return types.SimpleNamespace()
        batch_size, tokens = kwargs["attention_mask"].shape
        return types.SimpleNamespace(
            embeddings=_raw_embeddings(batch_size, tokens, 1024)
        )


class _ArgusProcessor:
    last_instance = None

    def __init__(self) -> None:
        self.tokenizer = _Tokenizer()

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.load_args = (model_id, kwargs)
        cls.last_instance = cls()
        return cls.last_instance

    def process_images(self, images):
        self.images = list(images)
        return {
            "attention_mask": torch.tensor([[1, 1, 0]] * len(images)),
            "input_ids": torch.tensor([[99, 12, 0]] * len(images)),
        }

    def get_image_mask(self, batch):
        return batch["input_ids"].eq(99)

    def process_queries(self, query_texts):
        self.queries = list(query_texts)
        return {
            "attention_mask": torch.tensor([[1, 1, 0]] * len(query_texts)),
            "input_ids": torch.tensor([[30, 31, 0]] * len(query_texts)),
        }


class _NemotronModel(_FrozenFakeModel):
    last_instance = None

    def __init__(self) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(embed_dim=4)
        self.return_missing_output = False

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.load_args = (model_id, kwargs)
        cls.last_instance = cls()
        return cls.last_instance

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.return_missing_output:
            return types.SimpleNamespace()
        batch_size, tokens = kwargs["attention_mask"].shape
        return types.SimpleNamespace(
            last_hidden_state=_raw_embeddings(batch_size, tokens, 4)
        )


class _NemotronProcessor:
    last_instance = None

    def __init__(self) -> None:
        self.tokenizer = _Tokenizer()

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.load_args = (model_id, kwargs)
        cls.last_instance = cls()
        return cls.last_instance

    def process_documents(self, documents):
        self.documents = list(documents)
        return {
            "attention_mask": torch.tensor([[1, 1, 0]] * len(documents)),
            "input_ids": torch.tensor([[99, 42, 0]] * len(documents)),
        }

    def process_queries(self, query_texts):
        self.queries = list(query_texts)
        return {
            "attention_mask": torch.tensor([[1, 0, 1]] * len(query_texts)),
            "input_ids": torch.tensor([[50, 0, 51]] * len(query_texts)),
        }


class _RGBImage:
    def __init__(self) -> None:
        self.converted_to = None

    def convert(self, mode):
        self.converted_to = mode
        return self


def _colpali_modules():
    package = types.ModuleType("colpali_engine")
    models = types.ModuleType("colpali_engine.models")
    models.ColQwen2_5 = _ColModel
    models.ColQwen2_5_Processor = _ColProcessor
    package.models = models
    return {"colpali_engine": package, "colpali_engine.models": models}


def _transformers_module(model_class, processor_class):
    module = types.ModuleType("transformers")
    module.AutoModel = model_class
    module.AutoProcessor = processor_class
    return module


class BackboneAdapterTest(unittest.TestCase):
    def test_colqwen_uses_unnormalized_forward_and_returns_cpu_bf16(self):
        with mock.patch.dict(sys.modules, _colpali_modules()):
            adapter = ColQwen25Adapter(
                model_id="vidore/colqwen2.5-v0.2",
                device="cpu",
                expected_dim=128,
            ).load()
            pages = adapter.encode_pages([object()], "all_valid")
            queries = adapter.encode_queries(["query"])

        self.assertTrue(adapter.model.eval_called)
        self.assertFalse(adapter.model.requires_grad_value)
        self.assertEqual(adapter.processor.tokenizer.pad_token_id, 7)
        self.assertTrue(all(call["normalize"] is False for call in adapter.model.calls))
        self.assertEqual(pages[0].embeddings.shape, (2, 128))
        self.assertEqual(queries[0].shape, (2, 128))
        self.assertEqual(pages[0].embeddings.dtype, torch.bfloat16)
        self.assertEqual(pages[0].embeddings.device.type, "cpu")
        self.assertNotAlmostEqual(
            float(torch.linalg.vector_norm(queries[0][0].float())),
            1.0,
        )

    def test_argus_uses_process_queries_output_embeddings_and_visual_cap(self):
        transformers = _transformers_module(_ArgusModel, _ArgusProcessor)
        image = _RGBImage()
        with mock.patch.dict(sys.modules, {"transformers": transformers}):
            adapter = ArgusAdapter(
                model_id="DataScience-UIBK/Argus-Colqwen3.5-9b-v0-bf16",
                device="cpu",
                expected_dim=1024,
                max_num_visual_tokens=777,
            ).load()
            pages = adapter.encode_pages([image], "all_valid")
            queries = adapter.encode_queries(["query"])

        self.assertEqual(image.converted_to, "RGB")
        self.assertEqual(_ArgusProcessor.load_args[1]["max_num_visual_tokens"], 777)
        self.assertEqual(adapter.processor.queries, ["query"])
        self.assertEqual(pages[0].embeddings.shape, (2, 1024))
        self.assertEqual(pages[0].visual_mask.tolist(), [True, False])
        self.assertEqual(queries[0].shape, (2, 1024))
        self.assertNotAlmostEqual(
            float(torch.linalg.vector_norm(queries[0][0].float())),
            1.0,
        )
        with self.assertRaisesRegex(ValueError, "nonempty string"):
            adapter.encode_queries([None])
        adapter.model.return_missing_output = True
        with self.assertRaisesRegex(AttributeError, "outputs.embeddings"):
            adapter.encode_queries(["query"])

    def test_nemotron_uses_documents_last_hidden_state_and_image_pad(self):
        transformers = _transformers_module(_NemotronModel, _NemotronProcessor)
        image = object()
        with mock.patch.dict(sys.modules, {"transformers": transformers}):
            adapter = NemotronAdapter(
                model_id="nvidia/nemotron-colembed-vl-4b-v2",
                device="cpu",
                expected_dim=4,
            ).load()
            pages = adapter.encode_pages([image], "all_valid")
            queries = adapter.encode_queries(["query"])

        self.assertEqual(
            adapter.processor.documents,
            [{"image": image, "text": ""}],
        )
        self.assertEqual(adapter.image_pad_id, 99)
        self.assertEqual(pages[0].embeddings.shape, (2, 4))
        self.assertEqual(pages[0].visual_mask.tolist(), [True, False])
        self.assertEqual(queries[0].shape, (2, 4))
        self.assertNotAlmostEqual(
            float(torch.linalg.vector_norm(queries[0][0].float())),
            1.0,
        )
        self.assertIn("dtype", _NemotronModel.load_args[1])
        adapter.model.return_missing_output = True
        with self.assertRaisesRegex(AttributeError, "last_hidden_state"):
            adapter.encode_queries(["query"])
        adapter.close()
        self.assertIsNone(adapter.image_pad_id)

    def test_colqwen_missing_optional_dependency_has_install_hint(self):
        with mock.patch.dict(
            sys.modules,
            {"colpali_engine": None, "colpali_engine.models": None},
        ):
            adapter = ColQwen25Adapter(
                model_id="vidore/colqwen2.5-v0.2",
                device="cpu",
                expected_dim=128,
            )
            with self.assertRaisesRegex(ModuleNotFoundError, r"\.\[colqwen\]"):
                adapter.load()


if __name__ == "__main__":
    unittest.main()
