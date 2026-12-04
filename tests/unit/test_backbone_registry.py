from __future__ import annotations

import types
import unittest
from unittest import mock

from reli.backbones.base import FrozenVDRAdapter
from reli.backbones import registry


class _RegistryAdapter(FrozenVDRAdapter):
    def load(self):
        return self._finalize_load(
            model=object(),
            processor=object(),
            embed_dim=self.expected_dim,
        )

    def _encode_pages(self, images, page_token_mode):
        raise NotImplementedError

    def _encode_queries(self, query_texts):
        raise NotImplementedError


class BackboneRegistryTest(unittest.TestCase):
    def test_registry_contains_only_paper_backbones(self) -> None:
        self.assertEqual(
            registry.list_backbones(),
            ("colqwen25", "argus9b", "nemotron4b", "nemotron8b"),
        )
        self.assertEqual(
            {
                key: registry.BACKBONES[key].expected_dim
                for key in registry.list_backbones()
            },
            {
                "colqwen25": 128,
                "argus9b": 1024,
                "nemotron4b": 2560,
                "nemotron8b": 4096,
            },
        )

    def test_model_ids_and_local_basenames_resolve(self) -> None:
        for key, spec in registry.BACKBONES.items():
            self.assertEqual(registry.infer_backbone_key(spec.model_id), key)
            self.assertEqual(
                registry.infer_backbone_key(f"/models/{spec.model_id.rsplit('/', 1)[-1]}"),
                key,
            )

    def test_unknown_model_never_defaults_to_nemotron(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown backbone"):
            registry.infer_backbone_key("/models/unregistered-local-checkpoint")

    def test_adapter_module_is_imported_only_when_requested(self) -> None:
        fake_module = types.SimpleNamespace(ColQwen25Adapter=_RegistryAdapter)
        with mock.patch.object(
            registry.importlib, "import_module", return_value=fake_module
        ) as import_module:
            spec = registry.get_backbone_spec("colqwen25")
            import_module.assert_not_called()
            adapter = registry.build_adapter(
                "colqwen25", device="cpu", load=False
            )
            import_module.assert_called_once_with(spec.module)
            self.assertIsInstance(adapter, _RegistryAdapter)
            self.assertFalse(adapter.is_loaded)
            self.assertEqual(adapter.model_id, spec.model_id)
            self.assertEqual(adapter.expected_dim, 128)


if __name__ == "__main__":
    unittest.main()
