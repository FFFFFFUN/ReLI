from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from reli.sae.checkpoint import load_sae_checkpoint, save_sae_checkpoint
from reli.sae.model import TopKSparseAutoencoder


class SAECheckpointTest(unittest.TestCase):
    def model(self):
        torch.manual_seed(11)
        return TopKSparseAutoencoder(input_dim=3, dict_size=5, top_k=2)

    def test_round_trip_preserves_standard_payload_and_state(self):
        model = self.model()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "nested" / "sae.pt"
            save_sae_checkpoint(
                model,
                path,
                epoch=3,
                global_step=17,
                args={"seed": 42},
                optimizer_state_dict={"state": {}},
                scheduler_state_dict={"last_epoch": 16},
                history={"loss": [2.0, 1.0]},
            )
            payload = load_sae_checkpoint(path)

        self.assertEqual(payload["model_config"], model.model_config())
        self.assertEqual(payload["epoch"], 3)
        self.assertEqual(payload["global_step"], 17)
        self.assertEqual(payload["args"], {"seed": 42})
        self.assertIn("optimizer_state_dict", payload)
        self.assertIn("scheduler_state_dict", payload)
        self.assertEqual(payload["history"], {"loss": [2.0, 1.0]})
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(payload["model_state_dict"][key], value))

    def test_failed_write_keeps_existing_checkpoint_and_cleans_temp(self):
        model = self.model()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "sae.pt"
            path.write_bytes(b"existing")
            with mock.patch(
                "reli.sae.checkpoint.torch.save",
                side_effect=RuntimeError("write failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "write failed"):
                    save_sae_checkpoint(
                        model,
                        path,
                        epoch=0,
                        global_step=0,
                    )
            self.assertEqual(path.read_bytes(), b"existing")
            self.assertEqual(
                [candidate for candidate in root.iterdir() if candidate != path],
                [],
            )

    def test_symlink_destinations_are_rejected(self):
        model = self.model()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "target.pt"
            target.write_bytes(b"unchanged")
            link = root / "link.pt"
            try:
                link.symlink_to(target)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks are unavailable")
            with self.assertRaisesRegex(ValueError, "symlink"):
                save_sae_checkpoint(
                    model,
                    link,
                    epoch=0,
                    global_step=0,
                )
            self.assertEqual(target.read_bytes(), b"unchanged")
            with self.assertRaisesRegex(ValueError, "symlink"):
                load_sae_checkpoint(link)

    def test_loader_rejects_nonstandard_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.pt"
            torch.save({"model_state_dict": {}}, path)
            with self.assertRaisesRegex(ValueError, "missing required fields"):
                load_sae_checkpoint(path)

    def test_loader_uses_safe_weights_only_mode(self):
        model = self.model()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sae.pt"
            save_sae_checkpoint(
                model,
                path,
                epoch=0,
                global_step=0,
            )
            with mock.patch(
                "reli.sae.checkpoint.torch.load",
                wraps=torch.load,
            ) as loader:
                load_sae_checkpoint(path)
        self.assertIs(loader.call_args.kwargs["weights_only"], True)


if __name__ == "__main__":
    unittest.main()
