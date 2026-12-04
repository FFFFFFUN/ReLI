from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from reli.sae.checkpoint import save_sae_checkpoint
from reli.sae.model import TopKSparseAutoencoder
from reli.storage.sae import (
    SAE_SERVING_SCHEMA,
    export_sae_serving_artifact,
    load_sae_serving_artifact,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _model(*, offset: float = 0.0) -> TopKSparseAutoencoder:
    model = TopKSparseAutoencoder(
        input_dim=3,
        dict_size=5,
        top_k=2,
        dead_threshold_steps=17,
    )
    with torch.no_grad():
        model.pre_bias.copy_(
            torch.tensor([0.125, -0.25, 0.5]) + offset
        )
        model.encoder.weight.copy_(
            torch.arange(15, dtype=torch.float32).reshape(5, 3) / 11
            + offset
        )
        model.encoder.bias.copy_(
            torch.linspace(-0.3, 0.4, 5) + offset
        )
        model.decoder.weight.copy_(
            torch.arange(15, dtype=torch.float32).reshape(3, 5) / 7
            + offset
        )
        model.steps_since_fired.copy_(torch.arange(5))
    return model


def _checkpoint(
    path: Path,
    *,
    offset: float = 0.0,
    backbone: str = "argus9b",
) -> TopKSparseAutoencoder:
    model = _model(offset=offset)
    save_sae_checkpoint(
        model,
        path,
        epoch=4,
        global_step=23,
        args={
            "config": {
                "backbone": backbone,
                "training_only": "excluded",
            },
            "seed": 17,
        },
        optimizer_state_dict={"state": {"large": torch.ones(8)}},
        history={"loss": [3.0, 2.0]},
    )
    return model


class SAEServingArtifactTest(unittest.TestCase):
    def test_access_role_is_minimal_and_exact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "sae.pt"
            model = _checkpoint(checkpoint)
            output = root / "access"

            artifact = export_sae_serving_artifact(
                checkpoint,
                output,
                role="access",
            )

            self.assertEqual(artifact.manifest.schema, SAE_SERVING_SCHEMA)
            self.assertEqual(artifact.role, "access")
            self.assertEqual(artifact.backbone_key, "argus9b")
            self.assertEqual(artifact.input_dim, 3)
            self.assertEqual(artifact.dictionary_size, 5)
            self.assertEqual(artifact.checkpoint_sha256, _sha256(checkpoint))
            self.assertTrue(
                torch.equal(artifact.pre_bias, model.pre_bias.detach())
            )
            self.assertTrue(
                torch.equal(
                    artifact.encoder_weight,
                    model.encoder.weight.detach(),
                )
            )
            self.assertTrue(
                torch.equal(
                    artifact.encoder_bias,
                    model.encoder.bias.detach(),
                )
            )
            self.assertEqual(artifact.pre_bias.dtype, torch.float32)
            self.assertTrue(artifact.pre_bias.is_contiguous())
            self.assertTrue(artifact.encoder_weight.is_contiguous())
            self.assertTrue(artifact.encoder_bias.is_contiguous())
            self.assertIsNone(artifact.decoder_atoms)
            self.assertIsNone(artifact.decoder_pre_bias)
            state = torch.load(
                output / "state.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(
                set(state),
                {"pre_bias", "encoder.weight", "encoder.bias"},
            )
            serialized = sum(
                child.stat().st_size for child in output.iterdir()
            )
            self.assertEqual(artifact.serialized_bytes, serialized)
            manifest_text = (output / "manifest.json").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("optimizer", manifest_text)
            self.assertNotIn("history", manifest_text)
            self.assertNotIn(str(root), manifest_text)

    def test_reli_role_adds_fp16_atom_major_decoder(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "sae.pt"
            model = _checkpoint(checkpoint, backbone="nemotron4b")

            artifact = export_sae_serving_artifact(
                checkpoint,
                root / "reli",
                role="reli",
            )

            self.assertEqual(artifact.role, "reli")
            self.assertEqual(artifact.backbone_key, "nemotron4b")
            self.assertIsNotNone(artifact.decoder_atoms)
            self.assertIsNotNone(artifact.decoder_pre_bias)
            self.assertEqual(
                tuple(artifact.decoder_atoms.shape),
                (model.dict_size, model.input_dim),
            )
            self.assertEqual(artifact.decoder_atoms.dtype, torch.float16)
            self.assertEqual(artifact.decoder_pre_bias.dtype, torch.float16)
            self.assertTrue(artifact.decoder_atoms.is_contiguous())
            self.assertTrue(artifact.decoder_pre_bias.is_contiguous())
            self.assertTrue(
                torch.equal(
                    artifact.decoder_atoms,
                    model.decoder.weight.detach().T.to(torch.float16),
                )
            )
            self.assertTrue(
                torch.equal(
                    artifact.decoder_pre_bias,
                    model.pre_bias.detach().to(torch.float16),
                )
            )
            self.assertEqual(
                set(artifact.tensors),
                {
                    "pre_bias",
                    "encoder.weight",
                    "encoder.bias",
                    "decoder_atoms",
                    "decoder_pre_bias",
                },
            )

    def test_export_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "sae.pt"
            _checkpoint(checkpoint)
            first = export_sae_serving_artifact(
                checkpoint,
                root / "first",
                role="reli",
            )
            second = export_sae_serving_artifact(
                checkpoint,
                root / "second",
                role="reli",
            )

            self.assertEqual(
                first.artifact_identity,
                second.artifact_identity,
            )
            for name in {
                "state.pt",
                "manifest.json",
                "status.json",
                "_SUCCESS",
            }:
                self.assertEqual(
                    (first.root / name).read_bytes(),
                    (second.root / name).read_bytes(),
                )

    def test_expected_checkpoint_backbone_and_role_are_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "sae.pt"
            other = root / "other.pt"
            _checkpoint(checkpoint)
            _checkpoint(other, offset=0.25)
            output = root / "artifact"
            artifact = export_sae_serving_artifact(
                checkpoint,
                output,
                role="access",
            )

            with self.assertRaisesRegex(ValueError, "checkpoint does not match"):
                load_sae_serving_artifact(
                    output,
                    expected_checkpoint=other,
                )
            with self.assertRaisesRegex(ValueError, "backbone does not match"):
                load_sae_serving_artifact(
                    output,
                    expected_backbone="nemotron8b",
                )
            with self.assertRaisesRegex(ValueError, "role does not match"):
                load_sae_serving_artifact(
                    output,
                    expected_role="reli",
                )
            with self.assertRaisesRegex(ValueError, "different files"):
                load_sae_serving_artifact(
                    output,
                    expected_checkpoint=checkpoint,
                    expected_checkpoint_sha256="f" * 64,
                )
            self.assertEqual(
                load_sae_serving_artifact(
                    output,
                    expected_checkpoint_sha256=artifact.checkpoint_sha256,
                ).artifact_identity,
                artifact.artifact_identity,
            )

    def test_rejects_incomplete_unknown_and_tampered_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "sae.pt"
            _checkpoint(checkpoint)

            incomplete = root / "incomplete"
            export_sae_serving_artifact(
                checkpoint,
                incomplete,
                role="access",
            )
            (incomplete / "_SUCCESS").unlink()
            with self.assertRaisesRegex(ValueError, "file set is invalid"):
                load_sae_serving_artifact(incomplete)

            unexpected = root / "unexpected"
            export_sae_serving_artifact(
                checkpoint,
                unexpected,
                role="access",
            )
            (unexpected / "notes.txt").write_text("not owned", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unexpected"):
                load_sae_serving_artifact(unexpected)

            unknown_manifest = root / "unknown-manifest"
            export_sae_serving_artifact(
                checkpoint,
                unknown_manifest,
                role="access",
            )
            manifest_path = unknown_manifest / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["training_epoch"] = 4
            manifest_path.write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unknown"):
                load_sae_serving_artifact(unknown_manifest)

            tampered = root / "tampered"
            export_sae_serving_artifact(
                checkpoint,
                tampered,
                role="reli",
            )
            with (tampered / "state.pt").open("ab") as handle:
                handle.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                load_sae_serving_artifact(tampered)

    def test_rejects_unknown_state_tensors_even_with_updated_file_record(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "sae.pt"
            _checkpoint(checkpoint)
            output = root / "artifact"
            export_sae_serving_artifact(
                checkpoint,
                output,
                role="access",
            )
            state_path = output / "state.pt"
            state = torch.load(
                state_path,
                map_location="cpu",
                weights_only=True,
            )
            state["decoder_weight"] = torch.ones(3, 5)
            torch.save(state, state_path)
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"]["state.pt"]["size_bytes"] = (
                state_path.stat().st_size
            )
            manifest["files"]["state.pt"]["sha256"] = _sha256(state_path)
            manifest_path.write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "state.pt tensors"):
                load_sae_serving_artifact(output)

    def test_symlink_roots_payloads_and_checkpoints_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "sae.pt"
            _checkpoint(checkpoint)
            output = root / "artifact"
            export_sae_serving_artifact(
                checkpoint,
                output,
                role="access",
            )
            try:
                root_link = root / "artifact-link"
                root_link.symlink_to(output, target_is_directory=True)
                with self.assertRaisesRegex(ValueError, "symlink"):
                    load_sae_serving_artifact(root_link)

                state = output / "state.pt"
                state_copy = root / "state-copy.pt"
                state.rename(state_copy)
                state.symlink_to(state_copy)
                with self.assertRaisesRegex(ValueError, "symlink"):
                    load_sae_serving_artifact(output)

                checkpoint_link = root / "checkpoint-link.pt"
                checkpoint_link.symlink_to(checkpoint)
                with self.assertRaisesRegex(ValueError, "symlink"):
                    export_sae_serving_artifact(
                        checkpoint_link,
                        root / "other",
                        role="access",
                    )
            except (OSError, NotImplementedError):
                self.skipTest("symlinks are unavailable")

    def test_loader_requires_weights_only_support(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "sae.pt"
            _checkpoint(checkpoint)
            output = root / "artifact"
            export_sae_serving_artifact(
                checkpoint,
                output,
                role="access",
            )

            with mock.patch(
                "reli.storage.sae.torch.load",
                side_effect=TypeError("unexpected keyword"),
            ) as loader:
                with self.assertRaisesRegex(RuntimeError, "weights_only=True"):
                    load_sae_serving_artifact(output)
            self.assertTrue(loader.call_args.kwargs["weights_only"])

    def test_export_requires_canonical_checkpoint_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "sae.pt"
            model = _model()
            save_sae_checkpoint(
                model,
                checkpoint,
                epoch=0,
                global_step=0,
                args={"config": {}},
            )
            with self.assertRaisesRegex(ValueError, "backbone"):
                export_sae_serving_artifact(
                    checkpoint,
                    root / "artifact",
                    role="access",
                )
            self.assertFalse((root / "artifact").exists())


if __name__ == "__main__":
    unittest.main()
