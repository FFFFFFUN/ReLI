from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from reli.evaluation.artifacts import (
    load_evaluation_artifact,
    write_evaluation_artifact,
)
from reli.evaluation.config import (
    EVALUATION_SCHEMA,
    parse_evaluation_config,
)
from reli.evaluation.sampling import build_latency_sample_manifest


def _config():
    return parse_evaluation_config(
        {
            "schema": EVALUATION_SCHEMA,
            "system": "reli",
            "backbone": "nemotron4b",
            "suite": "vidore_v1",
            "datasets": [
                {
                    "name": "docvqa",
                    "artifact_subdir": "vidore_v1/docvqa",
                }
            ],
            "index": {
                "access_budget": 8,
                "recovery_budget": 32,
                "page_feature_budget": 1500,
                "aggregation": {"pooling": "sum_log1p"},
                "bm25": {"k1": 1.5, "b": 0.75},
            },
            "retrieval": {
                "candidate_budget": 100,
                "query_feature_budget": 70,
                "page_batch_size": 32,
                "reconstruction_chunk_tokens": 8192,
                "reconstruction_backend": "triton",
                "rank_limit": 100,
            },
            "latency": {
                "query_limit": 2,
                "warmup_limit": 1,
                "selection_seed": 42,
                "repeat_seeds": [11, 12, 13],
            },
        }
    )


def _sample():
    return build_latency_sample_manifest(
        ("q1", "q2", "q3", "q4"),
        suite="vidore_v1",
        dataset="docvqa",
        query_limit=2,
        warmup_limit=1,
        selection_seed=42,
        repeat_seeds=(11, 12, 13),
    )


def _write(root: Path, **overrides):
    kwargs = {
        "config": _config(),
        "input_identities": {
            "embeddings:docvqa": "1" * 64,
            "index_bundle": "2" * 64,
        },
        "sample_manifests": (_sample(),),
        "per_query": (
            {
                "dataset": "docvqa",
                "query_id": "q1",
                "ndcg_at_5": 1.0,
            },
        ),
        "per_dataset": (
            {
                "dataset": "docvqa",
                "ndcg_at_5": 1.0,
            },
        ),
        "per_repeat": (
            {"repeat": 0, "latency_ms": 12.0},
            {"repeat": 1, "latency_ms": 11.0},
            {"repeat": 2, "latency_ms": 13.0},
        ),
        "aggregate": {
            "ndcg_at_5": 100.0,
            "latency_ms": 12.0,
        },
        "storage": {
            "serialized_bytes": 4096,
        },
    }
    kwargs.update(overrides)
    return write_evaluation_artifact(root, **kwargs)


class EvaluationArtifactTest(unittest.TestCase):
    def test_round_trip_emits_json_and_csv_at_every_level(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "results"
            created = _write(root)
            loaded = load_evaluation_artifact(root)
            self.assertEqual(
                created.manifest["semantic_config_hash"],
                loaded.manifest["semantic_config_hash"],
            )
            self.assertEqual(loaded.config, _config())
            self.assertEqual(loaded.sample_manifests, (_sample(),))
            self.assertEqual(
                loaded.tables["aggregate"][0]["latency_ms"],
                12.0,
            )
            for table in (
                "per_query",
                "per_dataset",
                "per_repeat",
                "aggregate",
                "storage",
            ):
                self.assertTrue((root / f"{table}.json").is_file())
                self.assertTrue((root / f"{table}.csv").is_file())
            serialized = (root / "run_manifest.json").read_text(
                encoding="utf-8"
            )
            self.assertNotIn(str(root), serialized)

    def test_resume_requires_the_same_bound_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = _write(root)
            second = _write(root, resume=True)
            self.assertEqual(first.manifest, second.manifest)
            with self.assertRaisesRegex(
                ValueError,
                "different scientific identity",
            ):
                _write(
                    root,
                    input_identities={
                        "embeddings:docvqa": "9" * 64,
                    },
                    resume=True,
                )

    def test_checksum_and_manifest_tampering_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write(root)
            with (root / "per_query.csv").open("a", encoding="utf-8") as handle:
                handle.write("corrupt")
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                load_evaluation_artifact(root)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write(root)
            path = root / "run_manifest.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["host"] = "private-machine"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unexpected fields"):
                load_evaluation_artifact(root)

    def test_rejects_symlinks_and_unowned_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            root = parent / "results"
            _write(root)
            source = root / "storage.json"
            external = parent / "external.json"
            external.write_bytes(source.read_bytes())
            source.unlink()
            try:
                source.symlink_to(external)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks are unavailable")
            with self.assertRaisesRegex(ValueError, "symlink"):
                load_evaluation_artifact(root)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "notes.txt").write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unowned files"):
                _write(root)

    def test_rejects_absolute_paths_and_inconsistent_table_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "absolute path"):
                _write(
                    Path(temporary),
                    aggregate={"source": "/private/result.csv"},
                )
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "same fields"):
                _write(
                    Path(temporary),
                    per_query=(
                        {"query_id": "q1"},
                        {"query_id": "q2", "latency_ms": 1.0},
                    ),
                )


if __name__ == "__main__":
    unittest.main()
