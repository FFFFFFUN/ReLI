import importlib.util
import tempfile
import unittest
from pathlib import Path

import yaml

from reli.data.extraction_config import load_extraction_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "prepare_vidore", REPO_ROOT / "scripts" / "prepare_vidore.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PrepareVidoreScriptTest(unittest.TestCase):
    def setUp(self):
        self.script = _load_script()

    def test_registry_matches_evaluation_profiles(self):
        for suite, registry in self.script.VIDORE_DATASETS.items():
            profiles = sorted((REPO_ROOT / "configs" / "evaluation").glob(f"{suite}_*.yaml"))
            self.assertTrue(profiles)
            for profile in profiles:
                datasets = yaml.safe_load(profile.read_text())["datasets"]
                self.assertEqual(sorted(d["name"] for d in datasets), sorted(registry))
                for dataset in datasets:
                    self.assertEqual(dataset["artifact_subdir"], f"{suite}/{dataset['name']}")

    def test_generated_profiles_are_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            for backbone in self.script.BACKBONES:
                template_path = REPO_ROOT / "configs" / "extraction" / f"vidore_{backbone}.yaml"
                template = yaml.safe_load(template_path.read_text())
                for registry in self.script.VIDORE_DATASETS.values():
                    for name, (dataset_id, revision) in registry.items():
                        profile = dict(template)
                        profile["dataset"] = {**template["dataset"], "id": dataset_id, "revision": revision}
                        path = Path(tmp) / f"{backbone}_{name}.yaml"
                        path.write_text(yaml.safe_dump(profile, sort_keys=False))
                        config = load_extraction_config(path)
                        self.assertEqual(config.dataset.id, dataset_id)
                        self.assertEqual(config.dataset.revision, revision)

    def test_rejects_unknown_dataset(self):
        with self.assertRaises(SystemExit):
            self.script.main(["--backbone", "colqwen25", "--suite", "vidore_v1", "--datasets", "missing", "--dry-run"])


if __name__ == "__main__":
    unittest.main()
