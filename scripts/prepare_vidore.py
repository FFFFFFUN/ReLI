#!/usr/bin/env python3
"""Extract embeddings and build ReLI indices for a full ViDoRe suite.

For every dataset in the chosen suite, this script writes a single-dataset
extraction profile derived from ``configs/extraction/vidore_<backbone>.yaml``
(only ``dataset.id`` and ``dataset.revision`` change), then runs
``reli extract-embeddings`` and, when ``--checkpoint`` is given,
``reli build-index``. Output paths follow the ``artifact_subdir`` layout used
by the evaluation profiles, so the results can be passed directly to
``reli evaluate``.

Example:

    python scripts/prepare_vidore.py --backbone colqwen25 --suite vidore_v1 \\
        --checkpoint artifacts/checkpoints/colqwen25/sae_final.pt --device cuda:0
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKBONES = ("colqwen25", "argus9b", "nemotron4b", "nemotron8b")

# name -> (Hugging Face dataset ID in BEIR form, pinned revision)
VIDORE_DATASETS: dict[str, dict[str, tuple[str, str]]] = {
    "vidore_v1": {
        "arxivqa_test_subsampled": ("vidore/arxivqa_test_subsampled_beir", "4abc1ddbb7247b6bb1447227923c0b9ebef5dd49"),
        "docvqa_test_subsampled": ("vidore/docvqa_test_subsampled_beir", "b4f7c5806d1f300e239aa21f4bac118768db4d5e"),
        "infovqa_test_subsampled": ("vidore/infovqa_test_subsampled_beir", "d83d5be7ff1ceaa340e6cd5d2d2c4129c707243c"),
        "shiftproject_test": ("vidore/shiftproject_test_beir", "dab283ac41a79c883d3ff01fe37bd82900e05816"),
        "syntheticDocQA_artificial_intelligence_test": ("vidore/syntheticDocQA_artificial_intelligence_test_beir", "ab559444f12dc0fb394f0bf77fd9629d5f35122b"),
        "syntheticDocQA_energy_test": ("vidore/syntheticDocQA_energy_test_beir", "54349018df04bd27b72d0cff1970ff9d46aca200"),
        "syntheticDocQA_government_reports_test": ("vidore/syntheticDocQA_government_reports_test_beir", "85d2c3e3425e97e169278b3943259a827f139c11"),
        "syntheticDocQA_healthcare_industry_test": ("vidore/syntheticDocQA_healthcare_industry_test_beir", "e787e3b7684f05400af9b50e5fb9ac89c70291a5"),
        "tabfquad_test_subsampled": ("vidore/tabfquad_test_subsampled_beir", "c5877d59099ff47b7f57e5d0dc6ad61b583daa39"),
        "tatdqa_test": ("vidore/tatdqa_test_beir", "c5929466ea37cdbf1774c86ba771fa58189ae5cc"),
    },
    "vidore_v2": {
        "biomedical_lectures_v2": ("vidore/biomedical_lectures_v2", "c4754665734e38742b191f0c28d504e8558d0462"),
        "economics_reports_v2": ("vidore/economics_reports_v2", "76fe40166ba07b1bf50457f5c6057cacdd045f10"),
        "esg_reports_human_labeled_v2": ("vidore/esg_reports_human_labeled_v2", "5a338c329bf1608ac46ac2808060d44bcd92d521"),
        "esg_reports_v2": ("vidore/esg_reports_v2", "87538b12b20b67a2b4326638921301f87f0cbaf0"),
    },
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--suite", choices=sorted(VIDORE_DATASETS), required=True)
    parser.add_argument("--datasets", nargs="+", metavar="NAME", help="Subset of dataset names (default: the whole suite).")
    parser.add_argument("--checkpoint", type=Path, help="Trained SAE checkpoint; when given, indices are built after extraction.")
    parser.add_argument("--embedding-root", type=Path, default=Path("artifacts/evaluation_embeddings"))
    parser.add_argument("--index-root", type=Path, default=Path("artifacts/indices"))
    parser.add_argument("--device", help="Device passed to both commands, e.g. cuda:0.")
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face cache directory for extraction.")
    parser.add_argument("--resume", action="store_true", help="Resume compatible interrupted artifacts.")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without running them.")
    return parser.parse_args(argv)


def run(command: list[str], dry_run: bool) -> None:
    print("+ " + shlex.join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    registry = VIDORE_DATASETS[args.suite]
    names = args.datasets or list(registry)
    unknown = sorted(set(names) - set(registry))
    if unknown:
        raise SystemExit(f"Unknown {args.suite} datasets: {', '.join(unknown)}")

    template_path = REPO_ROOT / "configs" / "extraction" / f"vidore_{args.backbone}.yaml"
    template = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    index_config = REPO_ROOT / "configs" / "indexing" / f"{args.backbone}.yaml"
    executable = shutil.which("reli")
    if executable is None:
        raise SystemExit("The `reli` command was not found; install the package with `pip install -e .`.")
    reli = [executable]
    common = (["--device", args.device] if args.device else []) + (["--resume"] if args.resume else [])

    with tempfile.TemporaryDirectory(prefix="reli-vidore-") as tmp:
        for name in names:
            dataset_id, revision = registry[name]
            profile = dict(template)
            profile["dataset"] = {**template["dataset"], "id": dataset_id, "revision": revision}
            config_path = Path(tmp) / f"{args.backbone}_{name}.yaml"
            config_path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")

            subdir = Path(args.suite) / name
            embedding_dir = args.embedding_root / subdir
            extract = [*reli, "extract-embeddings", "--config", str(config_path), "--output-dir", str(embedding_dir), *common]
            if args.cache_dir:
                extract += ["--cache-dir", str(args.cache_dir)]
            run(extract, args.dry_run)

            if args.checkpoint:
                run(
                    [*reli, "build-index", "--config", str(index_config), "--embedding-dir", str(embedding_dir),
                     "--checkpoint", str(args.checkpoint), "--output-dir", str(args.index_root / subdir), *common],
                    args.dry_run,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
