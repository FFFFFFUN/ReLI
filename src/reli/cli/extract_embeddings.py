"""Implementation of the public ``reli extract-embeddings`` command."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from reli.backbones import build_adapter
from reli.data.evaluation_datasets import (
    MiraclVisionEnglishDataset,
    ViDoReBEIRDataset,
)
from reli.data.extraction import (
    extract_evaluation_embeddings,
    extract_training_embeddings,
)
from reli.data.extraction_config import (
    EvaluationDatasetConfig,
    TrainingMixtureConfig,
    load_extraction_config,
)
from reli.data.sampling import build_sampling_plan
from reli.data.training_sources import (
    get_training_source,
    load_training_source,
)


class ExtractionCommandError(RuntimeError):
    """Raised when runtime paths do not satisfy an extraction configuration."""


def _import_datasets() -> tuple[Callable[..., Any], Callable[[str], Any]]:
    try:
        from datasets import load_dataset, load_from_disk
    except (ImportError, ModuleNotFoundError) as error:
        raise ModuleNotFoundError(
            "Embedding extraction requires Hugging Face datasets. Install "
            'the data dependencies with `pip install -e ".[data]"`.'
        ) from error
    return load_dataset, load_from_disk


def _select_split(value: Any, split: str, *, label: str) -> Any:
    if isinstance(value, dict):
        if split not in value:
            raise ExtractionCommandError(
                f"{label} does not contain split {split!r}"
            )
        return value[split]
    return value


def _local_vidore_dataset(
    root: Path,
    config: EvaluationDatasetConfig,
) -> ViDoReBEIRDataset:
    _, load_from_disk = _import_datasets()
    direct_root = Path(root)
    mirrored_root = direct_root / config.id
    dataset_root = (
        direct_root
        if all((direct_root / name).exists() for name in ("corpus", "queries", "qrels"))
        else mirrored_root
    )
    missing = [
        name
        for name in ("corpus", "queries", "qrels")
        if not (dataset_root / name).exists()
    ]
    if missing:
        raise ExtractionCommandError(
            "Local ViDoRe data must contain corpus, queries, and qrels "
            f"directories. Missing: {', '.join(missing)}"
        )
    loaded = {
        name: _select_split(
            load_from_disk(str(dataset_root / name)),
            config.split,
            label=f"local ViDoRe {name}",
        )
        for name in ("corpus", "queries", "qrels")
    }
    return ViDoReBEIRDataset(
        corpus=loaded["corpus"],
        queries=loaded["queries"],
        qrels=loaded["qrels"],
        dataset_id=config.id,
        split=config.split,
        revision=config.revision,
    )


def _evaluation_dataset(
    config: EvaluationDatasetConfig,
    *,
    data_dir: Path | None,
    cache_dir: Path | None,
) -> ViDoReBEIRDataset | MiraclVisionEnglishDataset:
    if config.kind == "miracl_vision":
        if data_dir is None:
            raise ExtractionCommandError(
                "MIRACL-VISION extraction requires --data-dir pointing to "
                "the English Parquet export"
            )
        return MiraclVisionEnglishDataset(
            data_dir,
            dataset_id=config.id,
            split=config.split,
            revision=config.revision,
        )

    if data_dir is not None:
        return _local_vidore_dataset(data_dir, config)
    return ViDoReBEIRDataset.from_huggingface(
        config.id,
        split=config.split,
        revision=config.revision,
        cache_dir=cache_dir,
    )


def _cached_dataset_loaders(
    *,
    cache_dir: Path | None,
) -> tuple[Callable[..., Any], Callable[[str], Any]]:
    load_dataset, load_from_disk = _import_datasets()
    hub_cache: dict[tuple[Any, ...], Any] = {}
    disk_cache: dict[str, Any] = {}

    def cached_hub(dataset_id: str, **kwargs: Any) -> Any:
        normalized = dict(kwargs)
        if cache_dir is not None:
            normalized["cache_dir"] = str(cache_dir)
        key = (
            dataset_id,
            tuple(
                sorted(
                    (name, repr(value))
                    for name, value in normalized.items()
                )
            ),
        )
        if key not in hub_cache:
            hub_cache[key] = load_dataset(dataset_id, **normalized)
        return hub_cache[key]

    def cached_disk(path: str) -> Any:
        normalized = str(Path(path).resolve())
        if normalized not in disk_cache:
            disk_cache[normalized] = load_from_disk(normalized)
        return disk_cache[normalized]

    return cached_hub, cached_disk


def _training_sources(
    config: TrainingMixtureConfig,
    *,
    data_dir: Path | None,
    cache_dir: Path | None,
) -> list[tuple[Any, Any]]:
    load_dataset, load_from_disk = _cached_dataset_loaders(cache_dir=cache_dir)
    prepared: list[tuple[Any, Any]] = []
    for source_name in config.sources:
        source = get_training_source(source_name)
        local_path = None
        if data_dir is not None:
            local_path = Path(data_dir) / source.dataset_id
            if not local_path.exists():
                raise ExtractionCommandError(
                    "Local training data must mirror public dataset IDs. "
                    f"Missing: {local_path}"
                )
        loaded = load_training_source(
            source_name,
            local_path=local_path,
            revision=config.revision_for(source_name, source.dataset_id),
            load_dataset_fn=load_dataset,
            load_from_disk_fn=load_from_disk,
        )
        plan = build_sampling_plan(
            loaded.rows,
            **loaded.sampling_kwargs(),
            seed=config.seed,
            max_queries_per_target_page=config.max_queries_per_target_page,
            invalid_row_policy=config.invalid_row_policy,
        )
        if len(plan.pages) != loaded.identity.page_quota:
            raise ExtractionCommandError(
                f"{source_name} produced {len(plan.pages)} unique pages, "
                f"expected {loaded.identity.page_quota}"
            )
        prepared.append((loaded, plan))
    return prepared


def run_extract_embeddings(args: Any) -> int:
    """Execute an extraction command parsed by :mod:`reli.cli.main`."""

    config = load_extraction_config(Path(args.config))
    output_dir = Path(args.output_dir)
    adapter = build_adapter(
        config.backbone.key,
        model_id=config.backbone.model_id,
        revision=config.backbone.revision,
        device=args.device or "cuda",
        use_fast=config.backbone.use_fast,
        attention_impl=config.backbone.attention_impl,
        max_num_visual_tokens=config.backbone.max_num_visual_tokens,
    )

    data_dir = Path(args.data_dir) if args.data_dir is not None else None
    cache_dir = Path(args.cache_dir) if args.cache_dir is not None else None
    if config.artifact_type == "evaluation":
        if not isinstance(config.dataset, EvaluationDatasetConfig):
            raise RuntimeError("evaluation config parsed with the wrong dataset type")
        dataset = _evaluation_dataset(
            config.dataset,
            data_dir=data_dir,
            cache_dir=cache_dir,
        )
        manifest = extract_evaluation_embeddings(
            dataset,
            adapter,
            output_dir=output_dir,
            options=config.options,
            resume=bool(args.resume),
        )
    else:
        if not isinstance(config.dataset, TrainingMixtureConfig):
            raise RuntimeError("training config parsed with the wrong dataset type")
        sources = _training_sources(
            config.dataset,
            data_dir=data_dir,
            cache_dir=cache_dir,
        )
        manifest = extract_training_embeddings(
            sources,
            adapter,
            output_dir=output_dir,
            options=config.options,
            resume=bool(args.resume),
        )

    print(
        json.dumps(
            {
                "artifact": str(output_dir),
                "schema": manifest.schema,
                "artifact_type": manifest.artifact_type,
                "semantic_config_hash": manifest.semantic_config_hash,
                "counts": dict(manifest.counts),
            },
            sort_keys=True,
        )
    )
    return 0


__all__ = ["ExtractionCommandError", "run_extract_embeddings"]
