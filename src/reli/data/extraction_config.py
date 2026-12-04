"""Strict configuration schema for ``reli extract-embeddings``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from reli.backbones import get_backbone_spec
from reli.config import (
    ConfigError,
    load_yaml,
    nonempty_string,
    positive_int,
    strict_mapping,
)

from .extraction import ExtractionOptions
from .training_sources import get_training_source


@dataclass(frozen=True, slots=True)
class BackboneExtractionConfig:
    key: str
    model_id: str
    revision: str
    page_token_mode: str
    use_fast: bool
    attention_impl: str
    max_num_visual_tokens: int


@dataclass(frozen=True, slots=True)
class EvaluationDatasetConfig:
    kind: str
    id: str
    split: str
    revision: str


@dataclass(frozen=True, slots=True)
class TrainingMixtureConfig:
    kind: str
    sources: tuple[str, ...]
    revisions: Mapping[str, str]
    seed: int
    max_queries_per_target_page: int
    invalid_row_policy: str

    def revision_for(self, source_name: str, dataset_id: str) -> str | None:
        return self.revisions.get(source_name) or self.revisions.get(dataset_id)


@dataclass(frozen=True)
class ExtractEmbeddingsConfig:
    schema: str
    artifact_type: str
    dataset: EvaluationDatasetConfig | TrainingMixtureConfig
    backbone: BackboneExtractionConfig
    options: ExtractionOptions


def _parse_backbone(payload: Any) -> BackboneExtractionConfig:
    values = strict_mapping(
        payload,
        required={"key", "revision", "page_token_mode"},
        optional={
            "model_id",
            "use_fast",
            "attention_impl",
            "max_num_visual_tokens",
        },
        context="backbone",
    )
    key = nonempty_string(values["key"], field="backbone.key")
    try:
        spec = get_backbone_spec(key)
    except (KeyError, ValueError) as error:
        raise ConfigError(f"backbone.key is not registered: {key!r}") from error
    model_id = nonempty_string(
        values.get("model_id", spec.model_id),
        field="backbone.model_id",
    )
    revision = nonempty_string(
        values["revision"],
        field="backbone.revision",
    )
    page_token_mode = values["page_token_mode"]
    if page_token_mode not in {"all_valid", "visual_only"}:
        raise ConfigError(
            "backbone.page_token_mode must be all_valid or visual_only"
        )
    use_fast = values.get("use_fast", True)
    if not isinstance(use_fast, bool):
        raise ConfigError("backbone.use_fast must be boolean")
    attention_impl = values.get("attention_impl", "flash_attention_2")
    if attention_impl not in {"flash_attention_2", "sdpa", "eager"}:
        raise ConfigError(
            "backbone.attention_impl must be flash_attention_2, sdpa, or eager"
        )
    max_visual = positive_int(
        values.get("max_num_visual_tokens", 1280),
        field="backbone.max_num_visual_tokens",
    )
    return BackboneExtractionConfig(
        key=spec.key,
        model_id=model_id,
        revision=revision,
        page_token_mode=page_token_mode,
        use_fast=use_fast,
        attention_impl=attention_impl,
        max_num_visual_tokens=max_visual,
    )


def _parse_evaluation_dataset(payload: Mapping[str, Any]) -> EvaluationDatasetConfig:
    values = strict_mapping(
        payload,
        required={"kind", "id", "split", "revision"},
        context="dataset",
    )
    kind = values["kind"]
    if kind not in {"vidore", "miracl_vision"}:
        raise ConfigError("evaluation dataset.kind must be vidore or miracl_vision")
    split = nonempty_string(values["split"], field="dataset.split")
    if kind == "miracl_vision" and split not in {"en", "english"}:
        raise ConfigError("MIRACL-VISION extraction supports only the English split")
    return EvaluationDatasetConfig(
        kind=kind,
        id=nonempty_string(values["id"], field="dataset.id"),
        split=split,
        revision=nonempty_string(values["revision"], field="dataset.revision"),
    )


def _parse_training_dataset(payload: Mapping[str, Any]) -> TrainingMixtureConfig:
    values = strict_mapping(
        payload,
        required={"kind", "sources", "seed"},
        optional={
            "revisions",
            "max_queries_per_target_page",
            "invalid_row_policy",
        },
        context="dataset",
    )
    if values["kind"] != "training":
        raise ConfigError("training artifacts require dataset.kind=training")
    raw_sources = values["sources"]
    if (
        not isinstance(raw_sources, list)
        or not raw_sources
        or any(not isinstance(name, str) or not name for name in raw_sources)
    ):
        raise ConfigError("dataset.sources must be a nonempty list of names")
    if len(set(raw_sources)) != len(raw_sources):
        raise ConfigError("dataset.sources contains duplicate names")
    selected_specs = []
    for name in raw_sources:
        try:
            selected_specs.append(get_training_source(name))
        except KeyError as error:
            raise ConfigError(
                f"dataset.sources contains an unknown source: {name!r}"
            ) from error
    revisions = values.get("revisions", {})
    if not isinstance(revisions, Mapping) or any(
        not isinstance(key, str)
        or not key
        or not isinstance(value, str)
        or not value
        for key, value in revisions.items()
    ):
        raise ConfigError("dataset.revisions must map names to revisions")
    allowed_revision_keys = set(raw_sources) | {
        source.dataset_id for source in selected_specs
    }
    unknown_revision_keys = set(revisions) - allowed_revision_keys
    if unknown_revision_keys:
        raise ConfigError(
            "dataset.revisions contains keys unrelated to the selected "
            f"sources: {sorted(unknown_revision_keys)}"
        )
    seed = values["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ConfigError("dataset.seed must be an integer")
    factor = positive_int(
        values.get("max_queries_per_target_page", 3),
        field="dataset.max_queries_per_target_page",
    )
    policy = values.get("invalid_row_policy", "skip")
    if policy not in {"skip", "error"}:
        raise ConfigError("dataset.invalid_row_policy must be skip or error")
    return TrainingMixtureConfig(
        kind="training",
        sources=tuple(raw_sources),
        revisions=dict(revisions),
        seed=seed,
        max_queries_per_target_page=factor,
        invalid_row_policy=policy,
    )


def load_extraction_config(path: Path) -> ExtractEmbeddingsConfig:
    payload = strict_mapping(
        load_yaml(path),
        required={
            "schema",
            "artifact_type",
            "dataset",
            "backbone",
            "extraction",
        },
        context="configuration",
    )
    if payload["schema"] != "reli.extract.v1":
        raise ConfigError("schema must be reli.extract.v1")
    artifact_type = payload["artifact_type"]
    if artifact_type not in {"training", "evaluation"}:
        raise ConfigError("artifact_type must be training or evaluation")
    raw_dataset = payload["dataset"]
    if not isinstance(raw_dataset, Mapping):
        raise ConfigError("dataset must be a mapping")
    if artifact_type == "training":
        if raw_dataset.get("kind") != "training":
            raise ConfigError(
                "artifact_type=training requires dataset.kind=training"
            )
        dataset = _parse_training_dataset(raw_dataset)
    else:
        dataset = _parse_evaluation_dataset(raw_dataset)

    extraction = strict_mapping(
        payload["extraction"],
        required={
            "page_batch_size",
            "query_batch_size",
            "tokens_per_shard",
        },
        context="extraction",
    )
    backbone = _parse_backbone(payload["backbone"])
    options = ExtractionOptions(
        page_batch_size=positive_int(
            extraction["page_batch_size"],
            field="extraction.page_batch_size",
        ),
        query_batch_size=positive_int(
            extraction["query_batch_size"],
            field="extraction.query_batch_size",
        ),
        tokens_per_shard=positive_int(
            extraction["tokens_per_shard"],
            field="extraction.tokens_per_shard",
        ),
        page_token_mode=backbone.page_token_mode,
    )
    return ExtractEmbeddingsConfig(
        schema="reli.extract.v1",
        artifact_type=artifact_type,
        dataset=dataset,
        backbone=backbone,
        options=options,
    )


__all__ = [
    "BackboneExtractionConfig",
    "EvaluationDatasetConfig",
    "ExtractEmbeddingsConfig",
    "TrainingMixtureConfig",
    "load_extraction_config",
]
