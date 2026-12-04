"""Strict scientific configurations for evidence construction and SAE training."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from reli.backbones import get_backbone_spec
from reli.config import ConfigError, load_yaml, positive_int, strict_mapping

from .evidence import EvidenceConfig


BUILD_EVIDENCE_SCHEMA = "reli.build-evidence.v1"
TRAIN_SCHEMA = "reli.train.v1"


@dataclass(frozen=True, slots=True)
class BuildEvidenceConfig:
    schema: str
    evidence: EvidenceConfig


@dataclass(frozen=True, slots=True)
class SAETrainingConfig:
    input_dim: int
    dictionary_size: int
    maximum_recovery_budget: int
    dead_threshold_steps: int


@dataclass(frozen=True, slots=True)
class BoundaryAdaptationConfig:
    start_budget: int
    end_budget: int
    anneal_fraction: float
    schedule: str
    companion_multiplier: float
    companion_weight: float


@dataclass(frozen=True, slots=True)
class FixedReconstructionConfig:
    budgets: tuple[int, ...]
    weights: tuple[float, ...]
    coefficient: float


@dataclass(frozen=True, slots=True)
class EvidenceTrainingConfig:
    current_coefficient: float
    fixed_coefficient: float
    sampling_fraction: float
    sampling_threshold: float


@dataclass(frozen=True, slots=True)
class OptimizationConfig:
    optimizer: str
    learning_rate: float
    betas: tuple[float, float]
    weight_decay: float
    batch_size: int
    epochs: int
    warmup_steps: int
    gradient_clip_norm: float
    auxiliary_loss_coefficient: float
    seed: int


@dataclass(frozen=True, slots=True)
class TrainConfig:
    schema: str
    backbone: str
    selected_recovery_budget: int
    sae: SAETrainingConfig
    boundary_adaptation: BoundaryAdaptationConfig
    fixed_reconstruction: FixedReconstructionConfig
    evidence_guided_reconstruction: EvidenceTrainingConfig
    optimization: OptimizationConfig


def load_build_evidence_config(path: Path) -> BuildEvidenceConfig:
    """Load a strict build-evidence configuration."""

    payload = strict_mapping(
        load_yaml(path),
        required={"schema", "evidence"},
        context="build-evidence configuration",
    )
    if payload["schema"] != BUILD_EVIDENCE_SCHEMA:
        raise ConfigError(f"schema must be {BUILD_EVIDENCE_SCHEMA}")

    # EvidenceConfig owns these defaults. The public parser only validates
    # overrides, avoiding a second copy of the scientific configuration.
    defaults = EvidenceConfig().to_dict()
    overrides = strict_mapping(
        payload["evidence"],
        required=set(),
        optional=set(defaults),
        context="evidence",
    )
    resolved = {**defaults, **overrides}
    _validate_evidence_types(resolved)
    try:
        evidence = EvidenceConfig(**resolved)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"invalid evidence configuration: {error}") from error
    return BuildEvidenceConfig(
        schema=BUILD_EVIDENCE_SCHEMA,
        evidence=evidence,
    )


def load_train_config(path: Path) -> TrainConfig:
    """Load and cross-check a strict SAE training configuration."""

    payload = strict_mapping(
        load_yaml(path),
        required={
            "schema",
            "backbone",
            "selected_recovery_budget",
            "sae",
            "boundary_adaptation",
            "fixed_reconstruction",
            "evidence_guided_reconstruction",
            "optimization",
        },
        context="train configuration",
    )
    if payload["schema"] != TRAIN_SCHEMA:
        raise ConfigError(f"schema must be {TRAIN_SCHEMA}")

    backbone = payload["backbone"]
    if not isinstance(backbone, str) or not backbone:
        raise ConfigError("backbone must be a registered backbone key")
    try:
        spec = get_backbone_spec(backbone)
    except (KeyError, ValueError) as error:
        raise ConfigError(f"backbone is not registered: {backbone!r}") from error

    sae = _parse_sae(payload["sae"], input_dim=spec.expected_dim)
    boundary = _parse_boundary_adaptation(payload["boundary_adaptation"])
    fixed = _parse_fixed_reconstruction(payload["fixed_reconstruction"])
    evidence = _parse_evidence_training(
        payload["evidence_guided_reconstruction"]
    )
    optimization = _parse_optimization(payload["optimization"])
    selected_recovery_budget = positive_int(
        payload["selected_recovery_budget"],
        field="selected_recovery_budget",
    )

    if boundary.start_budget != sae.maximum_recovery_budget:
        raise ConfigError(
            "boundary_adaptation.start_budget must equal "
            "sae.maximum_recovery_budget"
        )
    if boundary.end_budget > boundary.start_budget:
        raise ConfigError(
            "boundary_adaptation.end_budget cannot exceed start_budget"
        )
    if max(fixed.budgets) > sae.maximum_recovery_budget:
        raise ConfigError(
            "fixed_reconstruction.budgets cannot exceed "
            "sae.maximum_recovery_budget"
        )
    if selected_recovery_budget not in fixed.budgets:
        raise ConfigError(
            "selected_recovery_budget must appear in "
            "fixed_reconstruction.budgets"
        )

    return TrainConfig(
        schema=TRAIN_SCHEMA,
        backbone=spec.key,
        selected_recovery_budget=selected_recovery_budget,
        sae=sae,
        boundary_adaptation=boundary,
        fixed_reconstruction=fixed,
        evidence_guided_reconstruction=evidence,
        optimization=optimization,
    )


def _parse_sae(payload: Any, *, input_dim: int) -> SAETrainingConfig:
    values = strict_mapping(
        payload,
        required={
            "dictionary_size",
            "maximum_recovery_budget",
            "dead_threshold_steps",
        },
        context="sae",
    )
    dictionary_size = positive_int(
        values["dictionary_size"],
        field="sae.dictionary_size",
    )
    maximum_budget = positive_int(
        values["maximum_recovery_budget"],
        field="sae.maximum_recovery_budget",
    )
    if maximum_budget > dictionary_size:
        raise ConfigError(
            "sae.maximum_recovery_budget cannot exceed sae.dictionary_size"
        )
    return SAETrainingConfig(
        input_dim=input_dim,
        dictionary_size=dictionary_size,
        maximum_recovery_budget=maximum_budget,
        dead_threshold_steps=positive_int(
            values["dead_threshold_steps"],
            field="sae.dead_threshold_steps",
        ),
    )


def _parse_boundary_adaptation(payload: Any) -> BoundaryAdaptationConfig:
    values = strict_mapping(
        payload,
        required={
            "start_budget",
            "end_budget",
            "anneal_fraction",
            "schedule",
            "companion_multiplier",
            "companion_weight",
        },
        context="boundary_adaptation",
    )
    schedule = values["schedule"]
    if schedule != "linear":
        raise ConfigError("boundary_adaptation.schedule must be linear")
    companion_multiplier = _number(
        values["companion_multiplier"],
        field="boundary_adaptation.companion_multiplier",
    )
    if companion_multiplier < 1.0:
        raise ConfigError(
            "boundary_adaptation.companion_multiplier must be at least 1"
        )
    return BoundaryAdaptationConfig(
        start_budget=positive_int(
            values["start_budget"],
            field="boundary_adaptation.start_budget",
        ),
        end_budget=positive_int(
            values["end_budget"],
            field="boundary_adaptation.end_budget",
        ),
        anneal_fraction=_float_in_range(
            values["anneal_fraction"],
            field="boundary_adaptation.anneal_fraction",
            lower=0.0,
            upper=1.0,
            lower_inclusive=False,
        ),
        schedule=schedule,
        companion_multiplier=companion_multiplier,
        companion_weight=_nonnegative_number(
            values["companion_weight"],
            field="boundary_adaptation.companion_weight",
        ),
    )


def _parse_fixed_reconstruction(payload: Any) -> FixedReconstructionConfig:
    values = strict_mapping(
        payload,
        required={"budgets", "weights", "coefficient"},
        context="fixed_reconstruction",
    )
    raw_budgets = values["budgets"]
    raw_weights = values["weights"]
    if not isinstance(raw_budgets, list) or not raw_budgets:
        raise ConfigError(
            "fixed_reconstruction.budgets must be a nonempty list"
        )
    budgets = tuple(
        positive_int(value, field="fixed_reconstruction.budgets")
        for value in raw_budgets
    )
    if tuple(sorted(set(budgets))) != budgets:
        raise ConfigError(
            "fixed_reconstruction.budgets must be unique and increasing"
        )
    if not isinstance(raw_weights, list) or len(raw_weights) != len(budgets):
        raise ConfigError(
            "fixed_reconstruction.weights must match the budgets"
        )
    weights = tuple(
        _nonnegative_number(value, field="fixed_reconstruction.weights")
        for value in raw_weights
    )
    return FixedReconstructionConfig(
        budgets=budgets,
        weights=weights,
        coefficient=_nonnegative_number(
            values["coefficient"],
            field="fixed_reconstruction.coefficient",
        ),
    )


def _parse_evidence_training(payload: Any) -> EvidenceTrainingConfig:
    values = strict_mapping(
        payload,
        required={
            "current_coefficient",
            "fixed_coefficient",
            "sampling_fraction",
            "sampling_threshold",
        },
        context="evidence_guided_reconstruction",
    )
    return EvidenceTrainingConfig(
        current_coefficient=_nonnegative_number(
            values["current_coefficient"],
            field="evidence_guided_reconstruction.current_coefficient",
        ),
        fixed_coefficient=_nonnegative_number(
            values["fixed_coefficient"],
            field="evidence_guided_reconstruction.fixed_coefficient",
        ),
        sampling_fraction=_float_in_range(
            values["sampling_fraction"],
            field="evidence_guided_reconstruction.sampling_fraction",
            lower=0.0,
            upper=1.0,
        ),
        sampling_threshold=_nonnegative_number(
            values["sampling_threshold"],
            field="evidence_guided_reconstruction.sampling_threshold",
        ),
    )


def _parse_optimization(payload: Any) -> OptimizationConfig:
    values = strict_mapping(
        payload,
        required={
            "optimizer",
            "learning_rate",
            "betas",
            "weight_decay",
            "batch_size",
            "epochs",
            "warmup_steps",
            "gradient_clip_norm",
            "auxiliary_loss_coefficient",
            "seed",
        },
        context="optimization",
    )
    if values["optimizer"] != "adamw":
        raise ConfigError("optimization.optimizer must be adamw")
    raw_betas = values["betas"]
    if not isinstance(raw_betas, list) or len(raw_betas) != 2:
        raise ConfigError("optimization.betas must contain exactly two values")
    parsed_betas = tuple(
        _float_in_range(
            value,
            field="optimization.betas",
            lower=0.0,
            upper=1.0,
            upper_inclusive=False,
        )
        for value in raw_betas
    )
    seed = values["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ConfigError("optimization.seed must be an integer")
    return OptimizationConfig(
        optimizer="adamw",
        learning_rate=_positive_number(
            values["learning_rate"],
            field="optimization.learning_rate",
        ),
        betas=(parsed_betas[0], parsed_betas[1]),
        weight_decay=_nonnegative_number(
            values["weight_decay"],
            field="optimization.weight_decay",
        ),
        batch_size=positive_int(
            values["batch_size"],
            field="optimization.batch_size",
        ),
        epochs=positive_int(
            values["epochs"],
            field="optimization.epochs",
        ),
        warmup_steps=_nonnegative_int(
            values["warmup_steps"],
            field="optimization.warmup_steps",
        ),
        gradient_clip_norm=_positive_number(
            values["gradient_clip_norm"],
            field="optimization.gradient_clip_norm",
        ),
        auxiliary_loss_coefficient=_nonnegative_number(
            values["auxiliary_loss_coefficient"],
            field="optimization.auxiliary_loss_coefficient",
        ),
        seed=seed,
    )


def _validate_evidence_types(values: Mapping[str, Any]) -> None:
    for field in {
        "method",
        "score_normalization",
        "within_pair_reduction",
        "pair_score_normalization",
        "output_dtype",
    }:
        if not isinstance(values[field], str):
            raise ConfigError(f"evidence.{field} must be a string")
    if not isinstance(values["normalize_embeddings"], bool):
        raise ConfigError("evidence.normalize_embeddings must be boolean")
    if not isinstance(values["seed"], int) or isinstance(values["seed"], bool):
        raise ConfigError("evidence.seed must be an integer")
    max_pairs = values["max_pairs_per_source"]
    if max_pairs is not None:
        positive_int(max_pairs, field="evidence.max_pairs_per_source")
    positive_int(
        values["document_max_tokens"],
        field="evidence.document_max_tokens",
    )
    for field in {
        "score_floor",
        "beta",
        "max_weight",
        "argmax_weight",
        "document_max_weight",
        "document_max_fraction",
        "document_max_temperature",
    }:
        _number(values[field], field=f"evidence.{field}")


def _number(value: Any, *, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{field} must be finite")
    return result


def _positive_number(value: Any, *, field: str) -> float:
    result = _number(value, field=field)
    if result <= 0.0:
        raise ConfigError(f"{field} must be positive")
    return result


def _nonnegative_number(value: Any, *, field: str) -> float:
    result = _number(value, field=field)
    if result < 0.0:
        raise ConfigError(f"{field} must be nonnegative")
    return result


def _nonnegative_int(value: Any, *, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ConfigError(f"{field} must be a nonnegative integer")
    return value


def _float_in_range(
    value: Any,
    *,
    field: str,
    lower: float,
    upper: float,
    lower_inclusive: bool = True,
    upper_inclusive: bool = True,
) -> float:
    result = _number(value, field=field)
    lower_valid = result >= lower if lower_inclusive else result > lower
    upper_valid = result <= upper if upper_inclusive else result < upper
    if not lower_valid or not upper_valid:
        left = "[" if lower_inclusive else "("
        right = "]" if upper_inclusive else ")"
        raise ConfigError(f"{field} must be in {left}{lower}, {upper}{right}")
    return result


__all__ = [
    "BUILD_EVIDENCE_SCHEMA",
    "TRAIN_SCHEMA",
    "BoundaryAdaptationConfig",
    "BuildEvidenceConfig",
    "EvidenceTrainingConfig",
    "FixedReconstructionConfig",
    "OptimizationConfig",
    "SAETrainingConfig",
    "TrainConfig",
    "load_build_evidence_config",
    "load_train_config",
]
