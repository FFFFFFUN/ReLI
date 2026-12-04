"""Recovery-oriented SAE training, evidence, and public configurations."""

from .config import (
    BUILD_EVIDENCE_SCHEMA,
    TRAIN_SCHEMA,
    BoundaryAdaptationConfig,
    BuildEvidenceConfig,
    EvidenceTrainingConfig,
    FixedReconstructionConfig,
    OptimizationConfig,
    SAETrainingConfig,
    TrainConfig,
    load_build_evidence_config,
    load_train_config,
)
from .data import TrainingBatch, TrainingTokenStream, estimate_pre_bias
from .evidence import (
    EVIDENCE_SCHEMA,
    EvidenceConfig,
    EvidenceManifest,
    EvidenceReader,
    build_evidence_artifact,
)
from .losses import (
    EvidenceGuidedReconstructionLoss,
    build_act_from_topk,
    dead_latent_aux_loss,
    reconstruction_loss,
    weighted_reconstruction_loss,
)
from .objective import ObjectiveOutput, recovery_objective
from .sampling import (
    SAMPLING_SCHEMA,
    DeterministicSamplingPlan,
    EvidenceAwareShardSampler,
    EvidenceSamplingConfig,
    TrainingShard,
    build_deterministic_sampling_plan,
)
from .schedules import BoundaryAdaptiveSchedule
from .trainer import TRAINING_RUN_SCHEMA, TrainingResult, train_sae

__all__ = [
    "BUILD_EVIDENCE_SCHEMA",
    "EVIDENCE_SCHEMA",
    "SAMPLING_SCHEMA",
    "TRAINING_RUN_SCHEMA",
    "TRAIN_SCHEMA",
    "BoundaryAdaptationConfig",
    "BoundaryAdaptiveSchedule",
    "BuildEvidenceConfig",
    "DeterministicSamplingPlan",
    "EvidenceAwareShardSampler",
    "EvidenceConfig",
    "EvidenceGuidedReconstructionLoss",
    "EvidenceManifest",
    "EvidenceReader",
    "EvidenceSamplingConfig",
    "EvidenceTrainingConfig",
    "FixedReconstructionConfig",
    "ObjectiveOutput",
    "OptimizationConfig",
    "SAETrainingConfig",
    "TrainConfig",
    "TrainingBatch",
    "TrainingResult",
    "TrainingShard",
    "TrainingTokenStream",
    "build_act_from_topk",
    "build_deterministic_sampling_plan",
    "build_evidence_artifact",
    "dead_latent_aux_loss",
    "estimate_pre_bias",
    "load_build_evidence_config",
    "load_train_config",
    "reconstruction_loss",
    "recovery_objective",
    "train_sae",
    "weighted_reconstruction_loss",
]
