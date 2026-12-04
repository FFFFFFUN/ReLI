"""Dataset loading, sampling, and embedding artifacts."""

from .artifacts import (
    EMBEDDING_SCHEMA,
    EmbeddingManifest,
    EmbeddingShardWriter,
    ShardIndexEntry,
    begin_artifact,
    commit_artifact,
    fail_artifact,
)
from .readers import ShardedEmbeddingReader
from .records import PageRecord, QueryRecord, RelevanceJudgment
from .sampling import SamplingPlan, build_sampling_plan, image_fingerprint
from .evaluation_datasets import (
    DatasetIdentity,
    DatasetValidationError,
    MiraclVisionEnglishDataset,
    RetrievalDataset,
    ViDoReBEIRDataset,
)
from .extraction import (
    ExtractionOptions,
    extract_evaluation_embeddings,
    extract_training_embeddings,
)
from .extraction_config import (
    BackboneExtractionConfig,
    EvaluationDatasetConfig,
    ExtractEmbeddingsConfig,
    TrainingMixtureConfig,
    load_extraction_config,
)
from .training_sources import (
    PUBLIC_TRAINING_DATASETS,
    TRAINING_SOURCES,
    LoadedTrainingSource,
    TrainingDatasetIdentity,
    TrainingSourceError,
    TrainingSourceSpec,
    get_training_source,
    load_training_source,
)

__all__ = [
    "EMBEDDING_SCHEMA",
    "EmbeddingManifest",
    "EmbeddingShardWriter",
    "BackboneExtractionConfig",
    "EvaluationDatasetConfig",
    "ExtractEmbeddingsConfig",
    "ExtractionOptions",
    "PageRecord",
    "QueryRecord",
    "RelevanceJudgment",
    "ShardIndexEntry",
    "ShardedEmbeddingReader",
    "SamplingPlan",
    "DatasetIdentity",
    "DatasetValidationError",
    "LoadedTrainingSource",
    "MiraclVisionEnglishDataset",
    "RetrievalDataset",
    "PUBLIC_TRAINING_DATASETS",
    "TRAINING_SOURCES",
    "TrainingDatasetIdentity",
    "TrainingMixtureConfig",
    "TrainingSourceError",
    "TrainingSourceSpec",
    "ViDoReBEIRDataset",
    "begin_artifact",
    "build_sampling_plan",
    "commit_artifact",
    "fail_artifact",
    "extract_evaluation_embeddings",
    "extract_training_embeddings",
    "image_fingerprint",
    "get_training_source",
    "load_extraction_config",
    "load_training_source",
]
