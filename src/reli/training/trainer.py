"""Unified trainer for recovery-oriented ReLI sparse autoencoders."""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from reli.data.artifacts import atomic_json_dump, canonical_sha256
from reli.sae import (
    TopKSparseAutoencoder,
    load_sae_checkpoint,
    save_sae_checkpoint,
)

from .config import TrainConfig
from .data import TrainingTokenStream, estimate_pre_bias
from .objective import recovery_objective
from .sampling import EvidenceSamplingConfig
from .schedules import BoundaryAdaptiveSchedule


TRAINING_RUN_SCHEMA = "reli.training-run.v1"


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Portable summary of a completed SAE training run."""

    semantic_config_hash: str
    checkpoint: str
    epochs: int
    global_steps: int
    final_loss: float
    status: str = "COMPLETE"


def _set_determinism(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ModuleNotFoundError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


def _scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = min(int(warmup_steps), max(1, int(total_steps) // 5))

    def multiplier(step: int) -> float:
        if step < warmup:
            return float(step) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _finite(name: str, value: torch.Tensor) -> None:
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f"nonfinite tensor: {name}")


def _run_identity(
    config: TrainConfig,
    *,
    embedding_hash: str,
    evidence_hash: str,
    sampling_hash: str,
) -> str:
    return canonical_sha256(
        {
            "schema": TRAINING_RUN_SCHEMA,
            "config": asdict(config),
            "embedding_hash": embedding_hash,
            "evidence_hash": evidence_hash,
            "sampling_hash": sampling_hash,
        }
    )


def _begin_run(root: Path, identity: str, *, resume: bool) -> str:
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink():
        raise ValueError("training output directory must not be a symlink")
    status_path = root / "status.json"
    contents = tuple(root.iterdir())
    if contents and not status_path.is_file():
        raise FileExistsError("training output is nonempty and unrecognized")
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if (
            status.get("schema") != TRAINING_RUN_SCHEMA
            or status.get("semantic_config_hash") != identity
        ):
            raise ValueError("existing training output has another identity")
        if not resume:
            raise FileExistsError("training output exists; use --resume")
        if status.get("status") == "COMPLETE":
            return "COMPLETE"
    atomic_json_dump(
        {
            "schema": TRAINING_RUN_SCHEMA,
            "status": "RUNNING",
            "semantic_config_hash": identity,
        },
        status_path,
    )
    return "RUNNING"


def _complete_result(root: Path) -> TrainingResult:
    payload = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    result = TrainingResult(**payload)
    if not (root / result.checkpoint).is_file():
        raise FileNotFoundError("completed training checkpoint is missing")
    return result


def _epoch_metrics(
    sums: Mapping[str, float],
    *,
    steps: int,
    epoch: int,
    global_step: int,
) -> dict[str, float | int]:
    if steps <= 0:
        raise RuntimeError("training epoch produced no optimizer steps")
    return {
        "epoch": epoch,
        "global_step": global_step,
        "steps": steps,
        **{name: value / steps for name, value in sums.items()},
    }


def train_sae(
    config: TrainConfig,
    *,
    embedding_dir: Path,
    evidence_dir: Path,
    output_dir: Path,
    device: str | torch.device | None = None,
    resume: bool = False,
) -> TrainingResult:
    """Train one paper-profile SAE from portable embeddings and evidence."""

    _set_determinism(config.optimization.seed)
    resolved_device = torch.device(
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    sampling = EvidenceSamplingConfig(
        target_fraction=(
            config.evidence_guided_reconstruction.sampling_fraction
        ),
        positive_threshold=(
            config.evidence_guided_reconstruction.sampling_threshold
        ),
        seed=config.optimization.seed,
        normalize_embeddings=True,
        unit_loss_weights=False,
    )

    phase = "initialization"
    root = Path(output_dir)
    stream: TrainingTokenStream | None = None
    try:
        stream = TrainingTokenStream(
            Path(embedding_dir),
            evidence_dir=Path(evidence_dir),
            epochs=config.optimization.epochs,
            batch_size=config.optimization.batch_size,
            sampling=sampling,
        )
        if stream.embed_dim != config.sae.input_dim:
            raise ValueError(
                "embedding dimension does not match the selected backbone"
            )
        if stream.reader.manifest.backbone["key"] != config.backbone:
            raise ValueError(
                "embedding artifact backbone does not match training config"
            )
        assert stream.evidence is not None
        identity = _run_identity(
            config,
            embedding_hash=stream.reader.manifest.semantic_config_hash,
            evidence_hash=stream.evidence.manifest.semantic_config_hash,
            sampling_hash=stream.plan.identity,
        )
        if _begin_run(root, identity, resume=resume) == "COMPLETE":
            return _complete_result(root)

        atomic_json_dump(
            {
                "schema": config.schema,
                **asdict(config),
            },
            root / "resolved_config.json",
        )
        atomic_json_dump(stream.plan.to_dict(), root / "sampling_plan.json")

        schedule = BoundaryAdaptiveSchedule(
            start_top_k=config.boundary_adaptation.start_budget,
            end_top_k=config.boundary_adaptation.end_budget,
            loss_encode_top_k=config.sae.maximum_recovery_budget,
            anneal_fraction=config.boundary_adaptation.anneal_fraction,
            companion_multiplier=(
                config.boundary_adaptation.companion_multiplier
            ),
            companion_weight=config.boundary_adaptation.companion_weight,
        )
        model = TopKSparseAutoencoder(
            input_dim=config.sae.input_dim,
            dict_size=config.sae.dictionary_size,
            top_k=config.selected_recovery_budget,
            dead_threshold_steps=config.sae.dead_threshold_steps,
        ).to(resolved_device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.optimization.learning_rate,
            betas=config.optimization.betas,
            weight_decay=config.optimization.weight_decay,
        )
        scheduler = _scheduler(
            optimizer,
            warmup_steps=config.optimization.warmup_steps,
            total_steps=stream.total_steps,
        )

        latest_path = root / "sae_latest.pt"
        history: dict[str, list[Any]] = {"epochs": []}
        start_epoch = 1
        global_step = 0
        if resume and latest_path.is_file():
            checkpoint = load_sae_checkpoint(latest_path)
            if dict(checkpoint["model_config"]) != model.model_config():
                raise ValueError("checkpoint architecture does not match config")
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            if "optimizer_state_dict" not in checkpoint:
                raise ValueError("resumable checkpoint lacks optimizer state")
            if "scheduler_state_dict" not in checkpoint:
                raise ValueError("resumable checkpoint lacks scheduler state")
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            history = dict(checkpoint.get("history", history))
            start_epoch = int(checkpoint["epoch"]) + 1
            global_step = int(checkpoint["global_step"])
        else:
            phase = "pre-bias estimation"
            model.pre_bias.data.copy_(
                estimate_pre_bias(
                    stream.reader,
                    max_shards_per_source=2,
                    normalize_embeddings=True,
                ).to(resolved_device)
            )

        final_loss = float("nan")
        phase = "optimization"
        for epoch in range(start_epoch, config.optimization.epochs + 1):
            model.train()
            sums = {
                "loss": 0.0,
                "current_reconstruction": 0.0,
                "companion_reconstruction": 0.0,
                "fixed_reconstruction": 0.0,
                "evidence_current": 0.0,
                "evidence_fixed": 0.0,
                "auxiliary": 0.0,
                "l0": 0.0,
                "dead_latents": 0.0,
                "learning_rate": 0.0,
            }
            epoch_steps = 0
            for batch in stream.iter_epoch(epoch):
                if batch.global_step != global_step + 1:
                    raise RuntimeError(
                        "sampling plan and checkpoint step disagree"
                    )
                inputs = batch.embeddings.to(
                    resolved_device,
                    non_blocking=True,
                )
                weights = (
                    batch.evidence_weights.to(
                        resolved_device,
                        non_blocking=True,
                    )
                    if batch.evidence_weights is not None
                    else None
                )
                _finite("inputs", inputs)
                if weights is not None:
                    _finite("evidence_weights", weights)
                output = recovery_objective(
                    model,
                    inputs,
                    step_index=global_step,
                    total_steps=stream.total_steps,
                    schedule=schedule,
                    fixed_top_ks=config.fixed_reconstruction.budgets,
                    fixed_weights=config.fixed_reconstruction.weights,
                    fixed_reconstruction_coefficient=(
                        config.fixed_reconstruction.coefficient
                    ),
                    evidence_weights=weights,
                    evidence_current_coefficient=(
                        config.evidence_guided_reconstruction.current_coefficient
                    ),
                    evidence_fixed_coefficient=(
                        config.evidence_guided_reconstruction.fixed_coefficient
                    ),
                    auxiliary_coefficient=(
                        config.optimization.auxiliary_loss_coefficient
                    ),
                )
                _finite("training_loss", output.total)
                optimizer.zero_grad(set_to_none=True)
                output.total.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config.optimization.gradient_clip_norm,
                    error_if_nonfinite=True,
                )
                _finite("gradient_norm", torch.as_tensor(gradient_norm))
                optimizer.step()
                scheduler.step()
                model.normalize_decoder_()
                model.update_dead_neuron_stats(output.act.detach())

                global_step += 1
                epoch_steps += 1
                final_loss = float(output.total.detach().item())
                values = {
                    "loss": final_loss,
                    "current_reconstruction": float(
                        output.current_reconstruction.detach().item()
                    ),
                    "companion_reconstruction": float(
                        output.companion_reconstruction.detach().item()
                    ),
                    "fixed_reconstruction": float(
                        output.fixed_reconstruction.detach().item()
                    ),
                    "evidence_current": float(
                        output.evidence_current.detach().item()
                    ),
                    "evidence_fixed": float(
                        output.evidence_fixed.detach().item()
                    ),
                    "auxiliary": float(output.auxiliary.detach().item()),
                    "l0": float(
                        (output.act > 0).float().sum(dim=-1).mean().item()
                    ),
                    "dead_latents": float(
                        model.get_dead_mask().sum().item()
                    ),
                    "learning_rate": float(scheduler.get_last_lr()[0]),
                }
                for name, value in values.items():
                    sums[name] += value

            epoch_row = _epoch_metrics(
                sums,
                steps=epoch_steps,
                epoch=epoch,
                global_step=global_step,
            )
            history.setdefault("epochs", []).append(epoch_row)
            atomic_json_dump(
                epoch_row,
                root / "metrics" / f"epoch_{epoch:03d}.json",
            )
            checkpoint_args = {
                "schema": config.schema,
                "config": asdict(config),
                "semantic_config_hash": identity,
                "sampling_plan_hash": stream.plan.identity,
            }
            save_sae_checkpoint(
                model,
                root / f"sae_epoch_{epoch:03d}.pt",
                epoch=epoch,
                global_step=global_step,
                args=checkpoint_args,
                optimizer_state_dict=optimizer.state_dict(),
                scheduler_state_dict=scheduler.state_dict(),
                history=history,
            )
            save_sae_checkpoint(
                model,
                latest_path,
                epoch=epoch,
                global_step=global_step,
                args=checkpoint_args,
                optimizer_state_dict=optimizer.state_dict(),
                scheduler_state_dict=scheduler.state_dict(),
                history=history,
            )

        if global_step != stream.total_steps:
            raise RuntimeError(
                "training completed with an unexpected optimizer-step count"
            )
        if not math.isfinite(final_loss):
            if history.get("epochs"):
                final_loss = float(history["epochs"][-1]["loss"])
            else:
                raise RuntimeError("training produced no finite loss")

        final_name = "sae_final.pt"
        save_sae_checkpoint(
            model,
            root / final_name,
            epoch=config.optimization.epochs,
            global_step=global_step,
            args={
                "schema": config.schema,
                "config": asdict(config),
                "semantic_config_hash": identity,
                "sampling_plan_hash": stream.plan.identity,
            },
            history=history,
        )
        result = TrainingResult(
            semantic_config_hash=identity,
            checkpoint=final_name,
            epochs=config.optimization.epochs,
            global_steps=global_step,
            final_loss=final_loss,
        )
        atomic_json_dump(asdict(result), root / "summary.json")
        atomic_json_dump(
            {
                "schema": TRAINING_RUN_SCHEMA,
                "status": "COMPLETE",
                "semantic_config_hash": identity,
            },
            root / "status.json",
        )
        return result
    except BaseException as error:
        if root.is_dir():
            try:
                existing = (
                    json.loads((root / "status.json").read_text(encoding="utf-8"))
                    if (root / "status.json").is_file()
                    else {}
                )
                atomic_json_dump(
                    {
                        "schema": TRAINING_RUN_SCHEMA,
                        "status": "FAILED",
                        "phase": phase,
                        "error_type": error.__class__.__name__,
                        "semantic_config_hash": existing.get(
                            "semantic_config_hash"
                        ),
                    },
                    root / "status.json",
                )
            except BaseException:
                pass
        raise
    finally:
        if stream is not None:
            stream.close()


__all__ = [
    "TRAINING_RUN_SCHEMA",
    "TrainingResult",
    "train_sae",
]
