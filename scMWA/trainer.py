"""Training and evaluation loops."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader

from .data import DataBundle
from .losses import reconstruction_loss
from .metrics import clustering_scores
from .my_model import FusionBackbone
from .utils import plot_history, write_json

LOGGER = logging.getLogger("scMWA")


def _loader(
    bundle: DataBundle,
    config: Any,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    batch_size = min(int(config.batch_size), len(bundle.dataset))
    if batch_size < 2:
        raise ValueError("At least two samples are required because the model uses batch normalization")
    drop_last = shuffle and len(bundle.dataset) % batch_size == 1
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        bundle.dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=int(getattr(config, "num_workers", 0)),
        pin_memory=bool(getattr(config, "pin_memory", False)),
        generator=generator,
    )


def _move_features(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return batch["x1"].to(device, non_blocking=True), batch["x2"].to(device, non_blocking=True)


@torch.no_grad()
def collect_embeddings(
    model: FusionBackbone,
    bundle: DataBundle,
    config: Any,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for batch in _loader(bundle, config, shuffle=False, seed=seed):
        x1, x2 = _move_features(batch, device)
        embeddings.append(model.embed(x1, x2).cpu().numpy())
        labels.append(batch["label"].numpy())
    return np.concatenate(embeddings), np.concatenate(labels)


def evaluate(
    model: FusionBackbone,
    bundle: DataBundle,
    config: Any,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    embeddings, labels = collect_embeddings(model, bundle, config, device, seed)
    predicted = KMeans(
        n_clusters=bundle.n_classes,
        n_init=int(getattr(config, "kmeans_n_init", 20)),
        random_state=seed,
    ).fit_predict(embeddings)
    return clustering_scores(labels, predicted), embeddings, labels, predicted


def _checkpoint(
    model: FusionBackbone,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, float],
    config: Any,
    run_seed: int,
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "config": vars(config).copy(),
        "run_seed": run_seed,
    }


def fit_my(
    model: Any,
    bundle: DataBundle,
    config: Any,
    device: torch.device,
    output_dir: Path,
    seed: int,
    resume_path: Path | None = None,
) -> dict[str, float]:
    """Train My_model with staged, consensus-based prototype objectives."""
    from copy import deepcopy

    output_dir.mkdir(parents=True, exist_ok=True)

    def _option(name: str, default: Any) -> Any:
        if isinstance(config, dict):
            return config.get(name, default)
        return getattr(config, name, default)

    total_epochs = int(config.epochs)
    if total_epochs <= 0:
        raise ValueError("epochs must be positive")
    n_clusters = int(bundle.n_classes)
    n_views = int(getattr(model, "num_views", len(bundle.input_dims)))
    dataset_type = str(config.dataset_type).lower().replace("-", "_")
    paired_views = bool(_option("views_are_paired", True))

    if getattr(model, "shared_prototypes", None) is None:
        if not hasattr(model, "initialize_prototypes"):
            raise ValueError("My_model must provide initialize_prototypes(n_clusters)")
        model.initialize_prototypes(n_clusters)
    model.to(device)
    checkpoint = None
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint.get("training_model_state_dict", checkpoint["model_state_dict"]))

    if getattr(model, "graph_head", None) is not None:
        raise ValueError("Start a fresh run for neural fusion training. Graph checkpoints support evaluation.")
    requested_spectral = _option("neural_spectral", None)
    spector_default = (
        requested_spectral is None and paired_views
        and str(_option("dataset", "")).lower() == "spector"
        and {value.upper() for value in (bundle.modality_types or ())} == {"RNA", "ADT"}
    )
    if checkpoint is None:
        spectral_active = spector_default if requested_spectral is None else bool(requested_spectral)
    else:
        spectral_active = getattr(model, "spectral_head", None) is not None
    if spectral_active:
        if not paired_views or not 1 < n_clusters < len(bundle.dataset):
            raise ValueError("Neural spectral training requires paired inputs and 2 <= clusters < samples")
        model.initialize_spectral_fusion(n_clusters)
    elif paired_views and (checkpoint is None or getattr(model, "neural_fusion", None) is not None):
        model.initialize_neural_fusion(int(_option("neural_fusion_width", 32)))
    neural_active = getattr(model, "neural_fusion", None) is not None
    if neural_active:
        scale = float(_option("neural_base_noise_scale", 0.35))
        model.noise_stds = tuple(value * scale for value in model.noise_stds)

    ema_decay = float(_option("fusion_ema_decay", 0.99))
    if not 0.0 <= ema_decay < 1.0:
        raise ValueError("fusion_ema_decay must be in [0, 1)")
    evaluation_model = deepcopy(model).eval().requires_grad_(False) if ema_decay else model
    if ema_decay and checkpoint is not None and "training_model_state_dict" in checkpoint:
        evaluation_model.load_state_dict(checkpoint["model_state_dict"])
        evaluation_model.requires_grad_(False)
    ema_parameters = tuple(zip(evaluation_model.parameters(), model.parameters()))
    ema_buffers = tuple(zip(evaluation_model.buffers(), model.buffers()))

    @torch.no_grad()
    def _update_evaluation_model() -> None:
        if not ema_decay:
            return
        for average, current in ema_parameters:
            average.lerp_(current, 1.0 - ema_decay)
        for average, current in ema_buffers:
            if torch.is_floating_point(average):
                average.lerp_(current, 1.0 - ema_decay)
            else:
                average.copy_(current)

    if spectral_active:
        train_parameters = [
            *model.spectral_view_heads.parameters(), *model.spectral_head.parameters(),
        ]
    else:
        train_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(
        train_parameters,
        lr=float(config.lr),
        amsgrad=True,
    )
    eta_min = float(_option("scheduler_eta_min", 1e-6))
    lr_decay_end = max(
        1,
        min(
            total_epochs,
            int(_option("lr_decay_end_epoch", round(total_epochs * (0.75 if spectral_active else 0.375)))),
        ),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=lr_decay_end,
        eta_min=eta_min,
    )

    weights = {
        "reconstruction": float(_option("lambda_reconstruction", 1.0)),
        "adversarial": float(_option("lambda_adversarial", 0.)),
        "mknn": float(_option("lambda_mknn", 1.0)),
        "prototype_compactness": float(_option("lambda_prototype_compactness", 0.5)),
        "prototype_cycle": float(_option("lambda_prototype_matching", 1.0)),
        "prototype_consensus": float(_option("lambda_prototype_consensus", 0.5)),
        "fused_consensus": float(_option("lambda_fused_consensus", 1.0)),
        "fusion_geometry": float(_option("lambda_fusion_geometry", 0.25)),
        "neural_pair": float(_option("lambda_neural_pair", 1.0)),
        "neural_neighborhood": float(_option("lambda_neural_neighborhood", 1.5)),
        "neural_reconstruction": float(_option("lambda_neural_reconstruction", 1.0)),
    }
    if any(value < 0.0 for value in weights.values()):
        raise ValueError("Loss weights must be non-negative")

    mknn_intra_weight = float(_option("mknn_intra_weight", 1.0))
    mknn_cross_weight = float(_option("mknn_cross_weight", 1.0))
    mknn_topk = max(1, int(_option("mknn_topk", 5)))
    mknn_temperature = float(_option("mknn_temperature", 0.2))
    min_mknn_weight = float(_option("min_mknn_weight", 0.2))
    if mknn_intra_weight < 0.0 or mknn_cross_weight < 0.0:
        raise ValueError("MKNN intra/cross weights must be non-negative")
    if mknn_temperature <= 0.0:
        raise ValueError("mknn_temperature must be positive")

    tau = float(_option("prototype_transition_temperature", 0.2))
    prototype_walk_steps = int(_option("prototype_walk_steps", 0))
    if tau <= 0.0 or prototype_walk_steps < 0:
        raise ValueError("Prototype transition temperature must be positive and walk steps non-negative")

    min_confidence = float(_option("clu_min_confidence_weight", 0.2))
    confidence_power = float(_option("clu_confidence_power", 1.0))
    diagnostic_alpha = float(_option("cluster_alpha", 1.0))
    if diagnostic_alpha <= 0.0:
        raise ValueError("cluster_alpha must be positive")

    proto_start_epoch = int(
        _option("prototype_start_epoch", max(1, round(total_epochs * 0.05)))
    )
    proto_start_epoch = max(1, min(total_epochs, proto_start_epoch))
    proto_warmup_epochs = max(
        1,
        int(
            _option(
                "prototype_warmup_epoch",
                max(1, round(total_epochs * 0.125)),
            )
        ),
    )
    late_decay_start = int(
        _option("late_decay_start_epoch", max(1, round(total_epochs * 0.375)))
    )
    late_decay_start = max(1, min(max(total_epochs - 1, 1), late_decay_start))
    grl_ramp_end = max(1, int(_option("grl_ramp_end_epoch", round(total_epochs * 0.25))))
    grl_decay_end = max(
        grl_ramp_end + 1,
        int(_option("grl_decay_end_epoch", round(total_epochs * 0.5))),
    )
    grl_decay_end = min(total_epochs, grl_decay_end) if total_epochs > grl_ramp_end else grl_ramp_end
    min_pair_samples = max(1, int(_option("prototype_min_pair_samples", 2)))

    history: list[dict[str, float]] = []
    best_stability = -np.inf
    final_artifacts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    started = time.perf_counter()
    start_epoch = 1

    def _restore_legacy_scheduler(completed_epoch: int) -> None:
        completed_epoch = max(0, min(int(completed_epoch), lr_decay_end))
        progress = completed_epoch / max(1, lr_decay_end)
        factor = 0.5 * (1.0 + np.cos(np.pi * progress))
        restored_lr = eta_min + (float(config.lr) - eta_min) * factor
        for group in optimizer.param_groups:
            group["lr"] = float(restored_lr)
            group.setdefault("initial_lr", float(config.lr))
        scheduler.last_epoch = completed_epoch
        scheduler._step_count = completed_epoch + 1
        scheduler._last_lr = [float(restored_lr) for _ in optimizer.param_groups]

    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler_state = checkpoint.get("scheduler_state_dict")
        if (
            scheduler_state is not None
            and int(scheduler_state.get("T_max", lr_decay_end)) == lr_decay_end
        ):
            scheduler.load_state_dict(scheduler_state)
        else:
            _restore_legacy_scheduler(int(checkpoint.get("epoch", 0)))
        seed = int(checkpoint.get("run_seed", seed))
        start_epoch = int(checkpoint["epoch"]) + 1
        best_stability = float(
            checkpoint.get(
                "best_stability",
                checkpoint.get("metrics", {}).get("stability_ari", -np.inf),
            )
        )
        if start_epoch > total_epochs:
            raise ValueError(
                f"Checkpoint epoch {start_epoch - 1} is not earlier than target epoch {total_epochs}"
            )
        LOGGER.info("Resumed checkpoint %s at epoch %d", resume_path, start_epoch - 1)

    train_loader = _loader(bundle, config, shuffle=True, seed=seed)

    spectral_settings: dict[str, int | float] = {}

    def _spectral_inputs() -> tuple[list[torch.Tensor], torch.Tensor]:
        from scipy import sparse
        from sklearn.decomposition import PCA
        from sklearn.neighbors import NearestNeighbors
        from sklearn.preprocessing import normalize
        from threadpoolctl import threadpool_limits

        # The pair affinity is used inside the loss. No partition or eigenvectors
        # are computed as training targets, and no graph is stored for inference.
        n = len(bundle.dataset)
        saved = checkpoint.get("config", {}) if checkpoint is not None else {}
        def affinity_option(name: str, default: Any) -> Any:
            return _option(name, saved.get(name, default))

        k = min(max(1, int(affinity_option("spectral_neighbors", 20))), n - 1)
        x = [getattr(bundle.dataset, f"x{index + 1}") for index in range(n_views)]
        modalities = bundle.modality_types or ("",) * n_views
        weighted_default = spector_default and checkpoint is None
        rna_width = int(affinity_option("spectral_rna_components", 60 if weighted_default else 40))
        adt_width = int(affinity_option("spectral_adt_components", 30 if weighted_default else 25))
        rna_weight = float(affinity_option("spectral_rna_weight", 0.7 if weighted_default else 0.5))
        spectral_settings.update(
            spectral_neighbors=k, spectral_rna_components=rna_width,
            spectral_adt_components=adt_width, spectral_rna_weight=rna_weight,
        )
        if rna_width < 1 or adt_width < 1 or not 0.0 <= rna_weight <= 1.0:
            raise ValueError("Invalid spectral affinity dimensions or RNA weight")
        is_rna_adt = n_views == 2 and {value.upper() for value in modalities} == {"RNA", "ADT"}
        kernel_weights = [
            (rna_weight if modality.upper() == "RNA" else 1.0 - rna_weight)
            if is_rna_adt else 1.0 / n_views
            for modality in modalities
        ]
        kernels = []
        with threadpool_limits(limits=2):
            for index, (view, modality) in enumerate(zip(x, modalities)):
                features = view.numpy()
                if modality.upper() == "ADT":
                    features = np.log1p(getattr(bundle.dataset, f"raw{index + 1}").numpy())
                    features -= features.mean(axis=1, keepdims=True)
                    features -= features.mean(axis=0, keepdims=True)
                width = min(adt_width if modality.upper() == "ADT" else rna_width, features.shape[1], n - 1)
                coords = normalize(PCA(n_components=width, random_state=42).fit_transform(features))
                distances, neighbors = NearestNeighbors(n_neighbors=k).fit(coords).kneighbors()
                radius = np.maximum(distances[:, -1], 1e-7)
                weight = np.exp(-distances ** 2 / (radius[:, None] * radius[neighbors]))
                rows = np.repeat(np.arange(n), k)
                directed = sparse.csr_matrix((weight.ravel(), (rows, neighbors.ravel())), shape=(n, n))
                kernels.append((directed + directed.T) * 0.5)
        affinity = sum(weight * kernel for weight, kernel in zip(kernel_weights, kernels))
        degree = np.asarray(affinity.sum(axis=1)).ravel()
        scale = sparse.diags(np.maximum(degree, 1e-8) ** -0.5)
        propagation = (scale @ affinity @ scale).toarray()
        LOGGER.info(
            "Neural spectral objective: samples=%d, neighbors=%d, view weights=%s, RNA/ADT widths=%d/%d",
            n, k, kernel_weights, rna_width, adt_width,
        )
        return [view.to(device) for view in x], torch.as_tensor(propagation, device=device, dtype=torch.float32)

    spectral_data = _spectral_inputs() if spectral_active else None

    def _whitener(codes: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(codes.shape[1], dtype=codes.dtype, device=codes.device)
        moment = codes.T @ codes / codes.shape[0]
        chol = torch.linalg.cholesky(moment + 1e-5 * eye)
        return torch.linalg.solve_triangular(chol, eye, upper=False).T

    def _batch_views(batch: dict[str, Any]) -> list[torch.Tensor]:
        keys = [f"x{index + 1}" for index in range(n_views)]
        missing = [key for key in keys if key not in batch]
        if missing:
            raise ValueError(
                f"Training requires {n_views} view tensors ({keys}); missing batch keys: {missing}"
            )
        return [batch[key].to(device, non_blocking=True) for key in keys]

    def _transition(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        source = F.normalize(source, dim=-1)
        target = F.normalize(target, dim=-1)
        return torch.softmax((source @ target.T) / tau, dim=-1)

    def _transition_power(transition: torch.Tensor) -> torch.Tensor:
        if prototype_walk_steps == 0:
            return torch.eye(
                transition.shape[0], device=transition.device, dtype=transition.dtype
            )
        return torch.linalg.matrix_power(transition, prototype_walk_steps)

    def _visit_loss(cycle: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        visit = cycle.mean(dim=0)
        visit = visit / visit.sum().clamp_min(eps)
        uniform = torch.full_like(visit, 1.0 / visit.numel())
        return F.kl_div(torch.log(visit.clamp_min(eps)), uniform, reduction="sum")

    def _prototype_cycle_loss(
        representations: list[torch.Tensor], centers: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cycle_losses: list[torch.Tensor] = []
        visit_losses: list[torch.Tensor] = []
        allow_unpaired_fallback = bool(
            _option("prototype_unpaired_fallback", not paired_views)
        )

        for first in range(n_views):
            z_first, proto_first = representations[first], centers[first]
            for second in range(first + 1, n_views):
                z_second, proto_second = representations[second], centers[second]
                paired_batch = (
                    paired_views
                    and z_first.shape[0] == z_second.shape[0]
                    and z_first.shape[0] >= min_pair_samples
                )

                if paired_batch:
                    forward_a = (
                        _transition(proto_first, z_second)
                        @ _transition_power(_transition(z_second, z_second))
                        @ _transition(z_second, proto_second)
                    )
                    forward_b = (
                        _transition(proto_second, z_first)
                        @ _transition_power(_transition(z_first, z_first))
                        @ _transition(z_first, proto_first)
                    )
                    cycle_first = forward_a @ forward_b

                    reverse_a = (
                        _transition(proto_second, z_first)
                        @ _transition_power(_transition(z_first, z_first))
                        @ _transition(z_first, proto_first)
                    )
                    reverse_b = (
                        _transition(proto_first, z_second)
                        @ _transition_power(_transition(z_second, z_second))
                        @ _transition(z_second, proto_second)
                    )
                    cycle_second = reverse_a @ reverse_b
                elif allow_unpaired_fallback:
                    if z_first.shape[0] == 0 or z_second.shape[0] == 0:
                        continue
                    cycle_first = (
                        _transition(proto_first, z_second)
                        @ _transition_power(_transition(z_second, z_second))
                        @ _transition(z_second, proto_second)
                        @ _transition(proto_second, z_first)
                        @ _transition_power(_transition(z_first, z_first))
                        @ _transition(z_first, proto_first)
                    )
                    cycle_second = (
                        _transition(proto_second, z_first)
                        @ _transition_power(_transition(z_first, z_first))
                        @ _transition(z_first, proto_first)
                        @ _transition(proto_first, z_second)
                        @ _transition_power(_transition(z_second, z_second))
                        @ _transition(z_second, proto_second)
                    )
                else:
                    continue

                diagonal_first = torch.diagonal(cycle_first).clamp_min(1e-8)
                diagonal_second = torch.diagonal(cycle_second).clamp_min(1e-8)
                cycle_losses.append(
                    0.5 * (-torch.log(diagonal_first).mean() - torch.log(diagonal_second).mean())
                )
                visit_losses.extend(
                    [_visit_loss(cycle_first), _visit_loss(cycle_second)]
                )

        zero = centers.new_zeros(())
        cycle = torch.stack(cycle_losses).mean() if cycle_losses else zero
        visit = torch.stack(visit_losses).mean() if visit_losses else zero
        return cycle, visit

    def _contrastive_from_positives(
        similarities: torch.Tensor,
        positives: torch.Tensor,
        self_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        valid = positives.sum(dim=1) > 0
        if not bool(valid.any()):
            return None
        logits = similarities / mknn_temperature
        if self_mask is not None:
            logits = logits.masked_fill(self_mask, -1e9)
        log_probabilities = F.log_softmax(logits, dim=1)
        positive_weights = positives.to(dtype=similarities.dtype)
        positive_count = positive_weights.sum(dim=1).clamp_min(1.0)
        per_sample = -(positive_weights * log_probabilities).sum(dim=1) / positive_count
        return per_sample[valid].mean()

    def _intra_mknn(representations: torch.Tensor) -> torch.Tensor | None:
        count = representations.shape[0]
        if count <= 1:
            return None
        normalized = F.normalize(representations, dim=1)
        similarities = normalized @ normalized.T
        self_mask = torch.eye(count, device=representations.device, dtype=torch.bool)
        no_self = similarities.masked_fill(self_mask, -1e9)
        k = max(1, min(mknn_topk * 2, count - 1))
        indices = torch.topk(no_self, k=k, dim=1).indices
        adjacency = torch.zeros_like(self_mask)
        adjacency.scatter_(1, indices, True)
        positives = adjacency & adjacency.T
        no_positive = positives.sum(dim=1) == 0
        if bool(no_positive.any()):
            positives[no_positive] = adjacency[no_positive]
        return _contrastive_from_positives(similarities, positives, self_mask)

    def _cross_mknn(
        first: torch.Tensor, second: torch.Tensor, paired: bool
    ) -> torch.Tensor | None:
        if first.shape[0] == 0 or second.shape[0] == 0:
            return None
        first = F.normalize(first, dim=1)
        second = F.normalize(second, dim=1)
        similarities = first @ second.T
        k_first = max(1, min(mknn_topk * 2, second.shape[0]))
        k_second = max(1, min(mknn_topk * 2, first.shape[0]))
        first_to_second = torch.zeros_like(similarities, dtype=torch.bool)
        second_to_first = torch.zeros_like(similarities, dtype=torch.bool)
        first_to_second.scatter_(
            1, torch.topk(similarities, k=k_first, dim=1).indices, True
        )
        second_to_first.scatter_(
            0, torch.topk(similarities, k=k_second, dim=0).indices, True
        )
        positives = first_to_second & second_to_first
        if paired and first.shape[0] == second.shape[0]:
            positives = positives | torch.eye(
                first.shape[0], device=similarities.device, dtype=torch.bool
            )
        elif bool(_option("mknn_unpaired_fallback", False)):
            no_positive = positives.sum(dim=1) == 0
            if bool(no_positive.any()):
                positives[no_positive] = first_to_second[no_positive]
        return _contrastive_from_positives(similarities, positives)

    def _mknn_loss(
        representations: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        intra_losses = [
            value
            for value in (_intra_mknn(z) for z in representations)
            if value is not None
        ]
        cross_losses: list[torch.Tensor] = []
        for first in range(n_views):
            for second in range(first + 1, n_views):
                pair = _cross_mknn(
                    representations[first], representations[second], paired_views
                )
                if pair is not None:
                    reverse = _cross_mknn(
                        representations[second], representations[first], paired_views
                    )
                    cross_losses.append(
                        pair if reverse is None else 0.5 * (pair + reverse)
                    )

        zero = representations[0].new_zeros(())
        intra = torch.stack(intra_losses).mean() if intra_losses else zero
        cross = torch.stack(cross_losses).mean() if cross_losses else zero
        active_weights = (
            (mknn_intra_weight if intra_losses else 0.0)
            + (mknn_cross_weight if cross_losses else 0.0)
        )
        if active_weights == 0.0:
            combined = zero
        else:
            combined = (
                (mknn_intra_weight * intra if intra_losses else zero)
                + (mknn_cross_weight * cross if cross_losses else zero)
            ) / active_weights
        return intra, cross, combined

    def _confidence(probabilities: torch.Tensor) -> torch.Tensor:
        if n_clusters <= 1:
            return torch.ones(probabilities.shape[0], device=probabilities.device)
        eps = 1e-8
        p = probabilities.clamp_min(eps)
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)
        entropy = -(p * torch.log(p)).sum(dim=-1)
        confidence = (1.0 - entropy / np.log(float(n_clusters))).clamp(0.0, 1.0)
        if confidence_power != 1.0:
            confidence = confidence.pow(confidence_power)
        return confidence.clamp_min(min_confidence).detach()

    def _weighted_kl(target: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        target = target.clamp_min(eps)
        target = target / target.sum(dim=-1, keepdim=True).clamp_min(eps)
        prediction = prediction.clamp_min(eps)
        prediction = prediction / prediction.sum(dim=-1, keepdim=True).clamp_min(eps)
        per_sample = (
            target * (torch.log(target) - torch.log(prediction))
        ).sum(dim=-1)
        sample_weight = _confidence(target)
        return (per_sample * sample_weight).sum() / sample_weight.sum().clamp_min(eps)

    def _prototype_compactness(
        representations: list[torch.Tensor],
        centers: torch.Tensor,
        assignments: torch.Tensor,
    ) -> torch.Tensor:
        shared_stack = F.normalize(torch.stack(representations, dim=1), dim=-1)
        normalized_centers = F.normalize(centers, dim=-1)
        similarities = torch.einsum("bvd,vkd->bvk", shared_stack, normalized_centers)
        responsibilities = assignments.detach().clamp_min(1e-8)
        responsibilities = responsibilities / responsibilities.sum(dim=-1, keepdim=True)
        return (
            responsibilities * (1.0 - similarities).clamp_min(0.0)
        ).sum(dim=-1).mean()

    def _prototype_consensus(
        assignments: torch.Tensor,
        fused_assignments: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zero = assignments.new_zeros(())
        if not paired_views or n_views < 2:
            return zero, zero
        view_terms: list[torch.Tensor] = []
        for view_index in range(n_views):
            other_indices = [index for index in range(n_views) if index != view_index]
            teacher = assignments[:, other_indices, :].mean(dim=1).detach()
            view_terms.append(
                _weighted_kl(teacher, assignments[:, view_index, :])
            )
        view_consensus = torch.stack(view_terms).mean()
        fused_teacher = assignments.detach().mean(dim=1)
        fused_consensus = _weighted_kl(fused_teacher, fused_assignments)
        return view_consensus, fused_consensus

    def _student_kl_diagnostic(
        representations: torch.Tensor, prototypes: torch.Tensor
    ) -> torch.Tensor:
        if n_clusters <= 1 or representations.shape[0] == 0:
            return representations.new_zeros(())
        squared_distance = torch.cdist(representations, prototypes).pow(2)
        q = (1.0 + squared_distance / diagnostic_alpha).pow(
            -0.5 * (diagnostic_alpha + 1.0)
        )
        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-8)
        target = q.pow(2) / q.sum(dim=0, keepdim=True).clamp_min(1e-8)
        target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-8)
        target = target.detach()
        per_sample = F.kl_div(
            torch.log(q.clamp_min(1e-8)),
            target,
            reduction="none",
        ).sum(dim=1)
        confidence = _confidence(q)
        return (per_sample * confidence).sum() / confidence.sum().clamp_min(1e-8)

    def _fusion_geometry_loss(
        representations: list[torch.Tensor], fused: torch.Tensor
    ) -> torch.Tensor:
        if not paired_views or fused.shape[0] < 2:
            return fused.new_zeros(())
        with torch.no_grad():
            view_codes = F.normalize(torch.stack(representations, dim=0), dim=-1)
            target = (view_codes @ view_codes.transpose(-1, -2)).mean(dim=0)
        fused_codes = F.normalize(fused, dim=-1)
        similarity = fused_codes @ fused_codes.T
        off_diagonal = ~torch.eye(fused.shape[0], dtype=torch.bool, device=fused.device)
        return F.mse_loss(similarity[off_diagonal], target[off_diagonal])

    def _neural_losses(
        views: list[torch.Tensor], outputs: dict[str, Any], fallback: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fused = outputs.get("neural_fused")
        if fused is None or fused.shape[0] < 2:
            zero = fallback.new_zeros(())
            return zero, zero, zero

        per_view = [F.normalize(value, dim=-1) for value in outputs["neural_views"]]
        indices = torch.arange(fused.shape[0], device=fused.device)
        pair_terms = []
        for index, first in enumerate(per_view):
            for second in per_view[index + 1:]:
                logits = (first @ second.T) / 0.2
                pair_terms.append((F.cross_entropy(logits, indices) + F.cross_entropy(logits.T, indices)) / 2)
        pair = torch.stack(pair_terms).mean()

        # A local attraction term and a covariance penalty train the coordinates
        # directly. The affinities use observations in this minibatch only.
        diagonal = torch.eye(fused.shape[0], dtype=torch.bool, device=fused.device)
        with torch.no_grad():
            neighbor_terms = []
            k = min(4, fused.shape[0] - 1)
            for view in views:
                normalized = F.normalize(view, dim=-1)
                similarity = (normalized @ normalized.T).masked_fill(diagonal, -2.0)
                neighbors = similarity.topk(k, dim=-1).indices
                weights = similarity.new_zeros(similarity.shape)
                weights.scatter_(1, neighbors, 1.0 / k)
                neighbor_terms.append(weights)
            affinity = torch.stack(neighbor_terms).mean(dim=0)
        normalized_fusion = F.normalize(fused, dim=-1)
        pull = (affinity * (1.0 - normalized_fusion @ normalized_fusion.T)).sum() / fused.shape[0]
        centered = fused - fused.mean(dim=0)
        cov = centered.T @ centered / (fused.shape[0] - 1)
        variance = cov.diag().clamp_min(1e-4).sqrt()
        corr = cov / (variance[:, None] * variance[None, :])
        off_diag = ~torch.eye(cov.shape[0], dtype=torch.bool, device=cov.device)
        spread = F.relu(0.4 - variance).mean() + corr[off_diag].square().mean()
        neighborhood = pull + spread
        reconstruction = torch.stack([
            F.smooth_l1_loss(prediction, target)
            for prediction, target in zip(outputs["neural_reconstructions"], views)
        ]).mean()
        return pair, neighborhood, reconstruction

    def _losses(
        outputs: dict[str, Any],
        batch: dict[str, Any],
        views: list[torch.Tensor],
        prototype_progress: float,
        mknn_weight: float,
        cycle_weight: float,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        reconstructions = outputs["reconstructions"]
        if len(reconstructions) != n_views:
            raise ValueError(
                f"Model returned {len(reconstructions)} reconstructions for {n_views} views"
            )

        if dataset_type == "multi_omics":
            modality_types = bundle.modality_types or getattr(model, "modality_types", None)
            if modality_types is None or len(modality_types) != n_views:
                raise ValueError("Multi-omics training requires one modality type per view")
            reconstruction_terms = []
            for index, prediction in enumerate(reconstructions):
                raw = batch[f"raw{index + 1}"].to(device, non_blocking=True)
                scale_factor = batch[f"sf{index + 1}"].to(device, non_blocking=True)
                reconstruction_terms.append(
                    reconstruction_loss(
                        *prediction,
                        scale_factor,
                        raw,
                        modality_types[index],
                    )
                )
            reconstruction = torch.stack(reconstruction_terms).sum()
        elif dataset_type == "multi_view":
            reconstruction = torch.stack(
                [
                    F.mse_loss(prediction, target)
                    for prediction, target in zip(reconstructions, views)
                ]
            ).sum()
        else:
            raise ValueError(f"Unsupported dataset_type: {dataset_type!r}")

        view_logits = outputs["view_logits"]
        if view_logits.shape[1:] != (n_views, n_views):
            raise ValueError(
                "view_logits must have shape [batch, number_of_views, number_of_views]"
            )
        domain_targets = torch.arange(n_views, device=device).unsqueeze(0).expand(
            view_logits.shape[0], n_views
        )
        adversarial = F.cross_entropy(
            view_logits.reshape(-1, n_views), domain_targets.reshape(-1)
        )

        representations = outputs.get("shared_representations")
        if representations is None:
            stacked = outputs.get("view_embeddings")
            if stacked is None:
                raise ValueError("Model output is missing shared view representations")
            representations = list(stacked.unbind(dim=1))
        if len(representations) != n_views:
            raise ValueError("Expected one shared representation tensor per view")

        centers = outputs.get("prototype_centers")
        base = outputs.get("prototype_base")
        assignments = outputs.get("cluster_assignments")
        fused_assignments = outputs.get("fused_assignments")
        fused_embedding = outputs.get("fused_embedding", outputs.get("embedding"))
        if centers is None or base is None or assignments is None:
            raise ValueError("Prototype outputs are missing; initialize prototypes before training")
        if fused_embedding is None or fused_assignments is None:
            raise ValueError("Fused embedding/assignments are required for consensus training")

        mknn_intra, mknn_cross, mknn = _mknn_loss(representations)
        prototype_compactness = _prototype_compactness(
            representations, centers, assignments
        )
        prototype_cycle, prototype_visit = _prototype_cycle_loss(
            representations, centers
        )
        prototype_consensus, fused_consensus = _prototype_consensus(
            assignments, fused_assignments
        )
        fusion_geometry = _fusion_geometry_loss(representations, fused_embedding)
        neural_pair, neural_neighborhood, neural_reconstruction = _neural_losses(
            views, outputs, fused_embedding,
        )
        with torch.no_grad():
            cluster_kl_diagnostic = torch.stack(
                [
                    _student_kl_diagnostic(representations[index], centers[index])
                    for index in range(n_views)
                ]
            ).mean()
            fused_cluster_kl_diagnostic = _student_kl_diagnostic(
                fused_embedding, outputs.get("fused_prototype_centers", F.normalize(base, dim=-1))
            )

        components = {
            "reconstruction": reconstruction,
            "adversarial": adversarial,
            "mknn_intra": mknn_intra,
            "mknn_cross": mknn_cross,
            "prototype_compactness": prototype_compactness,
            "prototype_cycle": prototype_cycle,
            "prototype_visit_diagnostic": prototype_visit.detach(),
            "prototype_consensus": prototype_consensus,
            "fused_consensus": fused_consensus,
            "fusion_geometry": fusion_geometry,
            "neural_pair": neural_pair,
            "neural_neighborhood": neural_neighborhood,
            "neural_reconstruction": neural_reconstruction,
            "cluster_kl_diagnostic": cluster_kl_diagnostic,
            "fused_cluster_kl_diagnostic": fused_cluster_kl_diagnostic,
        }
        total = (
            weights["reconstruction"] * reconstruction
            + weights["adversarial"] * adversarial
            + mknn_weight * mknn
            + weights["fusion_geometry"] * fusion_geometry
            + weights["neural_pair"] * neural_pair
            + weights["neural_neighborhood"] * neural_neighborhood
            + weights["neural_reconstruction"] * neural_reconstruction
            + prototype_progress
            * (
                weights["prototype_compactness"] * prototype_compactness
                + weights["prototype_consensus"] * prototype_consensus
                + weights["fused_consensus"] * fused_consensus
            )
            + cycle_weight * prototype_cycle
        )
        return total, components

    def _refresh_prototypes(epoch: int) -> None:
        early_interval = max(1, int(_option("prototype_update_interval", 10)))
        late_interval = max(1, int(_option("prototype_late_update_interval", 25)))
        update_until = int(_option("prototype_update_until", 200))
        if epoch <= 100:
            if epoch % early_interval != 0:
                return
            momentum = float(_option("prototype_update_momentum", 0.9))
        elif epoch <= update_until:
            if (epoch - 100) % late_interval != 0:
                return
            momentum = float(_option("prototype_late_update_momentum", 0.95))
        else:
            return

        collected: list[list[torch.Tensor]] = [[] for _ in range(n_views)]
        previous_training_mode = model.training
        model.eval()
        try:
            with torch.no_grad():
                for batch in _loader(bundle, config, shuffle=False, seed=seed):
                    outputs = model(*_batch_views(batch))
                    view_representations = outputs.get("shared_representations")
                    if view_representations is None or len(view_representations) != n_views:
                        return
                    for index, representation in enumerate(view_representations):
                        collected[index].append(representation.detach().cpu())
        finally:
            model.train(previous_training_mode)

        if any(not collected[index] for index in range(n_views)):
            return
        if not 0.0 <= momentum < 1.0:
            raise ValueError("prototype update momentum must be in [0, 1)")

        base_normalized = F.normalize(model.shared_prototypes.detach(), dim=-1)
        current_centers = F.normalize(
            base_normalized.unsqueeze(0) + model.prototype_offsets.detach(), dim=-1
        )
        targets: list[torch.Tensor] = []
        try:
            from scipy.optimize import linear_sum_assignment
        except Exception:
            linear_sum_assignment = None

        for index in range(n_views):
            features = torch.cat(collected[index], dim=0).numpy()
            if features.shape[0] < n_clusters:
                return
            estimator = KMeans(
                n_clusters=n_clusters,
                random_state=seed,
                n_init=int(_option("prototype_kmeans_n_init", 10)),
            ).fit(features)
            cluster_centers = torch.as_tensor(
                estimator.cluster_centers_,
                dtype=current_centers.dtype,
                device=device,
            )
            cluster_centers = F.normalize(cluster_centers, dim=-1)
            cost = torch.cdist(current_centers[index], cluster_centers).cpu().numpy()
            if linear_sum_assignment is not None:
                rows, columns = linear_sum_assignment(cost)
                permutation = np.empty(n_clusters, dtype=np.int64)
                permutation[rows] = columns
            else:
                permutation = np.full(n_clusters, -1, dtype=np.int64)
                available = set(range(n_clusters))
                for row in range(n_clusters):
                    column = min(available, key=lambda value: cost[row, value])
                    permutation[row] = column
                    available.remove(column)
            aligned = cluster_centers[
                torch.as_tensor(permutation, dtype=torch.long, device=device)
            ]
            targets.append(
                F.normalize(
                    momentum * current_centers[index] + (1.0 - momentum) * aligned,
                    dim=-1,
                )
            )

        with torch.no_grad():
            old_base = F.normalize(model.shared_prototypes, dim=-1)
            mean_target = F.normalize(torch.stack(targets).mean(dim=0), dim=-1)
            new_base = F.normalize(
                momentum * old_base + (1.0 - momentum) * mean_target,
                dim=-1,
            )
            model.shared_prototypes.copy_(new_base)
            model.prototype_offsets.copy_(
                torch.stack(targets) - new_base.unsqueeze(0)
            )
        LOGGER.info(
            "Refreshed view prototypes with full-data KMeans at epoch %d (momentum=%.2f)",
            epoch,
            momentum,
        )

    @torch.no_grad()
    def _evaluate_my() -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, float]:
        if spectral_data is not None:
            evaluation_model.eval()
            codes = evaluation_model.spectral_codes(spectral_data[0])
            evaluation_model.spectral_whitener.copy_(_whitener(codes))
        from sklearn.metrics import adjusted_rand_score, accuracy_score, normalized_mutual_info_score
        from scipy.optimize import linear_sum_assignment

        evaluation_model.eval()
        embedding_batches: list[np.ndarray] = []
        label_batches: list[np.ndarray] = []
        perturbed_batches: list[list[np.ndarray]] = []
        perturbation_count = max(1, int(_option("stability_perturbations", 3)))
        noise_scale = max(0.0, float(_option("stability_noise_scale", 0.05)))
        generators = []
        for perturbation_index in range(perturbation_count):
            generator = torch.Generator(device=device)
            generator.manual_seed(seed + 1009 + perturbation_index * 9176)
            generators.append(generator)
            perturbed_batches.append([])

        for batch in _loader(bundle, config, shuffle=False, seed=seed):
            views = _batch_views(batch)
            embedding_batches.append(evaluation_model.embed(*views).cpu().numpy())
            label_batches.append(batch["label"].cpu().numpy())
            for perturbation_index, generator in enumerate(generators):
                perturbed_views = []
                for view in views:
                    feature_scale = view.std(
                        dim=0, keepdim=True, unbiased=False
                    ).clamp_min(1e-6)
                    noise = torch.randn(
                        view.shape,
                        generator=generator,
                        device=view.device,
                        dtype=view.dtype,
                    )
                    perturbed_views.append(view + noise_scale * feature_scale * noise)
                perturbed_batches[perturbation_index].append(
                    evaluation_model.embed(*perturbed_views).cpu().numpy()
                )

        embeddings = np.concatenate(embedding_batches)
        labels = np.concatenate(label_batches)
        n_init = int(getattr(config, "kmeans_n_init", 20))
        predicted = KMeans(
            n_clusters=n_clusters,
            n_init=n_init,
            random_state=seed,
        ).fit_predict(embeddings)
        true_labels, true_indices = np.unique(labels, return_inverse=True)
        predicted_labels, predicted_indices = np.unique(
            predicted, return_inverse=True
        )
        contingency = np.zeros(
            (len(true_labels), len(predicted_labels)), dtype=np.int64
        )
        np.add.at(contingency, (true_indices, predicted_indices), 1)
        row_indices, column_indices = linear_sum_assignment(-contingency)
        label_mapping = {
            predicted_labels[column]: true_labels[row]
            for row, column in zip(row_indices, column_indices)
        }
        fallback_label = true_labels[0]
        aligned = np.asarray(
            [label_mapping.get(label, fallback_label) for label in predicted]
        )
        scores = {
            "nmi": float(normalized_mutual_info_score(labels, predicted)),
            "ari": float(adjusted_rand_score(labels, predicted)),
            "acc": float(accuracy_score(labels, aligned)),
        }

        stability_scores: list[float] = []
        for perturbation_index, batches in enumerate(perturbed_batches):
            perturbed_embeddings = np.concatenate(batches)
            perturbed_prediction = KMeans(
                n_clusters=n_clusters,
                n_init=n_init,
                random_state=seed + perturbation_index + 1,
            ).fit_predict(perturbed_embeddings)
            stability_scores.append(
                float(adjusted_rand_score(predicted, perturbed_prediction))
            )
        stability = float(np.mean(stability_scores))
        return scores, embeddings, labels, predicted, stability

    def _save_checkpoint(path: Path, epoch: int, metrics: dict[str, float]) -> None:
        checkpoint = _checkpoint(evaluation_model, optimizer, epoch, metrics, config, seed)
        if ema_decay:
            checkpoint["training_model_state_dict"] = model.state_dict()
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        checkpoint["best_stability"] = float(best_stability)
        if spectral_active:
            checkpoint["config"].update(spectral_settings, neural_spectral=True)
        torch.save(checkpoint, path)

    LOGGER.info(
        "Training %s on %s (%d samples, %d classes, %d views, %d parameters)",
        model.__class__.__name__,
        device,
        len(bundle.dataset),
        n_clusters,
        n_views,
        sum(parameter.numel() for parameter in model.parameters()),
    )
    if spectral_active:
        LOGGER.info("Neural spectral training: LR cosine floor epoch %d, EMA decay %.3f", lr_decay_end, ema_decay)
    else:
        LOGGER.info(
            "Training schedule: prototype ramp %d-%d, late decay from %d, "
            "GRL fade %d-%d, LR cosine-to-floor by epoch %d, paired_views=%s",
            proto_start_epoch,
            proto_start_epoch + proto_warmup_epochs - 1,
            late_decay_start,
            grl_ramp_end,
            grl_decay_end,
            lr_decay_end,
            paired_views,
        )

        LOGGER.info(
            "Fusion evaluation: EMA decay=%.3f; neural fusion=%s; neural spectral=%s; loss weights=%s",
            ema_decay, neural_active, spectral_active, weights,
        )
    grl_max = float(_option("grl_lambda", getattr(model.grl, "scale", 1.0)))
    # Ablation control: zero disables GRL gradients to the shared encoders.
    grl_max *= float(_option("grl_ablation_ratio", 0.0))
    component_names = (
        "reconstruction",
        "adversarial",
        "mknn_intra",
        "mknn_cross",
        "prototype_compactness",
        "prototype_cycle",
        "prototype_visit_diagnostic",
        "prototype_consensus",
        "fused_consensus",
        "fusion_geometry",
        "neural_pair",
        "neural_neighborhood",
        "neural_reconstruction",
        "cluster_kl_diagnostic",
        "fused_cluster_kl_diagnostic",
    )

    spectral_steps = max(1, int(_option("spectral_steps_per_epoch", 4)))
    if spectral_active:
        component_names = ("spectral_energy",)

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        epoch_lr = float(optimizer.param_groups[0]["lr"])

        if epoch <= grl_ramp_end:
            grl_scale = grl_max * epoch / max(1, grl_ramp_end)
        elif epoch < grl_decay_end:
            fade = (epoch - grl_ramp_end) / max(1, grl_decay_end - grl_ramp_end)
            grl_scale = grl_max * 0.5 * (1.0 + float(np.cos(np.pi * fade)))
        else:
            grl_scale = 0.0
        model.grl.scale = grl_scale

        if epoch < proto_start_epoch:
            prototype_progress = 0.0
        else:
            prototype_progress = min(
                1.0,
                (epoch - proto_start_epoch + 1) / proto_warmup_epochs,
            )

        if epoch <= late_decay_start or total_epochs <= late_decay_start:
            late_progress = 0.0
        else:
            late_progress = min(
                1.0,
                max(0.0, (epoch - late_decay_start) / (total_epochs - late_decay_start)),
            )

        early_mknn_weight = max(
            min_mknn_weight,
            1.0 - 0.5 * prototype_progress,
        )
        if epoch <= late_decay_start:
            mknn_schedule = early_mknn_weight
        else:
            start_mknn_weight = max(min_mknn_weight, 0.5)
            mknn_schedule = (
                start_mknn_weight
                + late_progress * (min_mknn_weight - start_mknn_weight)
            )
        scheduled_mknn_weight = weights["mknn"] * mknn_schedule
        scheduled_cycle_weight = (
            weights["prototype_cycle"]
            * prototype_progress
            * (1.0 - 0.7 * late_progress)
        )

        total_loss = 0.0
        component_totals = {name: 0.0 for name in component_names}
        if spectral_data is not None:
            model.grl.scale = grl_scale = 0.0
            prototype_progress = late_progress = scheduled_mknn_weight = scheduled_cycle_weight = 0.0
            views, propagation = spectral_data
            for _ in range(spectral_steps):
                optimizer.zero_grad(set_to_none=True)
                codes = model.spectral_codes(views)
                whitened = codes @ _whitener(codes)
                spectral_energy = 1.0 - (whitened * (propagation @ whitened)).mean()
                if not torch.isfinite(spectral_energy):
                    raise FloatingPointError(f"Non-finite spectral loss at epoch {epoch}")
                spectral_energy.backward()
                torch.nn.utils.clip_grad_norm_(
                    train_parameters, float(config.grad_clip_norm), error_if_nonfinite=True,
                )
                optimizer.step()
                _update_evaluation_model()
                total_loss += float(spectral_energy.detach())
            component_totals["spectral_energy"] = total_loss
            step_count = spectral_steps
        else:
            step_count = len(train_loader)
            for batch in train_loader:
                views = _batch_views(batch)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(*views)
                loss, components = _losses(
                    outputs,
                    batch,
                    views,
                    prototype_progress,
                    scheduled_mknn_weight,
                    scheduled_cycle_weight,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss encountered at epoch {epoch}: {loss.item()}"
                    )

                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=float(config.grad_clip_norm),
                    error_if_nonfinite=False,
                )
                if not torch.isfinite(gradient_norm):
                    raise FloatingPointError(
                        f"Non-finite gradient encountered at epoch {epoch}: {gradient_norm.item()}"
                    )
                optimizer.step()
                _update_evaluation_model()

                total_loss += float(loss.detach())
                for name, value in components.items():
                    component_totals[name] += float(value.detach())

        if epoch <= lr_decay_end:
            scheduler.step()
        if not spectral_active:
            _refresh_prototypes(epoch)

        should_evaluate = (
            epoch == 1
            or epoch == total_epochs
            or epoch % int(config.print_every) == 0
        )
        if not should_evaluate:
            continue

        average_loss = total_loss / max(1, step_count)
        component_averages = {
            name: value / max(1, step_count)
            for name, value in component_totals.items()
        }
        scores, embeddings, labels, predicted, stability = _evaluate_my()
        final_artifacts = embeddings, labels, predicted
        is_new_best_stability = stability > best_stability
        if is_new_best_stability:
            best_stability = stability
        record = {
            "epoch": float(epoch),
            "best_stability": float(best_stability),
            "loss": average_loss,
            "learning_rate": epoch_lr,
            "grl_scale": grl_scale,
            "prototype_progress": prototype_progress,
            "late_progress": late_progress,
            "scheduled_mknn_weight": scheduled_mknn_weight,
            "scheduled_cycle_weight": scheduled_cycle_weight,
            "stability_ari": stability,
            **scores,
            **{f"loss_{name}": value for name, value in component_averages.items()},
        }
        history.append(record)
        write_json(output_dir / "history.json", history)

        component_text = ", ".join(
            f"{name}={value:.4f}" for name, value in component_averages.items()
        )
        LOGGER.info(
            "Epoch %d/%d | loss=%.4f (%s) | lr=%.2e grl=%.3f "
            "proto=%.2f late=%.2f mknn_w=%.3f cycle_w=%.3f "
            "stability=%.4f | NMI=%.4f ARI=%.4f ACC=%.4f",
            epoch,
            total_epochs,
            average_loss,
            component_text,
            epoch_lr,
            grl_scale,
            prototype_progress,
            late_progress,
            scheduled_mknn_weight,
            scheduled_cycle_weight,
            stability,
            scores["nmi"],
            scores["ari"],
            scores["acc"],
        )

        if bool(config.save_model) and is_new_best_stability:
            _save_checkpoint(output_dir / "best.pt", epoch, record)
        if bool(config.save_model):
            _save_checkpoint(output_dir / "last.pt", epoch, record)

    elapsed = time.perf_counter() - started
    if not history or final_artifacts is None:
        raise RuntimeError("Training finished without an evaluation")

    final_metrics = {
        **history[-1],
        "training_seconds": elapsed,
        "seed": seed,
        "best_stability": float(best_stability),
    }
    embeddings, labels, predicted = final_artifacts
    np.savez_compressed(
        output_dir / "representations.npz",
        embedding=embeddings,
        label=labels,
        prediction=predicted,
    )
    write_json(output_dir / "history.json", history)
    write_json(output_dir / "metrics.json", final_metrics)
    plot_history(history, output_dir / "training_curves.pdf")
    if bool(config.save_model):
        _save_checkpoint(output_dir / "last.pt", total_epochs, final_metrics)
    LOGGER.info(
        "Finished in %.2f seconds; results saved to %s; best stability ARI=%.4f",
        elapsed,
        output_dir,
        best_stability,
    )
    return final_metrics
