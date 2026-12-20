"""Training, checkpointing and interpretation for paired prototype fusion."""
from __future__ import annotations

from copy import deepcopy
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from .metrics import clustering_scores, format_scores
from .prototype import PrototypeFusion, local_prior, objective
from .utils import plot_history, write_json

LOGGER = logging.getLogger("scMWA")


def build_prototype(config, bundle):
    if tuple(str(value).upper() for value in (bundle.modality_types or ())) not in {("RNA", "ADT"), ("RNA", "ATAC")}:
        raise ValueError("PrototypeFusion requires row-paired RNA + ADT or RNA + ATAC inputs in this order")
    if not getattr(config, "views_are_paired", True) or not 1 < bundle.n_classes < len(bundle.dataset):
        raise ValueError("Require paired views with 1 < K < N")
    return PrototypeFusion(bundle.input_dims, bundle.n_classes,
                           int(getattr(config, "prototype_slots", 48)),
                           float(getattr(config, "prototype_temperature", 0.12)),
                           bool(getattr(config, "prototype_matching", True)))


def cluster(features, count, seed, n_init):
    return KMeans(n_clusters=count, n_init=n_init, random_state=seed).fit_predict(features)


@torch.no_grad()
def measure(model, views, labels, seed, n_init):
    model.calibrate(views)
    embedding = model.embed(*views).cpu().numpy()
    count = len(np.unique(labels))
    predicted = cluster(embedding, count, seed, n_init)
    scores = clustering_scores(labels, predicted, embedding)
    stability = []
    for idx in range(3):
        generator = torch.Generator(device=views[0].device).manual_seed(seed + 1009 + 9176 * idx)
        perturbed = [view + 0.05 * view.std(0, unbiased=False).clamp_min(1e-6) *
                     torch.randn(view.shape, device=view.device, generator=generator) for view in views]
        noisy = model.embed(*perturbed).cpu().numpy()
        stability.append(adjusted_rand_score(predicted, cluster(noisy, count, seed + idx + 1, n_init)))
    return scores, float(np.mean(stability)), embedding, predicted


@torch.no_grad()
def export_explanations(model, bundle, views, folder, prediction):
    _, _, assignments, consensus, maps = model(views)
    arrays = {"prediction": prediction}
    for idx, name in enumerate(("rna", bundle.modality_types[1].lower())):
        value_key = "mean_tfidf" if name == "atac" else "mean_z"
        raw = getattr(bundle.dataset, f"raw{idx+1}").numpy()
        names = bundle.feature_names[idx] if bundle.feature_names else [str(j) for j in range(raw.shape[1])]
        membership = consensus[idx].cpu().numpy()
        arrays[name + "_local"] = assignments[idx].cpu().numpy()
        arrays[name + "_consensus"] = membership
        arrays[name + "_to_other"] = maps[idx].cpu().numpy()
        arrays[name + "_features"] = np.asarray(names, dtype=str)
        values = views[idx].cpu().numpy()
        mass = membership.sum(0).clip(min=1e-8)
        mean = (membership.T @ values) / mass[:, None]
        detection = (membership.T @ (raw > 0).astype(np.float32)) / mass[:, None]
        arrays[f"{name}_{value_key}"] = mean
        arrays[name + "_detected"] = detection
        rows = []
        for slot, profile in enumerate(mean):
            links = arrays[name + "_to_other"][slot]
            top = np.argsort(-profile)[:10]
            rows.append(dict(slot=slot, mass=float(mass[slot]), partner=int(links.argmax()),
                             partner_probability=float(links.max()),
                             markers=[{"name": str(names[col]), value_key: float(profile[col]),
                                       "detection": float(detection[slot, col])} for col in top]))
        write_json(folder / f"{name}_profiles.json", rows)
    np.savez_compressed(folder / "prototype_evidence.npz", **arrays)


def fit_prototype(model, bundle, config, device, output_dir, seed, resume_path=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        return _train(model, bundle, config, device, output_dir, seed, resume_path)


def _train(model, bundle, config, device, folder, seed, resume):
    started = time.perf_counter()
    dataset = bundle.dataset
    views = (dataset.x1.to(device), dataset.x2.to(device))
    model.to(device)
    average = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, amsgrad=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=175, eta_min=1e-6)
    use_graph = bool(getattr(config, "prototype_prior", True))
    modality = bundle.modality_types[1].lower()
    atac = modality == "atac"
    options = {}
    if atac:
        target = dataset.raw2.to(device)
        positives = target.sum().clamp_min(1)
        weight = ((target.numel() - positives) / positives).sqrt().clamp(1, config.atac_weight_cap)
        options = dict(atac_target=target, atac_rate=config.atac_mask_rate,
                       positive_weight=weight if config.atac_loss == "wbce" else None)
        LOGGER.info("ATAC loss=%s pos_weight=%.4f mask=%.3f graph=%s", config.atac_loss,
                    weight.item() if options["positive_weight"] is not None else 1.,
                    config.atac_mask_rate, config.atac_graph if use_graph else "off")
    prior = local_prior(dataset, device, atac_graph=config.atac_graph if atac else None,
                        depth_threshold=getattr(config, "atac_depth_threshold", .5)) if use_graph else None
    start, history, best = 1, [], -float("inf")
    if resume:
        saved = torch.load(resume, map_location="cpu")
        if saved["run_seed"] != seed or saved["config"]["model_select"] != config.model_select:
            raise ValueError("Resume with the same model and seed")
        model.load_state_dict(saved["training_model_state_dict"])
        average.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        start, history, best = saved["epoch"] + 1, saved["history"], saved["best_stability"]
        if start > config.epochs:
            raise ValueError("Requested epochs already completed")
    LOGGER.info("PrototypeFusion | N=%d K=%d slots=%d prior=%s steps/epoch=4 | %s",
                len(dataset), bundle.n_classes, len(model.banks[0]), use_graph, device)
    fields = ("loss", "prior", "reconstruction", "vicreg", "cycle", "recon_rna", f"recon_{modality}")
    for epoch in range(start, config.epochs + 1):
        progress = (1 - math.cos(math.pi * min(1., max(0., (epoch-45)/95)))) / 2 if use_graph else 1.
        cycle_weight = float(getattr(config, "prototype_cycle", 0.008)) * min(1., epoch/60) if model.matching else 0.
        stats = []
        lr = optimizer.param_groups[0]["lr"]
        for _ in range(4):
            optimizer.zero_grad(set_to_none=True)
            loss, components = objective(model, views, prior, progress, cycle_weight, details=True, **options)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 0.01)
            stats.append(components)
        if epoch <= 175:
            scheduler.step()
        if epoch != 1 and epoch != config.epochs and epoch % config.print_every:
            continue
        values = torch.stack(stats).mean(0).cpu().tolist()
        scores, stability, embedding, prediction = measure(
            average, views, bundle.labels, seed, config.kmeans_n_init)
        improved = stability > best
        best = max(stability, best)
        record = dict(epoch=epoch, seed=seed, learning_rate=lr, progress=progress, cycle_weight=cycle_weight,
                      stability_ari=stability, best_stability=best,
                      **dict(zip(fields, values)), **scores)
        history.append(record)
        write_json(folder / "history.json", history)
        LOGGER.info("Epoch %d/%d | loss=%.4f prior=%.4f recon=%.4f vicreg=%.4f cycle=%.4f "
                    "rna=%.4f %s=%.4f lr=%.2e stability=%.4f | %s", epoch, config.epochs, *values[:6],
                    modality, values[6], lr, stability, format_scores(scores))
        if config.save_model:
            state = dict(epoch=epoch, run_seed=seed, config=vars(config).copy(), metrics=record,
                         history=history, best_stability=best, model_state_dict=average.state_dict(),
                         training_model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                         scheduler_state_dict=scheduler.state_dict(), rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
            torch.save(state, folder / "last.pt")
            if improved:
                torch.save(state, folder / "best.pt")
    export_explanations(average, bundle, views, folder, prediction)
    np.savez_compressed(folder / "representations.npz", embedding=embedding, label=bundle.labels, prediction=prediction)
    result = dict(record, training_seconds=time.perf_counter() - started)
    write_json(folder / "metrics.json", result)
    plot_history(history, folder / "training_curves.pdf")
    return result
