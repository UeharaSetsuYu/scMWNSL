"""Paired-cell prototype transport for RNA and ADT or ATAC measurements."""
from __future__ import annotations

import logging

import torch
from torch import nn
import torch.nn.functional as F


class PrototypeFusion(nn.Module):
    """Learn two dictionaries with no assumption about their index correspondence."""

    def __init__(self, dims, width, slots=48, temperature=0.12, matching=True):
        super().__init__()
        if len(dims) != 2 or slots < 2 or temperature <= 0:
            raise ValueError("Expected two paired views, at least two slots and positive temperature")
        self.temperature = temperature
        self.matching = matching
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(size, 128), nn.LayerNorm(128), nn.GELU(),
                          nn.Linear(128, 64), nn.LayerNorm(64)) for size in dims
        )
        self.fusion = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.GELU(),
                                    nn.Linear(128, width, bias=False))
        self.decoders = nn.ModuleList(
            nn.Sequential(nn.Linear(width + 8, 64), nn.GELU(), nn.Linear(64, size))
            for size in dims
        )
        self.private = nn.ModuleList(nn.Linear(64, 8) for _ in dims)
        self.banks = nn.ParameterList(nn.Parameter(torch.randn(slots, 64) / 8) for _ in dims)
        self.register_buffer("rna_to_adt", torch.full((slots, slots), 1.0 / slots))
        self.register_buffer("adt_to_rna", torch.full((slots, slots), 1.0 / slots))

    def encode(self, views):
        features = [encoder(view) for encoder, view in zip(self.encoders, views)]
        assignments = [
            (F.normalize(feature, dim=1) @ F.normalize(bank, dim=1).T / self.temperature).softmax(1)
            for feature, bank in zip(features, self.banks)
        ]
        return features, assignments

    @staticmethod
    def transitions(assignments):
        rna, adt = assignments
        overlap = rna.T @ adt
        return F.normalize(overlap, p=1, dim=1), F.normalize(overlap.T, p=1, dim=1)

    @torch.no_grad()
    def calibrate(self, views):
        forward, reverse = self.transitions(self.encode(views)[1])
        self.rna_to_adt.copy_(forward)
        self.adt_to_rna.copy_(reverse)

    def forward(self, views, maps=None, cross=None):
        features, (rna, adt) = self.encode(views)
        if maps is None:
            maps = self.transitions((rna, adt)) if self.training else (self.rna_to_adt, self.adt_to_rna)
        forward, reverse = maps
        use_match = self.matching if cross is None else cross
        if use_match:
            consensus = ((rna + adt @ reverse) / 2, (adt + rna @ forward) / 2)
        else:
            consensus = (rna, adt)
        blocks = []
        for feature, posterior, bank in zip(features, consensus, self.banks):
            context = posterior @ F.normalize(bank, dim=1)
            blocks.append(feature + F.layer_norm(context, (64,)))
        code = self.fusion(torch.cat(blocks, dim=1))
        return code, features, (rna, adt), consensus, maps

    def reconstruct(self, code, features):
        return [decoder(torch.cat((code, private(feature)), dim=1))
                for decoder, private, feature in zip(self.decoders, self.private, features)]

    def embed(self, *views):
        return F.normalize(self(views)[0], dim=1)


def cycle_loss(maps):
    forward, reverse = maps
    return -0.5 * ((forward @ reverse).diagonal().clamp_min(1e-8).log().mean()
                   + (reverse @ forward).diagonal().clamp_min(1e-8).log().mean())


def local_prior(dataset, device, neighbors=20, rna_weight=0.7, atac_graph=None, depth_threshold=0.5):
    """Fixed, label-free paired neighborhoods. No graph is needed after training."""
    count = len(dataset)
    neighbors = min(neighbors, count - 1)
    if atac_graph == "lsi":
        second = dataset.x2.to(device)
    else:
        second = dataset.raw2.to(device).log1p()
        second = second - second.mean(1, keepdim=True)
    affinity = torch.zeros(count, count, device=device)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(42)
        for values, width, weight in ((dataset.x1.to(device), 60, rna_weight),
                                      (second, 30, 1 - rna_weight)):
            lsi = values is second and atac_graph == "lsi"
            if not lsi:
                values = values - values.mean(0)
            rank = min(width + 12, *values.shape)
            _, _, axes = torch.pca_lowrank(values, q=rank, center=False, niter=6)
            skip = 0
            if lsi:
                depth = dataset.sf2.flatten().to(device)
                component = values @ axes[:, 0]
                corr = F.cosine_similarity(component - component.mean(), depth - depth.mean(), dim=0)
                skip = int(rank > 1 and abs(corr.item()) > depth_threshold)
                logging.getLogger("scMWA").info("LSI depth r=%.4f, drop first=%s", corr.item(), bool(skip))
            coords = F.normalize(values @ axes[:, skip:skip + width], dim=1)
            distance = torch.cdist(coords, coords)
            distance.fill_diagonal_(float("inf"))
            nearest, index = distance.topk(neighbors, largest=False)
            scale = nearest[:, -1].clamp_min(1e-7)
            kernel = (-nearest.square() / (scale[:, None] * scale[index])).exp()
            directed = torch.zeros_like(affinity).scatter_(1, index, kernel)
            affinity.add_(directed + directed.T, alpha=weight * 0.5)
    degree = affinity.sum(1).clamp_min(1e-8).rsqrt()
    return degree[:, None] * affinity * degree[None, :]


def neighborhood_loss(code, prior):
    moment = code.T @ code / len(code)
    identity = torch.eye(code.shape[1], device=code.device)
    factor = torch.linalg.cholesky(moment + 1e-5 * identity)
    white = code @ torch.linalg.solve_triangular(factor, identity, upper=False).T
    return 1 - (white * (prior @ white)).mean()


def spread(code):
    centered = code - code.mean(0)
    cov = centered.T @ centered / (len(code) - 1)
    diag = cov.diagonal()
    return F.relu(1 - (diag + 1e-4).sqrt()).mean() + 0.04 * (
        cov.square().sum() - diag.square().sum()) / code.shape[1]


def corrupt(views, atac_rate=None):
    rates = (0.15, 0.05 if atac_rate is None else atac_rate)
    values = (-5., -5. if atac_rate is None else -1.)
    masks = [torch.rand_like(view) < rate for view, rate in zip(views, rates)]
    return [v.masked_fill(m, value) for v, m, value in zip(views, masks, values)], masks


def masked_peak_loss(logits, target, mask, positive_weight):
    if positive_weight is None:
        return ((logits - target).square() * mask).sum() / mask.sum().clamp_min(1)
    loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=positive_weight, reduction="none")
    mass = mask.sum() + (positive_weight - 1) * (target * mask).sum()
    return (loss * mask).sum() / mass.clamp_min(1)


def objective(model, views, prior, progress, cycle_weight, *, atac_target=None,
              atac_rate=0.2, positive_weight=None, details=False):
    clean, _, _, _, maps = model(views)
    rate = None if atac_target is None else atac_rate
    noisy, masks = corrupt(views, rate)
    first, parts, _, _, _ = model(noisy, maps)
    reconstructed = model.reconstruct(first, parts)
    rna = ((reconstructed[0] - views[0]).square() * masks[0]).mean() / 0.15
    if atac_target is None:
        other = ((reconstructed[1] - views[1]).square() * masks[1]).mean() / 0.05
    else:
        other = masked_peak_loss(reconstructed[1], atac_target, masks[1], positive_weight)
    reconstruction = (rna + other) / 2
    local = neighborhood_loss(clean, prior) if prior is not None else clean.new_zeros(())
    cycle = cycle_loss(maps)
    regularizer = clean.new_zeros(())
    if progress > 0:
        second = model(corrupt(views, rate)[0], maps)[0]
        regularizer = F.mse_loss(first, second) + 0.5 * (spread(first) + spread(second))
    loss = ((1 - 0.88 * progress) * local + (0.05 + 0.65 * progress) * reconstruction
            + 0.7 * progress * regularizer + cycle_weight * cycle)
    stats = [loss, local, reconstruction, regularizer, cycle]
    if details:
        stats.extend([rna, other])
    return loss, torch.stack(stats).detach()
