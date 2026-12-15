"""Paired-cell prototype transport for RNA and surface-protein measurements."""
from __future__ import annotations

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


def local_prior(dataset, device, neighbors=20, rna_weight=0.7):
    """Fixed, label-free paired neighborhoods. No graph is needed after training."""
    count = len(dataset)
    neighbors = min(neighbors, count - 1)
    adt = dataset.raw2.to(device).log1p()
    adt = adt - adt.mean(1, keepdim=True)
    affinity = torch.zeros(count, count, device=device)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(42)
        for values, width, weight in ((dataset.x1.to(device), 60, rna_weight),
                                      (adt, 30, 1 - rna_weight)):
            values = values - values.mean(0)
            rank = min(width + 12, *values.shape)
            _, _, axes = torch.pca_lowrank(values, q=rank, center=False, niter=6)
            coords = F.normalize(values @ axes[:, :width], dim=1)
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


def corrupt(views):
    masks = [torch.rand_like(view) < rate for view, rate in zip(views, (0.15, 0.05))]
    return [view.masked_fill(mask, -5.) for view, mask in zip(views, masks)], masks


def objective(model, views, prior, progress, cycle_weight):
    clean, _, _, _, maps = model(views)
    noisy, masks = corrupt(views)
    first, parts, _, _, _ = model(noisy, maps)
    reconstructed = model.reconstruct(first, parts)
    reconstruction = sum(((estimate - target).square() * mask).mean() / rate
                         for estimate, target, mask, rate in zip(reconstructed, views, masks, (0.15, 0.05))) / 2
    local = neighborhood_loss(clean, prior) if prior is not None else clean.new_zeros(())
    cycle = cycle_loss(maps)
    regularizer = clean.new_zeros(())
    if progress > 0:
        second = model(corrupt(views)[0], maps)[0]
        regularizer = F.mse_loss(first, second) + 0.5 * (spread(first) + spread(second))
    loss = ((1 - 0.88 * progress) * local + (0.05 + 0.65 * progress) * reconstruction
            + 0.7 * progress * regularizer + cycle_weight * cycle)
    return loss, torch.stack([loss, local, reconstruction, regularizer, cycle]).detach()
