"""Multi-view model with shared/private encoders and adversarial view invariance.

The forward pass exposes the tensors needed by a custom trainer:
- per-view shared and private representations
- per-view reconstruction parameters
- view-discriminator logits computed through a gradient reversal layer
- optional shared-base / view-offset prototypes and assignment probabilities
- a fused embedding with gated view blocks and a Transformer context block

Prototype parameters are initialized from config.num_clusters / config.n_clusters when
available. Otherwise fit_my should call model.initialize_prototypes(bundle.n_classes)
before constructing its optimizer.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn


def _activation(name: str) -> nn.Module:
    activations: dict[str, type[nn.Module]] = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "prelu": nn.PReLU,
        "gelu": nn.GELU,
        "leakyrelu": nn.LeakyReLU,
        "elu": nn.ELU,
    }
    key = name.lower().replace("_", "")
    if key not in activations:
        raise ValueError(f"Unsupported activation: {name!r}")
    return activations[key]()


def _view_specs(value: Any, n_views: int, name: str) -> list[list[int]]:
    """Expand one shared layer specification or validate one specification per view."""
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ValueError(f"{name} must be a non-empty list")

    first = value[0]
    if isinstance(first, (list, tuple)):
        specs = [[int(dim) for dim in spec] for spec in value]
        if len(specs) == 1 and n_views > 1:
            specs = [specs[0].copy() for _ in range(n_views)]
        elif len(specs) != n_views:
            raise ValueError(f"{name} must contain one specification per view ({n_views})")
    else:
        shared_spec = [int(dim) for dim in value]
        specs = [shared_spec.copy() for _ in range(n_views)]

    if any(not spec or any(dim <= 0 for dim in spec) for spec in specs):
        raise ValueError(f"Every {name} specification must contain positive dimensions")
    return specs


class MLPEncoder(nn.Module):
    """MLP encoder; normalization, activation, and dropout are used on hidden layers."""

    def __init__(
        self,
        dimensions: Sequence[int],
        activation: str = "ReLU",
        batch_norm: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if len(dimensions) < 2:
            raise ValueError("An encoder needs at least an input and output dimension")

        layers: list[nn.Module] = []
        for index, (input_dim, output_dim) in enumerate(zip(dimensions[:-1], dimensions[1:])):
            layers.append(nn.Linear(input_dim, output_dim))
            if index < len(dimensions) - 2:
                if batch_norm:
                    layers.append(nn.BatchNorm1d(output_dim))
                layers.append(_activation(activation))
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class DenseDecoder(nn.Module):
    """Dense decoder for continuous or preprocessed multi-view features."""

    def __init__(
        self,
        dimensions: Sequence[int],
        activation: str = "ReLU",
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        if len(dimensions) < 2:
            raise ValueError("A decoder needs at least an input and output dimension")

        layers: list[nn.Module] = []
        for index, (input_dim, output_dim) in enumerate(zip(dimensions[:-1], dimensions[1:])):
            layers.append(nn.Linear(input_dim, output_dim))
            if index < len(dimensions) - 2:
                if batch_norm:
                    layers.append(nn.BatchNorm1d(output_dim))
                layers.append(_activation(activation))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class CountDecoder(nn.Module):
    """Distribution decoder for RNA/ADT (ZINB) and ATAC (Poisson) counts."""

    def __init__(
        self,
        dimensions: Sequence[int],
        output_dim: int,
        data_type: str,
        activation: str = "ReLU",
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        self.data_type = data_type.upper()
        if self.data_type not in {"RNA", "ADT", "ATAC"}:
            raise ValueError(f"Unsupported modality type: {data_type!r}")
        if len(dimensions) < 1:
            raise ValueError("A count decoder needs an input dimension")

        layers: list[nn.Module] = []
        for index, (input_dim, hidden_dim) in enumerate(zip(dimensions[:-1], dimensions[1:])):
            layers.append(nn.Linear(input_dim, hidden_dim))
            if index < len(dimensions) - 2:
                if batch_norm:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(_activation(activation))
        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()
        final_dim = int(dimensions[-1])
        self.mean = nn.Linear(final_dim, output_dim)

        if self.data_type in {"RNA", "ADT"}:
            self.dispersion = nn.Sequential(nn.Linear(final_dim, output_dim), nn.Softplus())
            self.dropout_probability = nn.Sequential(nn.Linear(final_dim, output_dim), nn.Sigmoid())
        else:
            self.dispersion = None
            self.dropout_probability = None

    def forward(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        hidden = self.backbone(inputs)
        mean_logits = self.mean(hidden).clamp(min=-11.5, max=13.8)
        mean = torch.exp(mean_logits)
        if self.data_type == "ATAC":
            return mean, None, None

        dispersion = torch.clamp(self.dispersion(hidden), 1e-4, 1e4)
        dropout_probability = self.dropout_probability(hidden)
        return mean, dispersion, dropout_probability


class _GradientReversalFunction(torch.autograd.Function):
    """Identity in the forward pass and a sign-reversed gradient in the backward pass."""

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.scale * gradient, None


class GradientReversal(nn.Module):
    """Gradient reversal layer (GRL) used before the view discriminator."""

    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.scale = float(scale)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFunction.apply(inputs, self.scale)


class FusionBackbone(nn.Module):
    """V-view shared/private encoders, adversarial view head, and Transformer fusion."""

    def __init__(
        self,
        config: Any,
        input_dims: Sequence[int],
        modality_types: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        self.input_dims = tuple(int(dim) for dim in input_dims)
        self.num_views = len(self.input_dims)
        if self.num_views < 2 or any(dim <= 0 for dim in self.input_dims):
            raise ValueError("At least two views with positive feature dimensions are required")

        encoder_specs = _view_specs(config.encoder_dim, self.num_views, "encoder_dim")
        latent_dims = [spec[-1] for spec in encoder_specs]
        if len(set(latent_dims)) != 1:
            raise ValueError("All view encoders must have the same output dimension")
        self.latent_dim = latent_dims[0]

        default_shared = max(1, self.latent_dim // 2)
        self.shared_dim = int(getattr(config, "shared_dim", default_shared))
        default_private = self.latent_dim - self.shared_dim
        self.private_dim = int(getattr(config, "private_dim", default_private))
        if self.shared_dim <= 0 or self.private_dim <= 0:
            raise ValueError("shared_dim and private_dim must both be positive")

        activation = getattr(config, "activation", "ReLU")
        batch_norm = bool(getattr(config, "batch_norm", True))
        dropout = float(getattr(config, "dropout", 0.0))
        self.encoders = nn.ModuleList(
            [
                MLPEncoder(
                    [self.input_dims[index], *encoder_specs[index]],
                    activation,
                    batch_norm,
                    dropout,
                )
                for index in range(self.num_views)
            ]
        )
        self.shared_heads = nn.ModuleList(
            [nn.Linear(self.latent_dim, self.shared_dim) for _ in range(self.num_views)]
        )
        self.private_heads = nn.ModuleList(
            [nn.Linear(self.latent_dim, self.private_dim) for _ in range(self.num_views)]
        )

        noise_stds = getattr(config, "noise_stds", None)
        if noise_stds is None:
            noise_stds = [
                float(getattr(config, "sigma1", 0.0)),
                float(getattr(config, "sigma2", 0.0)),
            ]
            noise_stds.extend([0.0] * max(0, self.num_views - len(noise_stds)))
        if len(noise_stds) != self.num_views:
            raise ValueError("noise_stds must contain one value per view")
        self.noise_stds = tuple(float(value) for value in noise_stds)

        self.num_chunks = int(getattr(config, "num_chunks", 1))
        if self.num_chunks <= 0 or self.shared_dim % self.num_chunks != 0:
            raise ValueError("shared_dim must be divisible by a positive num_chunks value")
        self.chunk_dim = self.shared_dim // self.num_chunks
        self.cls_projector = nn.Sequential(
            nn.Linear(self.num_views * self.shared_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, self.chunk_dim),
        )

        n_heads = int(getattr(config, "n_heads", 1))
        if self.chunk_dim % n_heads != 0:
            raise ValueError("shared_dim / num_chunks must be divisible by n_heads")
        layer = nn.TransformerEncoderLayer(
            d_model=self.chunk_dim,
            nhead=n_heads,
            dim_feedforward=int(getattr(config, "transformer_ff_dim", 2048)),
            dropout=float(getattr(config, "attention_dropout", 0.1)),
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=int(getattr(config, "transformer_layers", 1)),
            enable_nested_tensor=False,
        )
        self.fusion_projector = nn.Sequential(
            nn.Linear(self.chunk_dim, self.shared_dim),
            nn.LayerNorm(self.shared_dim),
        )

        discriminator_hidden = int(
            getattr(config, "discriminator_hidden_dim", max(128, self.shared_dim))
        )
        self.grl = GradientReversal(float(getattr(config, "grl_lambda", 1.0)))
        self.view_discriminator = nn.Sequential(
            nn.Linear(self.shared_dim, discriminator_hidden),
            nn.LayerNorm(discriminator_hidden),
            nn.LeakyReLU(0.2),
            nn.Dropout(float(getattr(config, "discriminator_dropout", 0.0))),
            nn.Linear(discriminator_hidden, self.num_views),
        )

        self.prototype_temperature = float(getattr(config, "prototype_temperature", 0.1))
        if self.prototype_temperature <= 0:
            raise ValueError("prototype_temperature must be positive")
        self.register_parameter("shared_prototypes", None)
        self.register_parameter("prototype_offsets", None)
        n_prototypes = int(
            getattr(
                config,
                "num_clusters",
                getattr(config, "n_clusters", getattr(config, "n_classes", 0)),
            )
        )
        if n_prototypes > 0:
            self.initialize_prototypes(n_prototypes)

        self.fusion_gate = nn.Linear(self.chunk_dim, 1, bias=False)
        nn.init.zeros_(self.fusion_gate.weight)
        self.fusion_context_mix = 0.25
        self.register_buffer("_fusion_version", torch.tensor(1))
        self.residual_fusion = True
        self.graph_view_heads: nn.ModuleList | None = None
        self.graph_head: nn.Sequential | None = None
        self.neural_view_heads: nn.ModuleList | None = None
        self.neural_fusion: nn.Sequential | None = None
        self.neural_decoders: nn.ModuleList | None = None
        self.spectral_view_heads: nn.ModuleList | None = None
        self.spectral_head: nn.Sequential | None = None
        self.register_buffer("spectral_whitener", None)

    def initialize_spectral_fusion(self, width: int) -> None:
        if self.spectral_head is not None:
            if self.spectral_head[-1].out_features != width:
                raise ValueError("Spectral fusion width changed")
            return
        device = self.shared_prototypes.device
        hidden = 2 * self.shared_dim
        self.spectral_view_heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(size, hidden), nn.LayerNorm(hidden), nn.GELU(),
                           nn.Linear(hidden, self.shared_dim), nn.LayerNorm(self.shared_dim))
             for size in self.input_dims]
        ).to(device)
        self.spectral_head = nn.Sequential(
            nn.Linear(self.num_views * self.shared_dim, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, width, bias=False),
        ).to(device)
        self.spectral_whitener = torch.eye(width, device=device)

    def spectral_codes(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        """Pointwise network used to learn the low-energy spectral coordinates."""
        blocks = [head(view) for head, view in zip(self.spectral_view_heads, inputs)]
        return self.spectral_head(torch.cat(blocks, dim=-1))

    def initialize_neural_fusion(self, width: int = 32) -> None:
        """Create the representation trained directly on paired observations."""
        if self.neural_fusion is not None:
            return
        if width < 2:
            raise ValueError("neural_fusion_width must be at least two")
        device = self.shared_prototypes.device
        hidden = 2 * self.shared_dim
        self.neural_view_heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(size, hidden), nn.LayerNorm(hidden),
                           nn.GELU(), nn.Linear(hidden, width))
             for size in self.input_dims]
        ).to(device)
        fused_width = (self.num_views + 1) * self.shared_dim if self.residual_fusion else self.shared_dim
        self.neural_fusion = nn.Sequential(
            nn.Linear(self.num_views * width + fused_width, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, width),
        ).to(device)
        self.neural_decoders = nn.ModuleList(
            [nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, size))
             for size in self.input_dims]
        ).to(device)

    def _neural_codes(
        self, inputs: list[torch.Tensor], fused: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        if self.neural_fusion is None or self.neural_view_heads is None:
            return [], None
        views = [head(view) for head, view in zip(self.neural_view_heads, inputs)]
        normalized = [F.normalize(value, dim=-1) for value in views]
        contextual = self.neural_fusion(torch.cat(
            [*(value * value.shape[-1] ** 0.5 for value in normalized),
             F.normalize(fused, dim=-1) * fused.shape[-1] ** 0.5], dim=1,
        ))
        return views, contextual + torch.stack(views).mean(dim=0)

    def initialize_graph_head(self, n_clusters: int) -> None:
        """Train a predictor for the global, unsupervised graph partition."""
        if self.graph_head is not None:
            if self.graph_head[-1].out_features != n_clusters:
                raise ValueError("Graph head cluster count changed")
            return
        width = self.shared_dim
        device = self.shared_prototypes.device
        self.graph_view_heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(size, width), nn.LayerNorm(width), nn.GELU())
             for size in self.input_dims]
        ).to(device)
        fused_width = (self.num_views + 1) * width if self.residual_fusion else width
        self.graph_head = nn.Sequential(
            nn.Linear(self.num_views * width + fused_width, 2 * width),
            nn.LayerNorm(2 * width),
            nn.GELU(),
            nn.Linear(2 * width, n_clusters),
        ).to(device)

    def _graph_logits(self, inputs: list[torch.Tensor], fused: torch.Tensor) -> torch.Tensor | None:
        if self.graph_head is None or self.graph_view_heads is None:
            return None
        clean_codes = [head(view) for head, view in zip(self.graph_view_heads, inputs)]
        return self.graph_head(torch.cat([*clean_codes, fused], dim=-1))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Keep original embedding semantics when loading a pre-fusion checkpoint."""
        version = state_dict.get("_fusion_version")
        self.residual_fusion = version is not None and bool(version.item())
        if version is None:
            state_dict = state_dict.copy()
            state_dict["_fusion_version"] = torch.zeros_like(self._fusion_version)
            state_dict["fusion_gate.weight"] = self.fusion_gate.weight.detach()
        self.fusion_gate.requires_grad_(self.residual_fusion)
        if self.shared_prototypes is None and "shared_prototypes" in state_dict:
            self.initialize_prototypes(state_dict["shared_prototypes"].shape[0])
        if "graph_head.3.weight" in state_dict:
            self.initialize_graph_head(state_dict["graph_head.3.weight"].shape[0])
        if "neural_fusion.3.weight" in state_dict:
            self.initialize_neural_fusion(state_dict["neural_fusion.3.weight"].shape[0])
        if "spectral_head.3.weight" in state_dict:
            self.initialize_spectral_fusion(state_dict["spectral_head.3.weight"].shape[0])
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def initialize_prototypes(self, n_clusters: int) -> None:
        """Create a shared prototype bank and small per-view prototype offsets.

        Call this before creating the optimizer when the cluster count is not
        present in the configuration. A common base gives prototype index k the
        same initial meaning in every view; offsets allow view-specific geometry.
        """
        if n_clusters <= 0:
            raise ValueError("n_clusters must be positive")
        device = self.encoders[0].network[0].weight.device
        base = torch.empty(n_clusters, self.shared_dim, device=device)
        nn.init.xavier_uniform_(base)
        offsets = torch.zeros(self.num_views, n_clusters, self.shared_dim, device=device)
        self.shared_prototypes = nn.Parameter(F.normalize(base, dim=-1))
        self.prototype_offsets = nn.Parameter(offsets)

    def _coerce_views(self, views: tuple[Any, ...]) -> list[torch.Tensor]:
        if len(views) == 1 and isinstance(views[0], (list, tuple)):
            values = list(views[0])
        else:
            values = list(views)
        if len(values) != self.num_views:
            raise ValueError(f"Expected {self.num_views} views, received {len(values)}")
        for index, (value, feature_dim) in enumerate(zip(values, self.input_dims)):
            if not torch.is_tensor(value) or value.ndim != 2:
                raise ValueError(f"View {index} must be a 2D tensor [batch, features]")
            if value.shape[1] != feature_dim:
                raise ValueError(
                    f"View {index} has {value.shape[1]} features; expected {feature_dim}"
                )
        batch_sizes = {value.shape[0] for value in values}
        if len(batch_sizes) != 1:
            raise ValueError("All views in a batch must contain the same number of samples")
        return values

    def _encode_views(
        self, inputs: list[torch.Tensor], add_noise: bool
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        if add_noise:
            inputs = [
                value + torch.randn_like(value) * self.noise_stds[index]
                for index, value in enumerate(inputs)
            ]

        encoded = [encoder(value) for encoder, value in zip(self.encoders, inputs)]
        shared = [
            head(value) for head, value in zip(self.shared_heads, encoded)
        ]
        private = [
            head(value) for head, value in zip(self.private_heads, encoded)
        ]

        batch_size = inputs[0].shape[0]
        tokens = [
            value.reshape(batch_size, self.num_chunks, self.chunk_dim)
            for value in shared
        ]
        cls_token = self.cls_projector(torch.cat(shared, dim=1)).unsqueeze(1)
        sequence = torch.cat([cls_token, *tokens], dim=1)
        attended = self.transformer(sequence)
        context = self.fusion_projector(attended[:, 0, :])
        if not self.residual_fusion:
            return shared, private, context

        # Pool the attended chunks of each view before assigning its sample weight.
        view_context = attended[:, 1:].reshape(
            batch_size, self.num_views, self.num_chunks, self.chunk_dim
        ).mean(dim=2)
        attention_weights = self.fusion_gate(view_context).squeeze(-1).softmax(dim=1)
        view_weights = 0.75 / self.num_views + 0.25 * attention_weights
        view_codes = F.normalize(torch.stack(shared, dim=1), dim=-1)
        view_blocks = view_codes * ((1.0 - self.fusion_context_mix) * view_weights).sqrt().unsqueeze(-1)
        context_block = self.fusion_context_mix ** 0.5 * F.normalize(context, dim=-1)
        fused = torch.cat([view_blocks.flatten(1), context_block], dim=-1)
        return shared, private, fused


class My_model(FusionBackbone):
    """Multi-view model with shared/private branches and GRL-based view confusion."""

    def __init__(
        self,
        config: Any,
        input_dims: Sequence[int],
        modality_types: Sequence[str] | None = None,
    ) -> None:
        super().__init__(config, input_dims, modality_types)
        self.dataset_type = str(getattr(config, "dataset_type", "multi_omics")).lower()
        decoder_specs = _view_specs(
            getattr(config, "decoder_dim", [[self.latent_dim]]),
            self.num_views,
            "decoder_dim",
        )
        decoder_input_dim = self.shared_dim + self.private_dim
        activation = getattr(config, "activation", "ReLU")
        batch_norm = bool(getattr(config, "batch_norm", True))

        self.modality_types: tuple[str, ...] | None = None
        if self.dataset_type.replace("-", "_") == "multi_omics":
            if modality_types is None:
                modality_types = getattr(config, "data_type", None)
            if modality_types is None or len(modality_types) != self.num_views:
                raise ValueError("Multi-omics models require one modality type per view")
            self.modality_types = tuple(str(value).upper() for value in modality_types)

        self.decoders = nn.ModuleList()
        for index, spec in enumerate(decoder_specs):
            # Existing configs start decoder_dim with the encoder latent width;
            # the actual decoder input is the concatenated shared/private code.
            hidden_dims = spec[1:] if spec[0] == self.latent_dim else spec
            decoder_dims = [decoder_input_dim, *hidden_dims]
            if self.dataset_type.replace("-", "_") == "multi_omics":
                self.decoders.append(
                    CountDecoder(
                        decoder_dims,
                        self.input_dims[index],
                        self.modality_types[index],
                        activation,
                        batch_norm,
                    )
                )
            elif self.dataset_type.replace("-", "_") == "multi_view":
                self.decoders.append(
                    DenseDecoder(
                        [*decoder_dims, self.input_dims[index]],
                        activation,
                        batch_norm,
                    )
                )
            else:
                raise ValueError(f"Unsupported dataset_type: {self.dataset_type!r}")

    def forward(
        self, *views: Any, add_noise: bool | None = None
    ) -> dict[str, Any]:
        inputs = self._coerce_views(views)
        if add_noise is None:
            add_noise = self.training
        shared, private, fused = self._encode_views(inputs, bool(add_noise))

        # Each row corresponds to one view's shared code; the discriminator
        # predicts the source-view index. GRL reverses only the encoder gradient.
        view_logits = torch.stack(
            [self.view_discriminator(self.grl(value)) for value in shared], dim=1
        )
        reconstructions = [
            decoder(torch.cat((shared_value, private_value), dim=1))
            for decoder, shared_value, private_value in zip(
                self.decoders, shared, private
            )
        ]

        cluster_assignments = None
        prototype_centers = None
        fused_assignments = None
        if self.shared_prototypes is not None:
            base = F.normalize(self.shared_prototypes, dim=-1)
            prototype_centers = F.normalize(
                base.unsqueeze(0) + self.prototype_offsets, dim=-1
            )
            shared_stack = F.normalize(torch.stack(shared, dim=1), dim=-1)
            logits = torch.einsum("bvd,vkd->bvk", shared_stack, prototype_centers)
            cluster_assignments = torch.softmax(
                logits / self.prototype_temperature, dim=-1
            )
            if self.residual_fusion:
                # Give the concatenated embedding and its prototypes the same block layout.
                view_bank = prototype_centers.transpose(0, 1).flatten(1)
                view_bank = ((1.0 - self.fusion_context_mix) / self.num_views) ** 0.5 * view_bank
                context_bank = self.fusion_context_mix ** 0.5 * base
                fused_bank = torch.cat([view_bank, context_bank], dim=-1)
            else:
                fused_bank = base
            fused_logits = F.normalize(fused, dim=-1) @ fused_bank.T
            fused_assignments = torch.softmax(
                fused_logits / self.prototype_temperature, dim=-1
            )

        graph_logits = self._graph_logits(inputs, fused)
        neural_views, neural_fused = self._neural_codes(inputs, fused)
        neural_reconstructions = (
            [decoder(neural_fused) for decoder in self.neural_decoders]
            if neural_fused is not None else []
        )
        return {
            "neural_views": neural_views,
            "neural_fused": neural_fused,
            "neural_reconstructions": neural_reconstructions,
            "embedding": fused,
            "graph_logits": graph_logits,
            "fused_embedding": fused,
            "fused_prototype_centers": fused_bank if self.shared_prototypes is not None else None,
            "shared_representations": shared,
            "private_representations": private,
            "view_embeddings": torch.stack(shared, dim=1),
            "view_logits": view_logits,
            "reconstructions": reconstructions,
            "prototype_base": self.shared_prototypes,
            "prototype_centers": prototype_centers,
            "cluster_assignments": cluster_assignments,
            "fused_assignments": fused_assignments,
        }

    def embed(self, *views: Any) -> torch.Tensor:
        """Extract the learned clustering representation without training noise."""
        inputs = self._coerce_views(views)
        if self.spectral_head is not None:
            return F.normalize(self.spectral_codes(inputs) @ self.spectral_whitener, dim=-1)
        _, _, fused = self._encode_views(inputs, add_noise=False)
        _, neural_fused = self._neural_codes(inputs, fused)
        if neural_fused is not None:
            return torch.cat(
                [0.85 ** 0.5 * F.normalize(neural_fused, dim=-1),
                 0.15 ** 0.5 * F.normalize(fused, dim=-1)],
                dim=-1,
            )
        graph_logits = self._graph_logits(inputs, fused)
        if graph_logits is None:
            return fused
        graph_codes = F.normalize(graph_logits.softmax(dim=-1), dim=-1)
        return torch.cat(
            [0.98 ** 0.5 * graph_codes, 0.02 ** 0.5 * F.normalize(fused, dim=-1)],
            dim=-1,
        )


def build_model_Mymodel(
    config: Any,
    input_dims: Sequence[int],
    modality_types: Sequence[str] | None = None,
) -> My_model:
    """Factory kept under the name already used by the project CLI."""
    return My_model(config, input_dims, modality_types)
