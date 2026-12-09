"""Mask-aware PCMG model."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _floor(x: Tensor, eps: float) -> float:
    return max(eps, torch.finfo(x.dtype).tiny)


def _signed_normalize(numerators: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """Apply signed-sum-plus-epsilon normalization."""
    denominator = numerators.sum(dim=-1, keepdim=True) + eps
    if torch.any(denominator == 0):
        raise FloatingPointError("signed fusion denominator is exactly zero")
    return numerators / denominator, denominator


def _zero_invalid(x: Tensor, mask: Tensor) -> Tensor:
    # masked_fill, unlike multiplication by zero, also removes padded NaNs.
    return x.masked_fill(~mask.unsqueeze(-1), 0)


def _masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    x = _zero_invalid(x, mask)
    count = mask.sum(dim=1, keepdim=True).clamp_min(1).to(x.dtype)
    return x.sum(dim=1) / count


def _masked_softmax(logits: Tensor, valid: Tensor, dim: int, eps: float) -> Tensor:
    """Return zeros, rather than NaNs, for entirely masked rows."""
    work = logits.float().masked_fill(~valid, torch.finfo(torch.float32).min)
    weights = torch.softmax(work, dim=dim).masked_fill(~valid, 0)
    weights = weights / weights.sum(dim=dim, keepdim=True).clamp_min(eps)
    return weights.to(logits.dtype)


def _shift(x: Tensor, mask: Tensor, delta: int) -> tuple[Tensor, Tensor]:
    """Positive delta delays features; boundaries are zero padded, never wrapped."""
    out, valid = torch.zeros_like(x), torch.zeros_like(mask)
    length = x.shape[1]
    if delta == 0:
        return x, mask
    if abs(delta) >= length:
        return out, valid
    if delta > 0:
        out[:, delta:] = x[:, :-delta]
        valid[:, delta:] = mask[:, :-delta]
    else:
        out[:, :delta] = x[:, -delta:]
        valid[:, :delta] = mask[:, -delta:]
    return out, valid


def _resize_valid(x: Tensor, mask: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
    """Interpolate ordered valid tokens independently for each batch member.

    Padding never enters interpolation. Internal missing tokens are omitted
    from this normalized fusion grid; absolute gap durations are not encoded
    by this helper. Attention and shift operations retain the original mask.
    """
    batch, _, channels = x.shape
    width = max(1, int(lengths.max().item()))
    result = x.new_zeros(batch, width, channels)
    result_mask = torch.zeros(batch, width, dtype=torch.bool, device=x.device)
    for b in range(batch):
        length = int(lengths[b].item())
        values = x[b, mask[b]]
        if length == 0 or values.shape[0] == 0:
            continue
        resized = F.interpolate(values.T.unsqueeze(0), size=length, mode="linear", align_corners=False)
        result[b, :length] = resized.squeeze(0).T
        result_mask[b, :length] = True
    return result, result_mask


def _query_on_source(query: Tensor, qmask: Tensor, smask: Tensor) -> Tensor:
    lengths = smask.sum(dim=1)
    resized, _ = _resize_valid(query, qmask, lengths)
    result = query.new_zeros(smask.shape[0], smask.shape[1], query.shape[-1])
    for b in range(query.shape[0]):
        count = int(lengths[b].item())
        if count:
            result[b, smask[b]] = resized[b, :count]
    return result


class _GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, strength: float) -> Tensor:
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
        return -ctx.strength * grad, None


def gradient_reverse(x: Tensor, strength: float = 1.0) -> Tensor:
    """Identity forward pass with a negative, scaled backward gradient."""
    return _GradientReverse.apply(x, float(strength))


class SoftTemporalShift(nn.Module):
    def __init__(self, channels: int, radius: int, eps: float, conditioned: bool = False):
        super().__init__()
        self.radius, self.eps, self.conditioned = radius, eps, conditioned
        self.selector = nn.Sequential(nn.Linear(channels * (2 if conditioned else 1), channels),
                                      nn.GELU(), nn.Linear(channels, 2 * radius + 1))
        nn.init.zeros_(self.selector[-1].weight)
        nn.init.zeros_(self.selector[-1].bias)

    def forward(self, x: Tensor, mask: Tensor, condition: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        features = torch.cat([condition, x], dim=-1) if self.conditioned else x
        logits = self.selector(features)
        offsets = tuple(range(-self.radius, self.radius + 1))
        shifted = [_shift(x, mask, delta) for delta in offsets]
        candidates = torch.stack([item[0] for item in shifted], dim=2)
        valid = torch.stack([item[1] for item in shifted], dim=2) & mask.unsqueeze(-1)
        weights = _masked_softmax(logits, valid, dim=-1, eps=self.eps)
        output = _zero_invalid((candidates * weights.unsqueeze(-1)).sum(dim=2), mask)
        offset_tensor = x.new_tensor(offsets)
        return output, {"weights": weights, "offsets": offset_tensor,
                        "expected_shift_tokens": (weights * offset_tensor).sum(dim=-1)}


class MaskedAttention(nn.Module):
    def __init__(self, channels: int, heads: int, dropout: float, eps: float,
                 max_relative_distance: int | None = None):
        super().__init__()
        self.heads, self.head_dim, self.eps = heads, channels // heads, eps
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(channels, channels) for _ in range(3))
        self.out_proj = nn.Linear(channels, channels)
        self.dropout = nn.Dropout(dropout)
        self.max_relative_distance = max_relative_distance
        self.relative_bias = (nn.Embedding(2 * max_relative_distance + 1, heads)
                              if max_relative_distance is not None else None)
        if self.relative_bias is not None:
            nn.init.zeros_(self.relative_bias.weight)

    @staticmethod
    def _positions(mask: Tensor) -> Tensor:
        ranks = (mask.long().cumsum(dim=1) - 1).clamp_min(0).float()
        denominator = (mask.sum(dim=1, keepdim=True) - 1).clamp_min(1)
        return ranks / denominator

    def forward(self, query: Tensor, source: Tensor, qmask: Tensor, smask: Tensor) -> tuple[Tensor, Tensor]:
        batch, tq, channels = query.shape
        ts = source.shape[1]
        reshape = lambda z: z.reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        q, k, v = reshape(self.q_proj(query)), reshape(self.k_proj(source)), reshape(self.v_proj(source))
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.relative_bias is not None:
            difference = self._positions(qmask).unsqueeze(-1) - self._positions(smask).unsqueeze(-2)
            bins = (difference * self.max_relative_distance).round().long()
            bins = bins.clamp(-self.max_relative_distance, self.max_relative_distance) + self.max_relative_distance
            logits = logits + self.relative_bias(bins).permute(0, 3, 1, 2).to(logits.dtype)
        valid = qmask[:, None, :, None] & smask[:, None, None, :]
        weights = _masked_softmax(logits, valid, dim=-1, eps=self.eps)
        mixed = (self.dropout(weights) @ v).transpose(1, 2).reshape(batch, tq, channels)
        output = self.out_proj(mixed)
        # An unavailable source must not contribute the output projection bias.
        valid_output = qmask & smask.any(dim=1, keepdim=True)
        return _zero_invalid(output, valid_output), weights


class TemporalMixer(nn.Module):
    def __init__(self, channels: int, heads: int, kernels: tuple[int, ...], dropout: float, eps: float):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.branches = nn.ModuleList(nn.Conv1d(channels, channels, kernel, padding=kernel // 2,
                                              groups=channels) for kernel in kernels)
        self.attention = MaskedAttention(channels, heads, dropout, eps)
        self.combine = nn.Sequential(nn.Linear(channels * (len(kernels) + 1), channels),
                                     nn.GELU(), nn.Dropout(dropout))

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        normalized = _zero_invalid(self.norm(x), mask)
        local = [_zero_invalid(branch(normalized.transpose(1, 2)).transpose(1, 2), mask)
                 for branch in self.branches]
        attention, _ = self.attention(normalized, normalized, mask, mask)
        return _zero_invalid(self.combine(torch.cat([*local, attention], dim=-1)), mask)


class ModalityEncoder(nn.Module):
    def __init__(self, input_channels: int, channels: int, stride: int, pool: int,
                 heads: int, kernels: tuple[int, ...], dropout: float, eps: float):
        super().__init__()
        self.stride, self.pool = stride, pool
        self.graph_logits = nn.Parameter(2 * torch.eye(input_channels))
        self.graph_projection = nn.Linear(input_channels, channels)
        self.tokenizer = nn.Conv1d(channels, channels, kernel_size=stride, stride=stride)
        self.norm = nn.LayerNorm(channels)
        self.mixer = TemporalMixer(channels, heads, kernels, dropout, eps)
        self.mixer_scale = nn.Parameter(torch.full((channels,), 1e-3))

    def forward(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        # Trim only globally trailing padding, without changing internal time indices.
        any_at_time = mask.any(dim=0)
        extent = int(torch.nonzero(any_at_time, as_tuple=False)[-1].item()) + 1 if any_at_time.any() else 1
        x, mask = _zero_invalid(x[:, :extent], mask[:, :extent]), mask[:, :extent]
        adjacency = self.graph_logits.softmax(dim=-1)
        mixed = (x + x @ adjacency.T) * .5
        x = _zero_invalid(self.graph_projection(mixed), mask)
        padding = (-x.shape[1]) % self.stride
        x = F.pad(x, (0, 0, 0, padding))
        mask = F.pad(mask, (0, padding), value=False)
        coverage = mask.reshape(mask.shape[0], -1, self.stride).sum(dim=-1)
        token_mask = coverage > 0
        x = self.tokenizer(x.transpose(1, 2)).transpose(1, 2)
        # Normalize partially valid chunks, while keeping the tokenizer bias unscaled.
        bias = self.tokenizer.bias.view(1, 1, -1)
        x = (x - bias) * (self.stride / coverage.clamp_min(1).to(x.dtype)).unsqueeze(-1) + bias
        x = _zero_invalid(x, token_mask)
        padding = (-x.shape[1]) % self.pool
        x = F.pad(x, (0, 0, 0, padding))
        token_mask = F.pad(token_mask, (0, padding), value=False)
        batch, time, channels = x.shape
        grouped_mask = token_mask.reshape(batch, time // self.pool, self.pool)
        x = x.reshape(batch, time // self.pool, self.pool, channels).sum(dim=2)
        x = x / grouped_mask.sum(dim=-1, keepdim=True).clamp_min(1).to(x.dtype)
        mask = grouped_mask.any(dim=-1)
        x = _zero_invalid(self.norm(x), mask)
        return _zero_invalid(x + self.mixer_scale * self.mixer(x, mask), mask), mask


class PCMGStage(nn.Module):
    def __init__(self, names: tuple[str, ...], channels: int, heads: int, kernels: tuple[int, ...],
                 shift_radius: int, cross_shift_radius: int, routes: dict[str, tuple[str, ...]],
                 dropout: float, eps: float, relative_distance: int,
                 use_alignment: bool, use_cross_modal: bool, use_confidence: bool):
        super().__init__()
        self.names, self.routes, self.eps = names, routes, eps
        self.use_alignment, self.use_cross_modal, self.use_confidence = use_alignment, use_cross_modal, use_confidence
        self.shifts = nn.ModuleList(SoftTemporalShift(channels, shift_radius, eps) for _ in names)
        self.mixers = nn.ModuleList(TemporalMixer(channels, heads, kernels, dropout, eps) for _ in names)
        self.local_scale = nn.Parameter(torch.full((len(names), channels), 1e-3))
        self.cross_shift = SoftTemporalShift(channels, cross_shift_radius, eps, conditioned=True)
        self.cross_attention = MaskedAttention(channels, heads, dropout, eps, relative_distance)
        self.source_gate = nn.Sequential(nn.Linear(channels, channels), nn.GELU(), nn.Linear(channels, 1))
        self.cross_scale = nn.Parameter(torch.full((len(names), channels), 1e-3))
        self.confidence_heads = nn.ModuleList(nn.Sequential(nn.Linear(channels, max(1, channels // 2)),
                                                          nn.GELU(), nn.Linear(max(1, channels // 2), 1)) for _ in names)
        self.fusion_ffn = nn.Sequential(nn.Linear(channels, 2 * channels), nn.GELU(),
                                       nn.Dropout(dropout), nn.Linear(2 * channels, channels))

    def forward(self, states: dict[str, Tensor], masks: dict[str, Tensor], present: Tensor,
                beta: Tensor, diagnostics: bool) -> tuple[dict[str, Tensor], Tensor, Tensor, dict[str, Any] | None]:
        adapted, updated = {}, {}
        diag: dict[str, Any] | None = ({"configured_routing": dict(self.routes),
                                      "routing": {name: sources if self.use_cross_modal else () for name, sources in self.routes.items()}, "self_shifts": {},
                                      "cross_shifts": {}, "attention_weights": {},
                                      "source_gate_weights": {}} if diagnostics else None)
        for i, name in enumerate(self.names):
            x = states[name]
            if self.use_alignment:
                x, shift = self.shifts[i](x, masks[name])
                if diag is not None:
                    diag["self_shifts"][name] = shift
            adapted[name] = _zero_invalid(x + self.local_scale[i] * self.mixers[i](x, masks[name]), masks[name])
        for i, name in enumerate(self.names):
            query, qmask = adapted[name], masks[name]
            sources = self.routes[name] if self.use_cross_modal else ()
            messages, gates = [], []
            for source_name in sources:
                j = self.names.index(source_name)
                source, smask = adapted[source_name], masks[source_name]
                if self.use_alignment:
                    condition = _query_on_source(query, qmask, smask)
                    source, shift = self.cross_shift(source, smask, condition)
                    if diag is not None:
                        diag["cross_shifts"][(name, source_name)] = shift
                message, attention = self.cross_attention(query, source, qmask, smask)
                gate = torch.sigmoid(self.source_gate(query + message)).squeeze(-1)
                gate = gate * present[:, j:j+1].to(gate.dtype) * qmask.to(gate.dtype)
                messages.append(message)
                gates.append(gate)
                if diag is not None:
                    diag["attention_weights"][(name, source_name)] = attention
            if messages:
                gate_tensor = torch.stack(gates, dim=-1)
                weights = gate_tensor / (gate_tensor.sum(dim=-1, keepdim=True) + self.eps)
                combined = (torch.stack(messages, dim=2) * weights.unsqueeze(-1)).sum(dim=2)
                updated[name] = _zero_invalid(query + self.cross_scale[i] * combined, qmask)
                if diag is not None:
                    diag["source_gate_weights"][name] = weights
            else:
                updated[name] = query
        confidence = torch.stack([
            torch.sigmoid(self.confidence_heads[i](_masked_mean(updated[name], masks[name]))).squeeze(-1)
            if self.use_confidence else updated[name].new_ones(updated[name].shape[0])
            for i, name in enumerate(self.names)], dim=-1)
        raw_weights = confidence * beta.unsqueeze(0) * present.to(confidence.dtype)
        weights, denominator = _signed_normalize(raw_weights, self.eps)
        lengths = torch.stack([masks[name].sum(dim=1) for name in self.names], dim=-1)
        lengths = lengths.masked_fill(~present, torch.iinfo(lengths.dtype).max).min(dim=-1).values
        resized = [_resize_valid(updated[name], masks[name], lengths) for name in self.names]
        sequences = torch.stack([item[0] for item in resized], dim=2)
        common_mask = torch.arange(sequences.shape[1], device=sequences.device)[None] < lengths[:, None]
        fused = self.fusion_ffn((sequences * weights[:, None, :, None]).sum(dim=2))
        averaged = (sequences * present[:, None, :, None].to(sequences.dtype)).sum(dim=2)
        averaged = averaged / present.sum(dim=-1)[:, None, None].to(averaged.dtype)
        if diag is not None:
            diag.update({"fusion_weights": weights, "confidence_scores": confidence,
                         "modality_importance": beta, "available_modalities": present,
                         "fusion_numerators": raw_weights,
                         "fusion_denominator": denominator.squeeze(-1),
                         "fusion_lengths": lengths})
        return updated, _masked_mean(fused, common_mask), _masked_mean(averaged, common_mask), diag


def _configured_routes(names: tuple[str, ...], mode: str, top_r: int,
                       scores: Mapping | None, anchors: Mapping | Sequence[str] | str | None) -> dict[str, tuple[str, ...]]:
    if mode == "top_r" and scores is None:
        raise ValueError("top_r requires configured routing_scores")

    def source_score(query: str, source: str) -> float:
        if scores is None:
            return 0.0
        query_scores = scores.get(query)
        if isinstance(query_scores, Mapping):
            value = query_scores.get(source, 0.0)
        elif any(isinstance(item, Mapping) for item in scores.values()):
            value = scores.get((query, source), 0.0)
        else:
            value = scores.get((query, source), scores.get(source, 0.0))
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("routing_scores must be finite")
        return value
    result = {}
    for query in names:
        candidates = [name for name in names if name != query]
        if mode == "full":
            selected = candidates
        elif mode == "top_r":
            selected = sorted(candidates, key=lambda name: -source_score(query, name))[:top_r]
        elif isinstance(anchors, Mapping):
            selected = anchors.get(query, [])
            selected = [selected] if isinstance(selected, str) else list(selected)
        else:
            anchor_names = [names[0]] if anchors is None else ([anchors] if isinstance(anchors, str) else list(anchors))
            if any(name not in names for name in anchor_names):
                raise ValueError("anchors contain an unknown modality")
            selected = [name for name in anchor_names if name != query]
            # Global anchors receive the other modalities, forming an explicit hub.
            if query in anchor_names:
                selected = [name for name in candidates if name not in anchor_names]
        if any(name not in candidates for name in selected):
            raise ValueError("configured routes must name existing non-self sources")
        result[query] = tuple(dict.fromkeys(selected))
    return result


class PCMG(nn.Module):
    """Mask-aware Progressive Cross-Modal Generalization model.

    Input modality tensors have shape (batch, time, channels). Missing dict
    entries are allowed only for unavailable modalities. At least one valid
    modality must be present in every batch member. ``readout='final'`` keeps
    only the final block's two summaries without changing model parameters.
    """
    def __init__(self, modality_dims: dict[str, int], num_classes: int, d_model: int = 128,
                 depth: int = 3, n_heads: int = 4, token_stride: int = 16, pool_size: int = 2,
                 shift_radius: int = 2, cross_shift_radius: int = 4, routing: str = "full",
                 top_r: int = 1, routing_scores: Mapping | None = None,
                 anchors: Mapping | Sequence[str] | str | None = None, num_prototypes: int = 4,
                 refiner_layers: int = 1, dropout: float = .1, use_alignment: bool = True,
                 use_cross_modal: bool = True, use_confidence: bool = True, readout: str = "all",
                 num_domains: int = 0, max_relative_distance: int = 32,
                 temporal_kernel_sizes: tuple[int, ...] = (3, 5, 7), eps: float = 1e-8,
                 modality_importance_init: Mapping[str, float] | Sequence[float] | None = None):
        super().__init__()
        if not modality_dims or any(not isinstance(k, str) or not k or not isinstance(v, int) or v < 1 for k, v in modality_dims.items()):
            raise ValueError("modality_dims must map nonempty names to positive channel counts")
        if any(not isinstance(v, int) or v < 1 for v in [num_classes, d_model, depth, n_heads, token_stride, pool_size, top_r, max_relative_distance]):
            raise ValueError("class/model/depth/head/stride/pool/routing dimensions must be positive integers")
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if any(not isinstance(v, int) or v < 0 for v in [shift_radius, cross_shift_radius, num_prototypes, refiner_layers, num_domains]):
            raise ValueError("shift radii, prototype/refiner/domain counts cannot be negative")
        if cross_shift_radius < shift_radius:
            raise ValueError("cross_shift_radius must be at least shift_radius")
        if not 0 <= dropout < 1 or not eps > 0 or not math.isfinite(eps):
            raise ValueError("invalid dropout or eps")
        if not temporal_kernel_sizes or any(not isinstance(k, int) or k < 1 or k % 2 != 1 for k in temporal_kernel_sizes):
            raise ValueError("temporal_kernel_sizes must contain positive odd kernels")
        modes = {"full": "full", "anchor": "anchor", "top_r": "top_r", "top-r": "top_r", "topr": "top_r"}
        if routing.lower() not in modes:
            raise ValueError("routing must be full, anchor or top_r")
        readout = "final" if readout == "last" else readout
        if readout not in ["all", "final"]:
            raise ValueError("readout must be all or final")
        self.modality_dims = dict(modality_dims)
        self.modality_names = tuple(modality_dims)
        self.d_model, self.depth, self.readout = d_model, depth, readout
        self.eps, self.num_domains = eps, num_domains
        self.routing = modes[routing.lower()]
        self.routing_sources = _configured_routes(self.modality_names, self.routing, top_r, routing_scores, anchors)
        self.encoders = nn.ModuleList(ModalityEncoder(dim, d_model, token_stride, pool_size, n_heads,
                                                     temporal_kernel_sizes, dropout, eps) for dim in modality_dims.values())
        if modality_importance_init is None:
            importance = torch.ones(len(modality_dims), dtype=torch.float32)
        else:
            if isinstance(modality_importance_init, Mapping):
                if set(modality_importance_init) != set(self.modality_names):
                    raise ValueError("modality_importance_init mapping must exactly match modality_dims")
                values = tuple(modality_importance_init[name] for name in self.modality_names)
            else:
                if isinstance(modality_importance_init, (str, bytes)):
                    raise ValueError("modality_importance_init sequence follows modality_dims declaration order")
                try:
                    values = tuple(modality_importance_init)
                except TypeError as error:
                    raise ValueError("modality_importance_init must be a mapping or sequence") from error
            try:
                importance = torch.as_tensor(values, dtype=torch.float32)
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError("modality_importance_init values must be finite numbers") from error
            if importance.shape != (len(modality_dims),) or not torch.isfinite(importance).all():
                raise ValueError("modality_importance_init must contain one finite value per modality")
        self.modality_importance = nn.Parameter(importance)
        self.stages = nn.ModuleList(PCMGStage(self.modality_names, d_model, n_heads, temporal_kernel_sizes,
            shift_radius, cross_shift_radius, self.routing_sources, dropout, eps, max_relative_distance,
            use_alignment, use_cross_modal, use_confidence) for _ in range(depth))
        hidden = max(1, d_model // 2)
        self.stage_weights = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, 1))
        if refiner_layers:
            layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4*d_model, dropout=dropout,
                                               activation="gelu", batch_first=True, norm_first=True)
            self.refiner = nn.TransformerEncoder(layer, refiner_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        else:
            self.refiner = nn.Identity()
        self.pool_weights = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, d_model) * .02)
        self.classifier = nn.Linear(d_model, num_classes)
        self.domain_head = (nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
                                          nn.Linear(d_model, num_domains)) if num_domains else None)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        legacy_key = prefix + "modality_importance_logits"
        current_key = prefix + "modality_importance"
        if current_key not in state_dict and legacy_key in state_dict:
            legacy_logits = state_dict.pop(legacy_key)
            state_dict[current_key] = F.softplus(legacy_logits) + self.eps
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def _prepare(self, inputs: dict[str, Tensor], masks: dict[str, Tensor] | None,
                 availability: dict[str, Tensor] | None) -> tuple[dict[str, Tensor], dict[str, Tensor], Tensor]:
        masks, availability = masks or {}, availability or {}
        for values in [inputs, masks, availability]:
            if not isinstance(values, Mapping) or any(name not in self.modality_dims for name in values):
                raise ValueError("inputs/masks/availability contain unknown modalities")
        if not inputs:
            raise ValueError("at least one input tensor is required")
        first = next(iter(inputs.values()))
        if not isinstance(first, Tensor) or first.ndim != 3 or first.shape[0] == 0 or not first.is_floating_point():
            raise ValueError("inputs must be nonempty floating (B,T,D) tensors")
        batch, clean, valid_masks, present = first.shape[0], {}, {}, []
        for name, channels in self.modality_dims.items():
            if name not in inputs:
                if name in availability and (not isinstance(availability[name], Tensor) or availability[name].dtype != torch.bool or availability[name].shape != (batch,)):
                    raise ValueError(f"availability for {name} must be boolean (B,)")
                if name in masks and (not isinstance(masks[name], Tensor) or masks[name].dtype != torch.bool or masks[name].ndim != 2 or masks[name].shape[0] != batch):
                    raise ValueError(f"mask for missing {name} must be boolean (B,T)")
                if name in availability and availability[name].any():
                    raise ValueError("an available modality is missing its input tensor")
                if name in masks and masks[name].any():
                    raise ValueError("a missing modality cannot have valid samples")
                x = first.new_zeros(batch, 1, channels)
                mask = torch.zeros(batch, 1, device=first.device, dtype=torch.bool)
                available = torch.zeros(batch, device=first.device, dtype=torch.bool)
            else:
                x = inputs[name]
                if not isinstance(x, Tensor) or x.ndim != 3 or x.shape[0] != batch or x.shape[1] < 1 or x.shape[2] != channels:
                    raise ValueError(f"incorrect input shape for {name}")
                if x.device != first.device or x.dtype != first.dtype:
                    raise ValueError("all modalities must use the same device and floating dtype")
                mask = masks.get(name, torch.ones(x.shape[:2], device=x.device, dtype=torch.bool))
                available = availability.get(name, torch.ones(batch, device=x.device, dtype=torch.bool))
                if not isinstance(mask, Tensor) or mask.dtype != torch.bool or mask.shape != x.shape[:2]:
                    raise ValueError(f"mask for {name} must be boolean (B,T)")
                if not isinstance(available, Tensor) or available.dtype != torch.bool or available.shape != (batch,):
                    raise ValueError(f"availability for {name} must be boolean (B,)")
                mask, available = mask.to(x.device), available.to(x.device)
                mask = mask & available[:, None]
                available = available & mask.any(dim=1)
            x = _zero_invalid(x, mask)
            if not torch.isfinite(x).all():
                raise ValueError(f"valid values for {name} must be finite")
            clean[name], valid_masks[name] = x, mask
            present.append(available)
        present_tensor = torch.stack(present, dim=-1)
        if not present_tensor.any(dim=-1).all():
            raise ValueError("all modalities are missing for at least one batch member")
        return clean, valid_masks, present_tensor

    def _positions(self, indices: Tensor, dtype: torch.dtype) -> Tensor:
        positions = indices.float().unsqueeze(-1)
        scale = torch.exp(torch.arange(0, self.d_model, 2, device=indices.device).float() * (-math.log(10000.) / self.d_model))
        output = torch.zeros(indices.shape[0], self.d_model, device=indices.device)
        output[:, 0::2] = torch.sin(positions * scale)
        output[:, 1::2] = torch.cos(positions * scale[:self.d_model // 2])
        return output.to(dtype)

    def forward(self, inputs: dict[str, Tensor], masks: dict[str, Tensor] | None = None,
                availability: dict[str, Tensor] | None = None, grl_lambda: float = 1.0,
                return_diagnostics: bool = False) -> dict[str, Any]:
        if not math.isfinite(float(grl_lambda)) or grl_lambda < 0:
            raise ValueError("grl_lambda must be finite and nonnegative")
        clean, input_masks, present = self._prepare(inputs, masks, availability)
        states, token_masks = {}, {}
        for name, encoder in zip(self.modality_names, self.encoders):
            states[name], token_masks[name] = encoder(clean[name], input_masks[name])
        beta = self.modality_importance
        summaries, stage_diagnostics = [], []
        for stage in self.stages:
            states, fused, averaged, diag = stage(states, token_masks, present, beta, return_diagnostics)
            summaries.extend([fused, averaged])
            if return_diagnostics:
                stage_diagnostics.append(diag)
        tokens = torch.stack(summaries, dim=1)
        indices = torch.arange(2*self.depth, device=tokens.device)
        if self.readout in ["final", "last"]:
            tokens, indices = tokens[:, -2:], indices[-2:]
        input_weights = self.stage_weights(tokens).squeeze(-1).softmax(dim=-1)
        refined = self.refiner(tokens * input_weights.unsqueeze(-1) + self._positions(indices, tokens.dtype).unsqueeze(0))
        pool_weights = self.pool_weights(refined).squeeze(-1).softmax(dim=-1)
        summary = (refined * pool_weights.unsqueeze(-1)).sum(dim=1)
        if self.prototypes.shape[0]:
            prototypes = F.normalize(self.prototypes.float(), dim=-1, eps=self.eps)
            normalized = F.normalize(summary.float(), dim=-1, eps=self.eps)
            prototype_weights = (normalized @ prototypes.T).softmax(dim=-1).to(summary.dtype)
            embedding = summary + prototype_weights @ self.prototypes
            count = prototypes.shape[0]
            similarity = prototypes @ prototypes.T
            off_diagonal = similarity.masked_fill(torch.eye(count, device=similarity.device, dtype=torch.bool), 0)
            diversity = off_diagonal.square().sum() / (count * (count - 1)) if count > 1 else similarity.sum() * 0
        else:
            prototype_weights = summary.new_empty(summary.shape[0], 0)
            embedding, diversity = summary, summary.new_zeros(())
        output: dict[str, Any] = {"logits": self.classifier(embedding), "embedding": embedding,
                                 "diversity_loss": diversity,
                                 "domain_logits": self.domain_head(gradient_reverse(embedding, grl_lambda)) if self.domain_head is not None else None}
        if return_diagnostics:
            output["diagnostics"] = {"modality_names": self.modality_names, "stages": stage_diagnostics,
                                      "readout_indices": indices, "stage_weights": input_weights,
                                      "pool_weights": pool_weights, "prototype_weights": prototype_weights,
                                      "encoded_masks": token_masks}
        return output
