"""Chunkwise, differentiable associative memory for Roop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from .config import RoopConfig


@dataclass(frozen=True)
class MemoryState:
    """One independent set of MLP weights and momentum per batch row."""

    weights: tuple[Tensor, ...]
    momentum: tuple[Tensor, ...]


class TitansMemory(nn.Module):
    """Read the previous memory and write once per completed chunk."""

    def __init__(self, config: RoopConfig) -> None:
        super().__init__()
        model_dim = config.d_model
        memory_dim = config.memory_dim
        hidden_dim = config.memory_hidden_dim
        bias = config.linear_bias

        self.query = nn.Linear(model_dim, memory_dim, bias=bias)
        self.key = nn.Linear(model_dim, memory_dim, bias=bias)
        self.value = nn.Linear(model_dim, model_dim, bias=bias)
        self.memory_in = nn.Linear(memory_dim, hidden_dim, bias=bias)
        self.memory_out = nn.Linear(hidden_dim, model_dim, bias=bias)
        self.update_rates = nn.Linear(model_dim, 3, bias=bias)
        nn.init.zeros_(self.update_rates.weight)
        if self.update_rates.bias is not None:
            nn.init.zeros_(self.update_rates.bias)

    def initial_state(self, batch_size: int) -> MemoryState:
        parameters: tuple[Tensor, ...] = (self.memory_in.weight, self.memory_out.weight)
        input_bias, output_bias = self.memory_in.bias, self.memory_out.bias
        if input_bias is not None and output_bias is not None:
            parameters += (input_bias, output_bias)
        dtype = torch.float64 if parameters[0].dtype == torch.float64 else torch.float32
        weights = tuple(
            param.to(dtype).unsqueeze(0).expand(batch_size, *param.shape).clone()
            for param in parameters
        )
        return MemoryState(weights, tuple(torch.zeros_like(weight) for weight in weights))

    @staticmethod
    def _project(h: Tensor, projection: nn.Linear) -> Tensor:
        bias = None if projection.bias is None else projection.bias.to(h.dtype)
        return F.linear(h, projection.weight.to(h.dtype), bias)

    @staticmethod
    def _associate(tokens: Tensor, weights: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
        input_weight, output_weight, *biases = weights
        hidden = tokens.bmm(input_weight.transpose(1, 2))
        if biases:
            hidden = hidden + biases[0].unsqueeze(1)
        activated = hidden.tanh()
        output = activated.bmm(output_weight.transpose(1, 2))
        if biases:
            output = output + biases[1].unsqueeze(1)
        return activated, output

    def forward(self, h: Tensor, state: MemoryState) -> Tensor:
        with torch.autocast(device_type=h.device.type, enabled=False):
            query = self._project(h.to(state.weights[0].dtype), self.query)
            _, result = self._associate(query, state.weights)
        return result.to(h.dtype)

    def update(self, h: Tensor, state: MemoryState) -> MemoryState:
        with torch.autocast(device_type=h.device.type, enabled=False):
            h = h.to(state.weights[0].dtype)
            keys = self._project(h, self.key)
            targets = self._project(h, self.value)
            activated, predictions = self._associate(keys, state.weights)

            # Exact gradient of per-sample MSE over tokens and features. Keeping
            # it in tensor operations preserves outer gradients and inference mode.
            output_error = (predictions - targets) * (2.0 / (h.shape[1] * targets.shape[-1]))
            hidden_error = output_error.bmm(state.weights[1]) * (1.0 - activated.square())
            gradients = (
                hidden_error.transpose(1, 2).bmm(keys),
                output_error.transpose(1, 2).bmm(activated),
            )
            if len(state.weights) == 4:
                gradients += (hidden_error.sum(dim=1), output_error.sum(dim=1))

            # The starting rates are moderate momentum, a small learning
            # rate and slow forgetting. Learn a per-session correction.
            rate_logits = self._project(h.mean(dim=1), self.update_rates)
            eta_logit, theta_logit, decay_logit = rate_logits.unbind(1)
            eta = 0.95 * eta_logit.sigmoid()
            theta = 0.5 * (theta_logit - 2.2).sigmoid()
            retention = 1.0 - 0.05 * (decay_logit - 4.0).sigmoid()

            weights: list[Tensor] = []
            momentum: list[Tensor] = []
            updates = zip(state.weights, state.momentum, gradients, strict=True)
            for weight, previous, gradient in updates:
                shape = (h.shape[0],) + (1,) * (weight.ndim - 1)
                delta = eta.reshape(shape) * previous - theta.reshape(shape) * gradient
                weights.append(retention.reshape(shape) * weight + delta)
                momentum.append(delta)
        return MemoryState(tuple(weights), tuple(momentum))
