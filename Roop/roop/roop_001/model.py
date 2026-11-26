"""Roop decoder and explicit, independently owned streaming state."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .config import RoopConfig
from .core import Controller, RMSNorm, TransformerBlock
from .memory import MemoryState, TitansMemory


KV = tuple[Tensor, Tensor]


@dataclass(frozen=True)
class RoopState:
    position: int
    kv: tuple[KV | None, ...]
    memory: MemoryState | None
    pending: Tensor | None
    loops: int
    use_modulation: bool
    use_memory: bool
    batch_size: int


@dataclass(frozen=True)
class RoopOutput:
    logits: Tensor
    state: RoopState
    modulations: tuple[Tensor, ...] | None = None


class RoopModel(nn.Module):
    def __init__(self, config: RoopConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.prelude = nn.ModuleList(TransformerBlock(config) for _ in range(config.prelude_layers))
        self.recurrent = nn.ModuleList(
            TransformerBlock(config, rank=config.modulation_rank)
            for _ in range(config.recurrent_layers)
        )
        self.coda = nn.ModuleList(TransformerBlock(config) for _ in range(config.coda_layers))
        self.controller = Controller(config) if config.modulation_rank else None
        self.titans = TitansMemory(config)
        self.memory_gate = nn.Parameter(torch.full((config.d_model,), -2.0))
        self.final_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=0.02)
        self.gradient_checkpointing = False

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = enabled

    def initial_state(
        self, batch_size: int, *, loops: int | None = None,
        modulation: bool | None = None, memory: bool | None = None,
    ) -> RoopState:
        config = self.config
        loops = config.default_loops if loops is None else loops
        modulation = config.enable_modulation if modulation is None else modulation
        memory = config.enable_memory if memory is None else memory
        if batch_size < 1 or not 1 <= loops <= config.max_loops:
            raise ValueError("Require a positive batch and a supported loop count")
        if modulation and self.controller is None:
            raise ValueError("This configuration has no modulation basis")
        return RoopState(
            position=0, kv=(None,) * config.depth(loops),
            memory=self.titans.initial_state(batch_size) if memory else None,
            pending=None, loops=loops, use_modulation=modulation, use_memory=memory,
            batch_size=batch_size,
        )

    def forward(
        self, input_ids: Tensor, state: RoopState | None = None, *,
        loops: int | None = None, modulation: bool | None = None,
        memory: bool | None = None, return_diagnostics: bool = False,
    ) -> RoopOutput:
        if input_ids.ndim != 2 or input_ids.numel() == 0 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a nonempty [batch, time] int64 tensor")
        if state is None:
            state = self.initial_state(input_ids.size(0), loops=loops, modulation=modulation, memory=memory)
        elif (
            state.batch_size != input_ids.size(0)
            or (loops is not None and loops != state.loops)
            or (modulation is not None and modulation != state.use_modulation)
            or (memory is not None and memory != state.use_memory)
        ):
            raise ValueError("Batch size, depth, and feature options must remain fixed within a session")

        logits = []
        modulation_chunks = []
        offset = 0
        while offset < input_ids.size(1):
            boundary = self.config.memory_chunk_size - state.position % self.config.memory_chunk_size
            length = min(input_ids.size(1) - offset, boundary)
            chunk_logits, state, gates = self._segment(
                input_ids[:, offset:offset + length], state, return_diagnostics,
            )
            logits.append(chunk_logits)
            if gates:
                modulation_chunks.append(gates)
            offset += length

        modulations = None
        if modulation_chunks:
            modulations = tuple(torch.cat(group, dim=1) for group in zip(*modulation_chunks))
        return RoopOutput(torch.cat(logits, dim=1), state, modulations)

    def _segment(
        self, ids: Tensor, state: RoopState, diagnostics: bool,
    ) -> tuple[Tensor, RoopState, list[Tensor]]:
        position = state.position + ids.size(1)
        positions = torch.arange(state.position, position, device=ids.device)
        h = self.embedding(ids)
        kv: list[KV] = []

        def run(block: TransformerBlock, hidden: Tensor, gate: Tensor | None = None) -> Tensor:
            past = state.kv[len(kv)]
            if self.gradient_checkpointing and self.training:
                hidden, present = checkpoint(block, hidden, positions, past, gate, use_reentrant=False)
            else:
                hidden, present = block(hidden, positions, past, gate)
            kv.append(present)
            return hidden

        for block in self.prelude:
            h = run(block, h)

        g = None
        if state.use_modulation:
            g = h.new_zeros((*ids.shape, len(self.recurrent), 7, self.config.modulation_rank))
        memory_state = state.memory
        gates = []
        for loop in range(state.loops):
            recalled = self.titans(h, memory_state) if memory_state is not None else None
            if recalled is not None:
                h = h + self.memory_gate.sigmoid().to(h.dtype) * recalled
            if diagnostics and g is not None:
                gates.append(g.detach())
            for layer, block in enumerate(self.recurrent):
                h = run(block, h, g[:, :, layer] if g is not None and loop else None)
            if g is not None and loop + 1 < state.loops:
                g = self.controller(h, g, recalled if recalled is not None else torch.zeros_like(h), loop)

        pending = state.pending
        if memory_state is not None:
            pending = h if pending is None else torch.cat((pending, h), dim=1)
            if position % self.config.memory_chunk_size == 0:
                memory_state = self.titans.update(pending, memory_state)
                pending = None
                truncate = self.config.memory_backprop_chunks
                if truncate and position // self.config.memory_chunk_size % truncate == 0:
                    memory_state = MemoryState(
                        tuple(tensor.detach() for tensor in memory_state.weights),
                        tuple(tensor.detach() for tensor in memory_state.momentum),
                    )

        for block in self.coda:
            h = run(block, h)
        logits = self.lm_head(self.final_norm(h))
        return logits, RoopState(
            position, tuple(kv), memory_state, pending, state.loops,
            state.use_modulation, state.use_memory, state.batch_size,
        ), gates
