"""Generate from a Roop checkpoint with one session spanning prefill and decoding."""

import argparse
import math
from pathlib import Path
import sys

import torch

from .checkpoint import restore_model
from .data import tokenizer_from_record
from .model import RoopModel
from .train import resolve_precision


@torch.no_grad()
def generate_ids(
    model: RoopModel,
    prompt: list[int],
    *,
    eos_id: int,
    max_new_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
    bf16: bool = False,
    loops: int | None = None,
    modulation: bool | None = None,
    memory: bool | None = None,
) -> list[int]:
    if max_new_tokens < 0 or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Generation length and temperature must be nonnegative, with finite temperature.")
    if max_new_tokens == 0:
        return []
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    options = dict(loops=loops, modulation=modulation, memory=memory)
    chunk_size = model.config.memory_chunk_size
    context = prompt or [eos_id]
    generated = []
    state = None
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        for start in range(0, len(context), chunk_size):
            part = torch.tensor([context[start:start + chunk_size]], dtype=torch.long, device=device)
            result = model(part, state, **options)
            state = result.state

        for step in range(max_new_tokens):
            logits = result.logits[0, -1].float()
            if temperature == 0:
                token = logits.argmax().item()
            else:
                scaled_logits = (logits - logits.max()) / temperature
                token = torch.multinomial(scaled_logits.softmax(dim=-1), 1, generator=rng).item()
            if token == eos_id:
                break
            generated.append(token)
            if step + 1 < max_new_tokens:
                part = torch.tensor([[token]], dtype=torch.long, device=device)
                result = model(part, state, **options)
                state = result.state
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0, help="Use zero for greedy decoding.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto")
    parser.add_argument("--loops", type=int)
    parser.add_argument("--modulation", action=argparse.BooleanOptionalAction)
    parser.add_argument("--memory", action=argparse.BooleanOptionalAction)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= args.seed < 2**63 - 1:
        parser.error("Use a positive --threads and a nonnegative --seed below 2**63 - 1.")
    try:
        torch.set_num_threads(args.threads)
        device, dtype = resolve_precision(args.device, args.dtype)
        model, checkpoint = restore_model(args.checkpoint, device)
        tokenizer = tokenizer_from_record(checkpoint["tokenizer"])
        del checkpoint
        ids = generate_ids(
            model, tokenizer.encode(args.prompt), eos_id=tokenizer.eos_id,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature, seed=args.seed,
            bf16=dtype == "bf16", loops=args.loops, modulation=args.modulation, memory=args.memory,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    sys.stdout.reconfigure(encoding="utf-8")
    print(args.prompt + tokenizer.decode(ids))


if __name__ == "__main__":
    main()
