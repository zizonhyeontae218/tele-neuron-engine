"""Count, profile, and evaluate Roop checkpoints from the command line."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import restore_model
from .config import load_config
from .core import ModulatedLinear
from .data import tokenizer_from_record
from .generate import generate_ids
from .model import RoopModel


def _tensor_bytes(tensors):
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def _parameter_counts(model):
    groups = Counter()
    trainable = 0
    for name, parameter in model.named_parameters():
        group = name.split(".", 1)[0]
        if group in {"embedding", "lm_head"}:
            group = "embedding_and_head"
        elif group in {"prelude", "recurrent", "coda"}:
            group = "modulation_bases" if ".a." in name or ".b." in name else "transformer"
        elif group in {"titans", "memory_gate"}:
            group = "titans_and_fusion"
        groups[group] += parameter.numel()
        if parameter.requires_grad:
            trainable += parameter.numel()
    total = sum(groups.values())
    return {
        "by_component": dict(groups),
        "stored": total,
        "trainable": trainable,
        "inference_fixed": total,
        "parameter_bytes_current_dtype": _tensor_bytes(model.parameters()),
        "parameter_bytes_bf16": 2 * total,
    }


def _state_budget(model, loops, dtype, memory, modulation, batch_size=1):
    config = model.config
    memory_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    memory_bytes = torch.empty((), dtype=memory_dtype).element_size()
    element_bytes = torch.empty((), dtype=dtype).element_size()
    updates = sum(
        parameter.numel()
        for module in (model.titans.memory_in, model.titans.memory_out)
        for parameter in module.parameters()
    ) if memory else 0
    coefficients = config.recurrent_layers * 7 * config.modulation_rank if modulation else 0
    return {
        "batch_size": batch_size,
        "retained_kv_max_bytes": (
            2 * batch_size * config.depth(loops) * config.attention_window
            * config.n_kv_heads * config.head_dim * element_bytes
        ),
        "memory_weights_elements": batch_size * updates,
        "memory_weights_bytes": batch_size * updates * memory_bytes,
        "memory_momentum_bytes": batch_size * updates * memory_bytes,
        "pending_hidden_max_bytes": (
            batch_size * (config.memory_chunk_size - 1) * config.d_model * element_bytes
            if memory else 0
        ),
        "transient_modulation_coefficients_per_token_per_loop": coefficients,
        "transient_modulation_bytes_per_batch_chunk_per_loop": (
            batch_size * config.memory_chunk_size * coefficients * element_bytes
        ),
    }


def _costs(model, loops, *, modulation, memory):
    """Approximate steady-state linear and attention matrix work, with two FLOPs per MAC."""
    config = model.config
    layers = config.depth(loops)
    base = sum(
        executions * module.base.weight.numel()
        for blocks, executions in ((model.prelude, 1), (model.recurrent, loops), (model.coda, 1))
        for module in blocks.modules() if isinstance(module, ModulatedLinear)
    )
    modulated_loops = loops - 1 if modulation else 0
    correction = modulated_loops * sum(
        module.a.weight.numel() + module.b.weight.numel()
        for module in model.recurrent.modules()
        if isinstance(module, ModulatedLinear) and module.a is not None
    )
    controller = modulated_loops * sum(
        module.weight.numel() for module in model.controller.modules()
        if isinstance(module, nn.Linear)
    ) if modulated_loops else 0
    memory_read = memory_write = update_rates = 0
    if memory:
        titans = model.titans
        associative = titans.memory_in.weight.numel() + titans.memory_out.weight.numel()
        memory_read = loops * (titans.query.weight.numel() + associative)
        memory_write = (
            titans.key.weight.numel() + titans.value.weight.numel()
            + 2 * associative + titans.memory_out.weight.numel()
        )
        update_rates = titans.update_rates.weight.numel()
    base_and_head = base + model.lm_head.weight.numel()
    per_token = {
        "transformer_and_head": 2 * base_and_head,
        "attention_at_full_window": 4 * config.d_model * config.attention_window * layers,
        "low_rank_projections": 2 * correction,
        "controller_projections": 2 * controller,
        "memory_read_projections": 2 * memory_read,
        "memory_write_matmul_amortized": 2 * memory_write + 2 * update_rates / config.memory_chunk_size,
    }
    return {
        "estimated_matmul_flops_per_token": {**per_token, "total": sum(per_token.values())},
        "estimated_single_token_dense_weight_operand_bytes": (
            (base_and_head + correction + controller) * model.embedding.weight.element_size()
            + (memory_read * (8 if model.embedding.weight.dtype == torch.float64 else 4))
        ),
        "estimate_scope": (
            "Steady-state full-window work per batch row, excluding elementwise ops, "
            "attention masking overhead, memory traffic counters, and backward training. "
            "Weight operand bytes cover linear maps for a steady decode token on a non-write step. "
            "They are a logical operand-size proxy without hardware cache assumptions."
        ),
    }


def counts(args):
    with torch.device("meta"):
        model = RoopModel(load_config(args.config))
    config = model.config
    parameters = _parameter_counts(model)
    model.to(torch.bfloat16)
    return {
        "config": args.config,
        "model_name": config.model_name,
        "physical_layers": config.physical_layers,
        "parameters": parameters,
        "execution_bf16": {
            str(loops): {
                "depth": config.depth(loops),
                "runtime_state": _state_budget(
                    model, loops, torch.bfloat16, config.enable_memory, config.enable_modulation,
                ),
                **_costs(model, loops, modulation=config.enable_modulation, memory=config.enable_memory),
            }
            for loops in sorted({1, config.default_loops, config.max_loops})
        },
    }


def _state_bytes(state):
    memory = state.memory
    return {
        "kv": _tensor_bytes(tensor for entry in state.kv if entry for tensor in entry),
        "memory_weights": _tensor_bytes(memory.weights) if memory else 0,
        "memory_momentum": _tensor_bytes(memory.momentum) if memory else 0,
        "pending_hidden": _tensor_bytes((state.pending,)) if state.pending is not None else 0,
    }


def _load_roop(args):
    model, checkpoint = restore_model(args.checkpoint, torch.device(args.device))
    model.to(dtype=getattr(torch, args.dtype))
    tokenizer = tokenizer_from_record(checkpoint["tokenizer"])
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("Tokenizer vocabulary and model configuration differ.")
    return model, tokenizer, checkpoint


def _options(args, model):
    config = model.config
    loops = config.default_loops if args.loops is None else args.loops
    if not 1 <= loops <= config.max_loops:
        raise ValueError(f"Loop count must be between 1 and {config.max_loops}.")
    modulation = config.enable_modulation if args.modulation is None else args.modulation
    if modulation and model.controller is None:
        raise ValueError("This configuration has no modulation basis.")
    memory = config.enable_memory if args.memory is None else args.memory
    return {"loops": loops, "modulation": modulation, "memory": memory}


def _prefill(model, ids, options):
    state = None
    for chunk in ids.split(model.config.memory_chunk_size, dim=1):
        output = model(chunk, state, **options)
        state = output.state
    return output


@torch.inference_mode()
def profile(args):
    device = torch.device(args.device)
    if args.checkpoint:
        model, checkpoint = restore_model(args.checkpoint, device)
        del checkpoint
    else:
        torch.manual_seed(args.seed)
        model = RoopModel(load_config(args.config)).to(device).eval()
    model.to(dtype=getattr(torch, args.dtype))
    execution = _options(args, model)
    config = model.config
    generator = torch.Generator().manual_seed(args.seed)
    ids = torch.randint(config.vocab_size, (args.batch_size, args.prompt_length), generator=generator).to(device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def run():
        sync()
        start = time.perf_counter()
        output = _prefill(model, ids, execution)
        token = output.logits[:, -1:].argmax(dim=-1)
        state = output.state
        del output
        sync()
        first = time.perf_counter()
        prefill_state = _state_bytes(state)
        decode_start = time.perf_counter()
        for _ in range(args.new_tokens - 1):
            output = model(token, state)
            token = output.logits[:, -1:].argmax(dim=-1)
            state = output.state
            del output
        sync()
        end = time.perf_counter()
        return first - start, end - decode_start, prefill_state, _state_bytes(state)

    for _ in range(args.warmup):
        run()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    ttft, decode, prefill_state, end_state = run()
    count = args.batch_size * (args.new_tokens - 1)
    return {
        "model": str(args.checkpoint or args.config),
        "checkpoint_file_bytes": args.checkpoint.stat().st_size if args.checkpoint else None,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "weight_dtype": args.dtype,
        "execution": execution,
        "batch_size": args.batch_size,
        "prompt_length": args.prompt_length,
        "generated_tokens_per_row": args.new_tokens,
        "warmup_runs": args.warmup,
        "ttft_seconds": ttft,
        "prefill_tokens_per_second_including_first_token": ids.numel() / ttft,
        "decode_tokens_per_second_after_first_token": count / decode if count else None,
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "energy_joules": None,
        "parameter_bytes": _tensor_bytes(model.parameters()),
        "state_bytes_after_prefill": prefill_state,
        "state_bytes_after_decode": end_state,
        "state_position_after_decode": args.prompt_length + args.new_tokens - 1,
        "runtime_state_budget": _state_budget(
            model, execution["loops"], model.embedding.weight.dtype, execution["memory"],
            execution["modulation"], args.batch_size,
        ),
        **_costs(model, **execution),
    }


def _file_texts(paths):
    texts, manifest = [], []
    for path in paths:
        raw = path.read_bytes()
        texts.append(raw.decode("utf-8"))
        manifest.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)})
    if not any(texts):
        raise ValueError("Supply at least one nonempty UTF-8 validation file.")
    return texts, manifest


def _nll(logits, targets):
    return F.cross_entropy(logits.flatten(end_dim=1).float(), targets.flatten(), reduction="sum").item()


def _metrics(total_nll, tokens, bytes_count):
    if tokens == 0 or bytes_count == 0:
        raise ValueError("No text tokens were scored.")
    loss = total_nll / tokens
    return {
        "tokens": tokens,
        "utf8_bytes": bytes_count,
        "nll_nats": total_nll,
        "loss_nats_per_token": loss,
        "perplexity": math.exp(loss),
        "bits_per_byte": total_nll / (math.log(2) * bytes_count),
    }


def _score_roop(model, tokenized, eos, bytes_count, device, options):
    total_nll = tokens = 0
    chunk = model.config.memory_chunk_size
    for ids in tokenized:
        sequence = torch.tensor([[eos, *ids]], device=device, dtype=torch.long)
        state = None
        for start in range(0, len(ids), chunk):
            end = min(start + chunk, len(ids))
            output = model(sequence[:, start:end], state, **options)
            state = output.state
            total_nll += _nll(output.logits, sequence[:, start + 1:end + 1])
        tokens += len(ids)
    return _metrics(total_nll, tokens, bytes_count)


def _gpt2(name, device, revision, dtype):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("GPT-2 comparison requires the optional transformers package.") from exc
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, use_safetensors=True,
    ).to(device=device, dtype=dtype).eval()
    if model.config.model_type != "gpt2":
        raise ValueError("The baseline must be a GPT-2 checkpoint.")
    return model, tokenizer


def _score_gpt2(model, tokenizer, texts, bytes_count, device, stride):
    context = model.config.max_position_embeddings
    if stride > context:
        raise ValueError("GPT-2 score stride must not exceed the model context length.")
    total_nll = tokens = 0
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
        sequence = torch.tensor([[tokenizer.eos_token_id, *ids]], device=device, dtype=torch.long)
        scored = 0
        while scored < len(ids):
            end = min(len(ids), context if scored == 0 else scored + stride)
            start = max(0, end - context)
            logits = model(sequence[:, start:end], use_cache=False).logits
            total_nll += _nll(logits[:, scored - start:], sequence[:, scored + 1:end + 1])
            scored = end
        tokens += len(ids)
    return _metrics(total_nll, tokens, bytes_count)


def _decode_gpt2(model, tokenizer, prompt, max_new_tokens, device):
    ids = tokenizer.encode(prompt, add_special_tokens=False, verbose=False)
    sequence = torch.tensor([[tokenizer.eos_token_id, *ids]], device=device, dtype=torch.long)
    if sequence.size(1) + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Generation prompt and output exceed the GPT-2 position limit.")
    result = model.generate(
        sequence, attention_mask=torch.ones_like(sequence), do_sample=False,
        max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(result[0, sequence.size(1):], skip_special_tokens=True)


def _gates_summary(model, gates, alternate):
    names = ("q", "k", "v", "o", "gate", "up", "down")
    rows = []
    for index, gate in enumerate(gates):
        norms_squared = []
        for layer_index, block in enumerate(model.recurrent):
            for projection_index, name in enumerate(names):
                projection = getattr(block, name)
                a, b = projection.a.weight.float(), projection.b.weight.float()
                gram = (a @ a.T) * (b.T @ b)
                g = gate[:, :, layer_index, projection_index, :].float()
                norms_squared.append(((g @ gram) * g).sum(dim=-1).clamp_min(0))
        gates_f32 = gate.float()
        rows.append({
            "loop": index + 1,
            "coefficient_rms": gates_f32.square().mean().sqrt().item(),
            "coefficient_variance": gates_f32.var(unbiased=False).item(),
            "input_rms_difference": (gates_f32[0] - gates_f32[1]).square().mean().sqrt().item(),
            "previous_loop_rms_difference": (
                (gates_f32 - gates[index - 1].float()).square().mean().sqrt().item() if index else None
            ),
            "memory_toggle_rms_difference": (
                (gates_f32 - alternate[index].float()).square().mean().sqrt().item()
                if alternate is not None else None
            ),
            "delta_weight_frobenius_rms": torch.stack(norms_squared).mean().sqrt().item(),
        })
    return rows


def _diagnose(model, tokenized, device, options):
    if not options["modulation"]:
        raise ValueError("Diagnostics require modulation to be enabled.")
    nonempty = [ids for ids in tokenized if ids]
    if not nonempty or model.config.vocab_size < 2:
        raise ValueError("Diagnostics require text and at least two possible tokens.")
    probe = nonempty[0][:2 * model.config.memory_chunk_size]
    alternate_input = [(token + 1) % model.config.vocab_size for token in probe]
    ids = torch.tensor([probe, alternate_input], device=device, dtype=torch.long)
    enabled = model(ids, **options, return_diagnostics=True)
    opposite = model(ids, **{**options, "memory": not options["memory"]}, return_diagnostics=True)
    unchanged = model(ids, **{**options, "modulation": False})
    return {
        "probe_tokens_per_input": len(probe),
        "probe_inputs": "First validation token prefix and the same IDs incremented modulo vocabulary.",
        "memory_in_main_probe": options["memory"],
        "modulation_toggle_logit_rms_difference": (
            (enabled.logits.float() - unchanged.logits.float()).square().mean().sqrt().item()
        ),
        "by_loop": _gates_summary(model, enabled.modulations, opposite.modulations),
    }


@torch.inference_mode()
def score(args):
    model, tokenizer, checkpoint = _load_roop(args)
    execution = _options(args, model)
    texts, manifest = _file_texts(args.files)
    tokenized = [tokenizer.encode(text) for text in texts]
    bytes_count = sum(file["bytes"] for file in manifest)
    variants = {"baseline": execution}
    if args.ablate:
        variants.update({
            f"loops_{loops}": {**execution, "loops": loops}
            for loops in sorted({1, model.config.max_loops} - {execution["loops"]})
        })
        if model.controller is not None:
            variants["modulation_toggled"] = {**execution, "modulation": not execution["modulation"]}
        variants["memory_toggled"] = {**execution, "memory": not execution["memory"]}
    device = torch.device(args.device)
    training = checkpoint.get("training", {})
    provenance = checkpoint.get("provenance")
    settings = training.get("settings", {})
    del checkpoint
    result = {
        "files": manifest,
        "protocol": "Independent UTF-8 files with one unscored initial EOS token as context.",
        "ablation_protocol": "Inference settings on the same weights. Each ablation changes one setting.",
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "weight_dtype": args.dtype,
        "roop_tokenizer_kind": tokenizer.to_record()["kind"],
        "roop_train_metadata": {
            **training,
            "provenance": provenance,
            "input_tokens_estimate": (
                training["step"] * math.prod(settings[key] for key in ("batch_size", "seq_len", "accum_steps"))
                if "step" in training and {"batch_size", "seq_len", "accum_steps"} <= settings.keys() else None
            ),
        },
        "roop_parameters": _parameter_counts(model),
        "roop": {
            name: {
                "execution": options,
                **_score_roop(model, tokenized, tokenizer.eos_id, bytes_count, device, options),
            }
            for name, options in variants.items()
        },
    }
    if args.diagnostics:
        result["modulation_diagnostics"] = _diagnose(model, tokenized, device, execution)
    if args.prompt is not None:
        result["greedy_continuations"] = {
            "prompt": args.prompt,
            "max_new_tokens_per_model": args.new_tokens,
            "roop": tokenizer.decode(generate_ids(
                model, [tokenizer.eos_id, *tokenizer.encode(args.prompt)],
                eos_id=tokenizer.eos_id, max_new_tokens=args.new_tokens, **execution,
            )),
        }
    if args.gpt2:
        baseline, baseline_tokenizer = _gpt2(
            args.gpt2, device, args.gpt2_revision, getattr(torch, args.dtype),
        )
        result["gpt2"] = {
            "checkpoint": args.gpt2,
            "revision_requested": args.gpt2_revision,
            "resolved_commit": getattr(baseline.config, "_commit_hash", None),
            "parameters": sum(parameter.numel() for parameter in baseline.parameters()),
            "context": baseline.config.max_position_embeddings,
            "score_stride": args.gpt2_stride,
            "training_metadata": "Inspect the baseline model card for pretraining data and compute.",
            **_score_gpt2(baseline, baseline_tokenizer, texts, bytes_count, device, args.gpt2_stride),
        }
        if args.prompt is not None:
            result["greedy_continuations"]["gpt2"] = _decode_gpt2(
                baseline, baseline_tokenizer, args.prompt, args.new_tokens, device,
            )
    return result


def _candidate_nll(model, prefix, candidates, device, options):
    output = _prefill(model, torch.tensor([prefix], device=device, dtype=torch.long), options)
    summaries = []
    for candidate in candidates:
        targets = torch.tensor([candidate], device=device, dtype=torch.long)
        nll = _nll(output.logits[:, -1:], targets[:, :1])
        if targets.size(1) > 1:
            continuation = model(targets[:, :-1], output.state)
            nll += _nll(continuation.logits, targets[:, 1:])
        summaries.append({"nll_nats": nll, "nats_per_token": nll / len(candidate)})
    return summaries


def _case_text(case, field):
    value = case.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Recall case needs nonempty {field!r} text.")
    return value


@torch.inference_mode()
def recall(args):
    model, tokenizer, checkpoint = _load_roop(args)
    del checkpoint
    options = _options(args, model)
    raw = args.cases.read_bytes()
    cases = json.loads(raw)
    if not isinstance(cases, list) or not cases or any(not isinstance(case, dict) for case in cases):
        raise ValueError("Recall cases must be a nonempty JSON array of objects.")
    device = torch.device(args.device)
    local_span = model.config.attention_window - 1
    effective_span = model.config.depth(options["loops"]) * local_span
    summaries = []
    for case in cases:
        evidence = tokenizer.encode(_case_text(case, "evidence"))
        filler = tokenizer.encode(_case_text(case, "filler"))
        query = tokenizer.encode(_case_text(case, "query"))
        prefix = [tokenizer.eos_id, *evidence, *filler, *query]
        distance = len(filler) + len(query)
        if not evidence or distance <= local_span:
            raise ValueError("Each case needs tokenized evidence outside the direct attention window.")

        kind = case.get("kind")
        if kind == "exact":
            expected = _case_text(case, "answer")
            expected_ids = tokenizer.encode(expected)
            if not expected_ids:
                raise ValueError("The exact answer encoded to no tokens.")
        elif kind == "semantic":
            choices = case.get("choices")
            correct = case.get("correct")
            if (
                not isinstance(choices, list) or len(choices) < 2
                or any(not isinstance(choice, str) or not choice for choice in choices)
                or type(correct) is not int or not 0 <= correct < len(choices)
            ):
                raise ValueError("Semantic recall needs choices and a zero-based correct choice index.")
            candidates = [tokenizer.encode(choice) for choice in choices]
            if any(not candidate for candidate in candidates):
                raise ValueError("A semantic choice encoded to no tokens.")
        else:
            raise ValueError("Recall kind must be 'exact' or 'semantic'.")

        variants = {}
        for memory in (True, False):
            setting = {**options, "memory": memory}
            if kind == "exact":
                output = tokenizer.decode(generate_ids(
                    model, prefix, eos_id=tokenizer.eos_id, max_new_tokens=len(expected_ids), **setting,
                ))
                variants[str(memory).lower()] = {"text": output, "correct": output == expected}
            else:
                scores = _candidate_nll(model, prefix, candidates, device, setting)
                ranking = sorted(range(len(scores)), key=lambda index: scores[index]["nats_per_token"])
                tied = scores[ranking[0]]["nats_per_token"] == scores[ranking[1]]["nats_per_token"]
                variants[str(memory).lower()] = {
                    "predicted": ranking[0] if not tied else None,
                    "correct": not tied and ranking[0] == correct,
                    "scores": scores,
                }
        summaries.append({
            "id": case.get("id", len(summaries) + 1),
            "kind": kind,
            "target": expected if kind == "exact" else {"choices": choices, "correct_index": correct},
            "evidence_distance_from_final_query_token": distance,
            "past_attention_only_receptive_field": distance > effective_span,
            "results_by_memory_enabled": variants,
        })
    return {
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "weight_dtype": args.dtype,
        "cases": str(args.cases),
        "cases_sha256": hashlib.sha256(raw).hexdigest(),
        "execution": {"loops": options["loops"], "modulation": options["modulation"]},
        "attention_window": model.config.attention_window,
        "attention_only_receptive_field_tokens_back": effective_span,
        "protocol": (
            "Tokenize evidence, filler, query, and candidate text separately with explicit boundaries. "
            "Exact recall compares a greedy continuation over the expected token count. "
            "Semantic recall ranks supplied paraphrase and distractor choices by mean token NLL. "
            "Provide balanced choices and vary evidence, as models can prefer answers from priors alone."
        ),
        "summary": {
            kind: {
                enabled: {
                    "correct": sum(
                        sample["results_by_memory_enabled"][enabled]["correct"]
                        for sample in summaries if sample["kind"] == kind
                    ),
                    "cases": sum(sample["kind"] == kind for sample in summaries),
                }
                for enabled in ("true", "false")
            }
            for kind in ("exact", "semantic")
        },
        "per_case": summaries,
    }


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def _device_options(parser, *, memory=True):
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--loops", type=_positive)
    parser.add_argument("--modulation", action=argparse.BooleanOptionalAction)
    parser.add_argument("--threads", type=_positive, default=1, help="PyTorch CPU thread count.")
    parser.set_defaults(memory=None)
    if memory:
        parser.add_argument("--memory", action=argparse.BooleanOptionalAction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    count_parser = subcommands.add_parser("counts", help="Count actual parameter tensors on meta.")
    count_parser.add_argument("--config", default="140")
    count_parser.set_defaults(run=counts)

    profile_parser = subcommands.add_parser("profile", help="Profile synthetic greedy inference.")
    _device_options(profile_parser)
    profile_source = profile_parser.add_mutually_exclusive_group()
    profile_source.add_argument("--config", default="tiny")
    profile_source.add_argument("--checkpoint", type=Path)
    profile_parser.add_argument("--prompt-length", type=_positive, default=16)
    profile_parser.add_argument("--new-tokens", type=_positive, default=8)
    profile_parser.add_argument("--batch-size", type=_positive, default=1)
    profile_parser.add_argument("--seed", type=int, default=1)
    profile_parser.add_argument("--warmup", type=int, default=1)
    profile_parser.set_defaults(run=profile)

    score_parser = subcommands.add_parser("score", help="Score the same raw UTF-8 text with each model.")
    _device_options(score_parser)
    score_parser.add_argument("--checkpoint", type=Path, required=True)
    score_parser.add_argument("--files", type=Path, nargs="+", required=True)
    score_parser.add_argument("--ablate", action="store_true")
    score_parser.add_argument("--diagnostics", action="store_true")
    score_parser.add_argument("--gpt2", metavar="MODEL")
    score_parser.add_argument("--gpt2-revision")
    score_parser.add_argument("--gpt2-stride", type=_positive, default=256)
    score_parser.add_argument("--prompt", help="Also print greedy continuations for manual review.")
    score_parser.add_argument("--new-tokens", type=_positive, default=32)
    score_parser.set_defaults(run=score)

    recall_parser = subcommands.add_parser("recall", help="Evaluate exact and semantic long-range recall.")
    _device_options(recall_parser, memory=False)
    recall_parser.add_argument("--checkpoint", type=Path, required=True)
    recall_parser.add_argument("--cases", type=Path, required=True)
    recall_parser.set_defaults(run=recall)

    args = parser.parse_args()
    try:
        if hasattr(args, "threads"):
            torch.set_num_threads(args.threads)
        if getattr(args, "warmup", 0) < 0:
            raise ValueError("--warmup cannot be negative.")
        result = args.run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
