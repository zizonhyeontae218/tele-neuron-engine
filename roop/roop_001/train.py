"""Pretrain Roop on disjoint local text splits or the offline tiny fixture."""

import argparse
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import tomllib

import torch
from torch.nn import functional as F

from .checkpoint import capture_rng, load_checkpoint, restore_rng, save_checkpoint
from .config import RoopConfig, load_config
from .data import TokenStream, load_corpus, load_tokenizer, tokenizer_from_record
from .model import RoopModel


def resolve_precision(device_name: str, dtype_name: str) -> tuple[torch.device, str]:
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Choose a CPU or CUDA device.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this PyTorch installation.")
        index = torch.cuda.current_device() if device.index is None else device.index
        device = torch.device("cuda", index)
        with torch.cuda.device(device):
            bf16_supported = torch.cuda.is_bf16_supported(including_emulation=False)
        if dtype_name == "bf16" and not bf16_supported:
            raise ValueError("This CUDA device lacks native BF16 support. Use --dtype fp32.")
    else:
        device = torch.device("cpu")
        bf16_supported = False
    if dtype_name == "auto":
        dtype_name = "bf16" if bf16_supported else "fp32"
    return device, dtype_name


def _settings(args: argparse.Namespace, config: RoopConfig) -> dict:
    tiny = config.vocab_size == 260
    defaults = {
        "steps": 12 if tiny else 1000,
        "batch_size": 4 if tiny else 1,
        "seq_len": 32 if tiny else 256,
        "seed": 42,
        "device": "auto",
        "dtype": "auto",
        "lr": 3e-3 if tiny else 3e-4,
        "warmup_steps": 2 if tiny else 100,
        "accum_steps": 1,
        "clip_grad": 1.0,
        "weight_decay": 0.1,
        "val_batches": 2,
        "eval_every": 0,
        "threads": 1,
        "gradient_checkpointing": not tiny,
        "train_file": None,
        "valid_file": None,
        "source": None,
        "license": None,
        "dataset_version": None,
    }
    external = {}
    if args.training_config is not None:
        with args.training_config.open("rb") as source:
            config_file = tomllib.load(source)
        if set(config_file) != {"training"} or not isinstance(config_file["training"], dict):
            raise ValueError("The training config must contain one [training] table.")
        external = config_file["training"]
        for name, value in external.items():
            if name not in defaults:
                raise ValueError(f"Unknown [training] setting: {name}")
            default = defaults[name]
            allowed_types = (int, float) if type(default) is float else (type(default) if default is not None else str,)
            if type(value) not in allowed_types:
                raise ValueError(f"Invalid value type for [training].{name}.")
        for name in ("train_file", "valid_file"):
            if name in external:
                external[name] = str(args.training_config.parent / external[name])
    settings = {
        name: value if (value := getattr(args, name)) is not None else external.get(name, default)
        for name, default in defaults.items()
    }
    if args.warmup_steps is None and "warmup_steps" not in external:
        settings["warmup_steps"] = min(settings["warmup_steps"], settings["steps"])
    for name in ("train_file", "valid_file"):
        if settings[name] is not None:
            settings[name] = str(Path(settings[name]).resolve())
    return settings


def _validate_settings(settings: dict) -> None:
    if settings["dtype"] not in {"auto", "bf16", "fp32"}:
        raise ValueError("Choose --dtype auto, bf16, or fp32.")
    for name in ("batch_size", "seq_len", "accum_steps", "steps", "val_batches", "threads"):
        if settings[name] < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive.")
    if not 0 <= settings["warmup_steps"] <= settings["steps"]:
        raise ValueError("--warmup-steps must be between zero and --steps.")
    if not 0 <= settings["seed"] < 2**63 - 1 or settings["eval_every"] < 0:
        raise ValueError("Use a nonnegative --seed below 2**63 - 1 and a nonnegative --eval-every.")
    for name in ("lr", "weight_decay", "clip_grad"):
        if not math.isfinite(settings[name]) or settings[name] < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and nonnegative.")
    if settings["lr"] == 0 or settings["clip_grad"] == 0:
        raise ValueError("--lr and --clip-grad must be positive.")


def _lr_factor(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))


def _batch_loss(
    model: RoopModel,
    stream: TokenStream,
    rng: torch.Generator,
    device: torch.device,
    settings: dict,
) -> torch.Tensor:
    tokens, targets = stream.batch(settings["batch_size"], settings["seq_len"], rng, device)
    with torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=settings["dtype"] == "bf16"
    ):
        logits = model(tokens).logits
    return F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())


@torch.no_grad()
def _validation_loss(model: RoopModel, stream: TokenStream, device: torch.device, settings: dict) -> float:
    model.eval()
    rng = torch.Generator().manual_seed(settings["seed"] + 1)
    losses = [
        _batch_loss(model, stream, rng, device, settings)
        for _ in range(settings["val_batches"])
    ]
    model.train()
    loss = torch.stack(losses).mean().item()
    if not math.isfinite(loss):
        raise FloatingPointError("Validation loss is not finite.")
    return loss


def _print_metrics(**metrics) -> None:
    print(json.dumps(metrics, ensure_ascii=True), flush=True)


def _training_corpus(settings: dict):
    return load_corpus(
        settings["train_file"], settings["valid_file"], source=settings["source"],
        license=settings["license"], dataset_version=settings["dataset_version"],
    )


def verify_checkpoint(path: Path) -> None:
    """Replay the fixed validation batches from the saved final checkpoint."""
    payload = load_checkpoint(path, mmap=True)
    training = payload["training"]
    settings = training["settings"]
    if training["step"] != settings["steps"]:
        raise ValueError("Verification requires the final training step.")

    corpus = _training_corpus(settings)
    if payload["provenance"] != corpus.provenance:
        raise ValueError("The current corpus differs from the checkpoint's training corpus.")
    tokenizer = tokenizer_from_record(payload["tokenizer"])
    config = RoopConfig(**payload["config"])
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Checkpoint tokenizer vocabulary and model configuration differ.")
    model = RoopModel(config)
    model.load_state_dict(payload["model"])
    del payload
    device = torch.device(settings["device"])
    stream = TokenStream(corpus.records("valid"), tokenizer)
    loss = _validation_loss(model.to(device), stream, device, settings)
    reference = training.get("validation_loss")
    matched = None if reference is None else math.isclose(loss, reference, rel_tol=1e-5, abs_tol=1e-6)
    report = {
        "verification": "failed" if matched is False else "passed",
        "checkpoint": path.name,
        "model_name": config.model_name,
        "step": training["step"],
        "device": str(device),
        "dtype": settings["dtype"],
        "validation_batches": settings["val_batches"],
        "validation_seed": settings["seed"] + 1,
        "validation_sha256": corpus.provenance["valid_sha256"],
        "initial_validation_loss": training.get("initial_validation_loss"),
        "recorded_final_validation_loss": reference,
        "replayed_validation_loss": loss,
        "matched_recorded_loss": matched,
    }
    report_path = path.with_suffix(".verification.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_metrics(**report, report=str(report_path))
    if matched is False:
        raise ValueError("Final checkpoint did not reproduce the recorded validation loss.")


def train(args: argparse.Namespace) -> Path | None:
    resume = None
    schedule_start = 0
    extending = args.extend_to is not None
    if extending and args.resume is None:
        raise ValueError("--extend-to requires a completed --resume checkpoint.")
    if args.resume is not None:
        resume = load_checkpoint(args.resume)
        config = RoopConfig(**resume["config"])
        training = resume["training"]
        settings = dict(training["settings"])
        schedule_start = training.get("schedule_start", 0)
        if (args.config is not None and not extending) or args.training_config is not None or args.tokenizer is not None or any(
            getattr(args, name) is not None for name in settings
        ):
            raise ValueError("--resume restores training options. Set only output and checkpoint controls.")
        if extending:
            if training["step"] != settings["steps"] or args.extend_to <= training["step"]:
                raise ValueError("--extend-to must exceed the final step of a completed checkpoint.")
            if args.config is not None:
                named_config = load_config(args.config)
                if replace(config, model_name=named_config.model_name) != named_config:
                    raise ValueError("An extension must preserve the checkpoint architecture.")
                config = named_config
            schedule_start = training["step"]
            settings["steps"] = args.extend_to
        tokenizer = tokenizer_from_record(resume["tokenizer"])
    else:
        config = load_config(args.config or "tiny")
        settings = _settings(args, config)
        tokenizer = load_tokenizer(args.tokenizer)

    _validate_settings(settings)
    if args.checkpoint_every < 0:
        raise ValueError("--checkpoint-every must be nonnegative.")
    output = args.output or args.resume or Path(".runs/roop_001.pt")
    if output.exists() and (args.resume is None or output.resolve() != args.resume.resolve()):
        raise FileExistsError(f"Checkpoint already exists: {output}")
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(f"Config vocabulary ({config.vocab_size}) differs from tokenizer ({tokenizer.vocab_size}).")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device, precision = resolve_precision(settings["device"], settings["dtype"])
    settings.update(device=str(device), dtype=precision)
    corpus = _training_corpus(settings)
    tokenizer_record = tokenizer.to_record()
    if tokenizer_record["kind"] == "bpe":
        if any(tokenizer_record["provenance"].get(key) != value for key, value in corpus.provenance.items()):
            raise ValueError("BPE provenance differs from the training text splits.")
    if resume is not None and resume["provenance"] != corpus.provenance:
        raise ValueError("The current corpus differs from the checkpoint's training corpus.")
    train_stream = TokenStream(corpus.records("train"), tokenizer)
    valid_stream = TokenStream(corpus.records("valid"), tokenizer)
    if min(len(train_stream.ids), len(valid_stream.ids)) <= settings["seq_len"]:
        raise ValueError("Each split must exceed --seq-len in encoded tokens.")

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(settings["threads"])
    torch.manual_seed(settings["seed"])
    sampler = torch.Generator().manual_seed(settings["seed"])
    model = RoopModel(config).to(device)
    model.set_gradient_checkpointing(settings["gradient_checkpointing"])
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    steps = settings["steps"]
    phase_steps = steps - schedule_start
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _lr_factor(step, phase_steps, min(settings["warmup_steps"], phase_steps)),
    )
    completed = 0
    initial_validation_loss = None
    if resume is not None:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        if extending:
            for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr(), strict=True):
                group["lr"] = lr
        else:
            scheduler.load_state_dict(resume["scheduler"])
        completed = resume["training"]["step"]
        initial_validation_loss = resume["training"].get("initial_validation_loss")
        restore_rng(resume["rng"], device, sampler)
        del resume

    stop = steps if args.stop_after is None else args.stop_after
    if not max(completed, 1) <= stop <= steps:
        raise ValueError("--stop-after must be within the remaining optimizer step range.")
    _print_metrics(model=config.model_name, device=str(device), dtype=precision,
                   step=completed, planned_steps=steps, schedule_start=schedule_start)
    if completed == 0:
        initial_validation_loss = _validation_loss(model, valid_stream, device, settings)
        _print_metrics(step=0, validation_loss=initial_validation_loss)

    tokens_per_step = settings["batch_size"] * settings["seq_len"] * settings["accum_steps"]
    for step in range(completed + 1, stop + 1):
        optimizer.zero_grad(set_to_none=True)
        train_loss = torch.zeros((), device=device)
        for _ in range(settings["accum_steps"]):
            loss = _batch_loss(model, train_stream, sampler, device, settings) / settings["accum_steps"]
            train_loss += loss.detach()
            loss.backward()
        loss_value = train_loss.item()
        if not math.isfinite(loss_value):
            raise FloatingPointError("Training loss is not finite.")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip_grad"], error_if_nonfinite=True)
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        metrics = dict(step=step, train_loss=loss_value, grad_norm=grad_norm.item(), lr=lr, tokens=step * tokens_per_step)
        if step == stop or (settings["eval_every"] and step % settings["eval_every"] == 0):
            metrics["validation_loss"] = _validation_loss(model, valid_stream, device, settings)
        _print_metrics(**metrics)

        if step == stop or (args.checkpoint_every and step % args.checkpoint_every == 0):
            save_checkpoint(output, {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "training": {
                    "settings": settings,
                    "step": step,
                    "schedule_start": schedule_start,
                    "initial_validation_loss": initial_validation_loss,
                    "validation_loss": metrics.get("validation_loss"),
                },
                "config": asdict(config),
                "tokenizer": tokenizer_record,
                "provenance": corpus.provenance,
                "rng": capture_rng(device, sampler),
            })
            _print_metrics(step=step, checkpoint=str(output))

    if completed == steps:
        return args.resume
    return output if stop == steps else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Model config path or preset (140, 540, tiny). Defaults to tiny.")
    parser.add_argument("--training-config", type=Path, help="TOML [training] settings. Explicit CLI arguments take precedence.")
    parser.add_argument("--tokenizer", type=Path, help="Byte-level BPE record. Defaults to the tiny byte tokenizer.")
    for name in ("train-file", "valid-file", "source", "license", "dataset-version"):
        parser.add_argument(f"--{name}")
    for name in ("steps", "batch-size", "seq-len", "seed", "warmup-steps", "accum-steps",
                 "val-batches", "eval-every", "threads"):
        parser.add_argument(f"--{name}", type=int)
    for name in ("lr", "weight-decay", "clip-grad"):
        parser.add_argument(f"--{name}", type=float)
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp32"))
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--extend-to", type=int, help="Extend a completed checkpoint to this total step with a new LR schedule.")
    parser.add_argument("--checkpoint-every", type=int, default=0, help="Save after this many optimizer updates.")
    parser.add_argument("--stop-after", type=int, help="Stop on this optimizer step without changing the LR schedule.")
    parser.add_argument("--verify", action="store_true", help="Reload and validate the checkpoint after the final step.")
    args = parser.parse_args()
    try:
        final_checkpoint = train(args)
        if args.verify:
            if final_checkpoint is None:
                _print_metrics(verification="deferred", planned_completion="final_training_step")
            else:
                verify_checkpoint(final_checkpoint)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
