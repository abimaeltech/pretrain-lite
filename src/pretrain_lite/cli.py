"""Command-line interface for pretrain-lite."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pretrain_lite.checkpoint import load_checkpoint
from pretrain_lite.config import ModelConfig, TrainConfig
from pretrain_lite.generate import generate_from_checkpoint
from pretrain_lite.model import TransformerLM
from pretrain_lite.trainer import Trainer, build_trainer_from_checkpoint


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-kv-heads", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--tie-weights", action=argparse.BooleanOptionalAction, default=True)


def _add_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--out", type=str, default="runs/default")
    parser.add_argument("--data", type=str, default=None, help="Optional UTF-8 text corpus")
    parser.add_argument("--device", type=str, default="cpu")


def _model_config_from_args(args: argparse.Namespace) -> ModelConfig:
    return ModelConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
        tie_weights=args.tie_weights,
    )


def _train_config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        grad_accum_steps=args.grad_accum_steps,
        max_steps=args.steps,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        log_every=args.log_every,
        checkpoint_every=args.checkpoint_every,
        out_dir=args.out,
        data_path=args.data,
        device=args.device,
    )


def cmd_train(args: argparse.Namespace) -> int:
    model_config = _model_config_from_args(args)
    train_config = _train_config_from_args(args)
    Path(train_config.out_dir).mkdir(parents=True, exist_ok=True)
    trainer = Trainer(model_config, train_config)
    print(
        f"pretrain-lite train  params={trainer.model.count_parameters()}  "
        f"device={train_config.device}  tokens={trainer.tokens.numel()}",
        flush=True,
    )
    trainer.fit(checkpoint_path=Path(train_config.out_dir) / "ckpt.pt")
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    trainer = build_trainer_from_checkpoint(
        args.checkpoint,
        max_steps=args.steps,
        out_dir=args.out,
        device=args.device,
    )
    if trainer.step >= trainer.train_config.max_steps:
        raise ValueError(
            "checkpoint already reached max_steps; pass --steps with a larger target to continue"
        )
    print(
        f"pretrain-lite resume  from_step={trainer.step}  "
        f"target_steps={trainer.train_config.max_steps}  "
        f"cursor={trainer.batcher.cursor}  epoch={trainer.batcher.epoch}",
        flush=True,
    )
    latest = Path(trainer.train_config.out_dir) / "ckpt.pt"
    trainer.fit(checkpoint_path=latest)
    return 0


def cmd_inspect_checkpoint(args: argparse.Namespace) -> int:
    payload = load_checkpoint(args.checkpoint, map_location="cpu")
    model_config = ModelConfig.from_dict(payload["model_config"])
    model = TransformerLM(model_config)
    model.load_state_dict(payload["model"])
    losses = payload["metrics"].get("losses", [])
    info = {
        "path": str(args.checkpoint),
        "format_version": payload.get("format_version"),
        "step": payload["step"],
        "parameters": model.count_parameters(),
        "model_config": payload["model_config"],
        "train_config": payload["train_config"],
        "dataloader": payload["dataloader"],
        "n_losses": len(losses),
        "last_loss": losses[-1] if losses else None,
        "tokens_seen": payload["metrics"].get("tokens_seen"),
        "optimizer_param_groups": len(payload["optimizer"].get("param_groups", [])),
        "scheduler": payload["scheduler"],
        "rng_keys": sorted(payload["rng"].keys()),
    }
    print(json.dumps(info, indent=2, default=str))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    text = generate_from_checkpoint(
        checkpoint_path=args.checkpoint,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
        device=args.device,
    )
    print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pretrain-lite",
        description="CPU-friendly modern Transformer pre-training engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train a new model from scratch")
    _add_model_args(train)
    _add_train_args(train)
    train.set_defaults(func=cmd_train)

    resume = sub.add_parser("resume", help="Resume training from an atomic checkpoint")
    resume.add_argument("--checkpoint", required=True)
    resume.add_argument("--steps", type=int, default=None, help="Target total optimizer steps")
    resume.add_argument("--out", type=str, default=None)
    resume.add_argument("--device", type=str, default="cpu")
    resume.set_defaults(func=cmd_resume)

    inspect = sub.add_parser("inspect-checkpoint", help="Print checkpoint metadata")
    inspect.add_argument("--checkpoint", required=True)
    inspect.set_defaults(func=cmd_inspect_checkpoint)

    generate = sub.add_parser("generate", help="Sample text from a checkpoint")
    generate.add_argument("--checkpoint", required=True)
    generate.add_argument("--prompt", type=str, default="The ")
    generate.add_argument("--max-new-tokens", type=int, default=32)
    generate.add_argument("--temperature", type=float, default=0.0)
    generate.add_argument("--top-k", type=int, default=None)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--device", type=str, default="cpu")
    generate.set_defaults(func=cmd_generate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
