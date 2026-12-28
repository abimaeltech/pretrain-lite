"""CLI smoke tests: train, inspect, resume, and generate on CPU."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from pretrain_lite.checkpoint import load_checkpoint
from pretrain_lite.cli import main


def test_cli_train_inspect_resume_generate(tmp_path: Path, capsys) -> None:
    out = tmp_path / "run"
    rc = main(
        [
            "train",
            "--steps",
            "4",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--d-model",
            "32",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--n-kv-heads",
            "2",
            "--d-ff",
            "64",
            "--max-seq-len",
            "16",
            "--warmup-steps",
            "1",
            "--checkpoint-every",
            "2",
            "--log-every",
            "1",
            "--out",
            str(out),
            "--seed",
            "7",
        ]
    )
    assert rc == 0
    ckpt = out / "ckpt.pt"
    assert ckpt.is_file()
    train_out = capsys.readouterr().out
    assert "pretrain-lite train" in train_out
    assert "step" in train_out
    assert "done" in train_out

    rc = main(["inspect-checkpoint", "--checkpoint", str(ckpt)])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["step"] == 4
    assert info["parameters"] > 0
    assert "python" in info["rng_keys"]
    assert "torch" in info["rng_keys"]
    assert info["dataloader"]["cursor"] >= 0

    rc = main(
        [
            "resume",
            "--checkpoint",
            str(ckpt),
            "--steps",
            "6",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    resume_out = capsys.readouterr().out
    assert "from_step=4" in resume_out
    assert "target_steps=6" in resume_out

    rc = main(["inspect-checkpoint", "--checkpoint", str(ckpt)])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["step"] == 6
    assert (out / "ckpt-step-000002.pt").is_file()
    assert (out / "ckpt-step-000004.pt").is_file()

    rc = main(
        [
            "generate",
            "--checkpoint",
            str(ckpt),
            "--prompt",
            "The ",
            "--max-new-tokens",
            "8",
            "--temperature",
            "0",
            "--seed",
            "0",
        ]
    )
    assert rc == 0
    generated = capsys.readouterr().out
    assert generated.startswith("The ")
    assert len(generated) > len("The ")


def test_cli_exact_resume_from_mid_checkpoint(tmp_path: Path) -> None:
    common = [
        "--batch-size",
        "2",
        "--seq-len",
        "8",
        "--d-model",
        "32",
        "--n-layers",
        "1",
        "--n-heads",
        "4",
        "--n-kv-heads",
        "2",
        "--d-ff",
        "64",
        "--max-seq-len",
        "16",
        "--warmup-steps",
        "2",
        "--log-every",
        "100",
        "--seed",
        "11",
        "--steps",
        "6",
    ]
    full_dir = tmp_path / "full"
    part_dir = tmp_path / "part"
    assert main(["train", *common, "--checkpoint-every", "6", "--out", str(full_dir)]) == 0
    assert main(["train", *common, "--checkpoint-every", "3", "--out", str(part_dir)]) == 0
    mid = part_dir / "ckpt-step-000003.pt"
    assert mid.is_file()
    assert main(["resume", "--checkpoint", str(mid)]) == 0

    full = load_checkpoint(full_dir / "ckpt.pt")
    resumed = load_checkpoint(part_dir / "ckpt.pt")
    assert full["metrics"]["losses"] == resumed["metrics"]["losses"]
    for key, tensor in full["model"].items():
        assert torch.equal(tensor, resumed["model"][key])


def test_cli_rejects_invalid_gqa(capsys) -> None:
    rc = main(["train", "--n-heads", "4", "--n-kv-heads", "3", "--steps", "1"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "divisible" in err


def test_cli_missing_checkpoint_returns_error(tmp_path: Path, capsys) -> None:
    rc = main(["inspect-checkpoint", "--checkpoint", str(tmp_path / "nope.pt")])
    assert rc == 1
    assert "not found" in capsys.readouterr().err
