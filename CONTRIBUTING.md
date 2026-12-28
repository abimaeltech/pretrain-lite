# Contributing

Thanks for helping improve `pretrain-lite`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Verification gate

Every change must keep the suite green:

```bash
pytest -q
ruff check .
ruff format --check .
pretrain-lite train --steps 4 --out /tmp/pretrain-lite-smoke
```

## Guidelines

- Keep the engine CPU-runnable. New features need a real behavioral test.
- Do not add stubs, placeholder metrics, or skipped tests that hide missing logic.
- Checkpoint writes must stay atomic (`flush` + `os.fsync` + `os.replace`).
- Resume must restore model, optimizer, scheduler, dataloader cursor, and RNG state.
