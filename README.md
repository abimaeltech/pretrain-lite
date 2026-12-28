# pretrain-lite

Lean, CPU-friendly pre-training engine for a modern decoder-only Transformer. The stack is real PyTorch math end to end: RoPE, RMSNorm, SwiGLU, grouped-query attention, cosine warmup, gradient accumulation, and atomic checkpoints that resume to identical weights and losses.

Part of the [abimaeltech AI Training Suite](https://github.com/abimaeltech) (NEURON: pre-training and SFT).

## Architecture

```mermaid
flowchart LR
    CLI["CLI<br/>train / resume / inspect-checkpoint / generate"]
    Trainer["Trainer<br/>grad accum + clip"]
    Sched["CosineWarmupScheduler"]
    Data["CausalLMBatcher<br/>stateful cursor"]
    Model["TransformerLM"]
    Ckpt["Atomic checkpoint<br/>fsync + os.replace"]

    CLI --> Trainer
    Trainer --> Sched
    Trainer --> Data
    Trainer --> Model
    Trainer --> Ckpt
    Model --> RoPE["RoPE on Q/K"]
    Model --> RMS["RMSNorm"]
    Model --> GQA["GQA + causal mask"]
    Model --> SwiGLU["SwiGLU FFN"]
```

Each block is pre-norm: `x + GQA(RMSNorm(x))`, then `x + SwiGLU(RMSNorm(x))`. The LM head can share weights with the token embedding.

## Features

- **RoPE** with precomputed cosine/sine caches, applied to queries and keys
- **RMSNorm** with learnable scale and epsilon
- **SwiGLU** feed-forward: `W_down(silu(W_gate(x)) * W_up(x))`
- **GQA** with configurable `n_heads` / `n_kv_heads` (`n_heads % n_kv_heads == 0`), causal masking, and KV head expansion
- **Gradient accumulation** with loss scaling and global gradient-norm clipping
- **Cosine warmup schedule** with serializable step state
- **Deterministic causal-LM batcher** with a cursor and epoch for exact resume
- **Atomic checkpoints** that persist model, optimizer, scheduler, step, dataloader, RNG, configs, and metrics
- Byte-level tokenizer and a built-in corpus so the CLI trains on CPU with no extra files

## Installation

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## CLI

Train on the built-in corpus:

```bash
pretrain-lite train --steps 40 --checkpoint-every 10 --log-every 10 --out runs/demo --seed 42
```

Inspect, resume from a mid-run checkpoint, and generate:

```bash
pretrain-lite inspect-checkpoint --checkpoint runs/demo/ckpt-step-000010.pt
pretrain-lite resume --checkpoint runs/demo/ckpt-step-000010.pt
pretrain-lite generate --checkpoint runs/demo/ckpt.pt --prompt "The " --max-new-tokens 32 --temperature 0.9 --seed 0
```

Optional UTF-8 text corpus: `--data path/to/corpus.txt`.

## Python API

```python
from pretrain_lite import ModelConfig, TrainConfig, Trainer, load_checkpoint

model_cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=64)
train_cfg = TrainConfig(batch_size=4, seq_len=32, max_steps=20, warmup_steps=4, out_dir="runs/api")

trainer = Trainer(model_cfg, train_cfg)
trainer.fit(max_steps=10, checkpoint_path="runs/api/ckpt.pt")

resumed = Trainer(model_cfg, train_cfg)
resumed.load("runs/api/ckpt.pt")
resumed.fit(max_steps=20, checkpoint_path="runs/api/ckpt.pt")

payload = load_checkpoint("runs/api/ckpt.pt")
print(payload["step"], payload["metrics"]["losses"][-1])
```

## CPU results

Measured in this environment: Python 3.12.3, PyTorch 2.16.0+cpu, 4 CPU threads. Default CLI model: 90,432 parameters, byte vocab 256, `d_model=64`, 2 layers, 4 query heads, 2 KV heads, built-in corpus of 1,280 tokens.

### Verification gate

```text
$ pytest -q
................................................                         [100%]
48 passed

$ ruff check .
All checks passed!

$ ruff format --check .
33 files already formatted
```

### Training, checkpoint, resume

```text
$ pretrain-lite train --steps 8 --checkpoint-every 4 --log-every 1 --out /tmp/pretrain-lite-smoke --seed 42
pretrain-lite train  params=90432  device=cpu  tokens=1280
step    1/8  loss 5.542786  lr 7.500000e-04  grad_norm 2.5708
step    2/8  loss 5.397690  lr 1.500000e-03  grad_norm 2.1835
step    3/8  loss 5.255386  lr 2.250000e-03  grad_norm 2.4361
step    4/8  loss 5.046332  lr 3.000000e-03  grad_norm 2.1130
step    5/8  loss 4.821730  lr 3.000000e-03  grad_norm 1.9197
step    6/8  loss 4.580798  lr 2.604594e-03  grad_norm 1.7652
step    7/8  loss 4.439535  lr 1.650000e-03  grad_norm 1.7865
step    8/8  loss 4.582313  lr 6.954058e-04  grad_norm 2.1514
done  steps=8  final_loss=4.582313  tokens/s=10882.0  elapsed=0.094s  ckpt=/tmp/pretrain-lite-smoke/ckpt.pt

$ pretrain-lite resume --checkpoint /tmp/pretrain-lite-smoke/ckpt-step-000004.pt
pretrain-lite resume  from_step=4  target_steps=8  cursor=512  epoch=0
step    5/8  loss 4.821730  lr 3.000000e-03  grad_norm 1.9197
step    6/8  loss 4.580798  lr 2.604594e-03  grad_norm 1.7652
step    7/8  loss 4.439535  lr 1.650000e-03  grad_norm 1.7865
step    8/8  loss 4.582313  lr 6.954058e-04  grad_norm 2.1514
```

An uninterrupted 8-step run and a run interrupted at step 4, then resumed, produced identical loss traces and bitwise-identical weights:

```text
uninterrupted_losses [5.542786, 5.39769, 5.255386, 5.046332, 4.82173, 4.580798, 4.439535, 4.582313]
resumed_losses       [5.542786, 5.39769, 5.255386, 5.046332, 4.82173, 4.580798, 4.439535, 4.582313]
losses_identical True
weights_identical True
```

The same property is locked by `tests/test_resume.py` and `tests/test_cli.py::test_cli_exact_resume_from_mid_checkpoint`.

### Longer CPU run

```text
$ pretrain-lite train --steps 40 --checkpoint-every 20 --log-every 10 --out /tmp/pretrain-lite-bench --seed 42
pretrain-lite train  params=90432  device=cpu  tokens=1280
step   10/40  loss 3.859130  lr 2.873516e-03  grad_norm 1.5731
step   20/40  loss 3.252816  lr 1.999406e-03  grad_norm 0.5959
step   30/40  loss 3.215489  lr 8.756718e-04  grad_norm 0.7020
step   40/40  loss 3.143612  lr 3.051372e-04  grad_norm 0.6498
done  steps=40  final_loss=3.143612  tokens/s=18657.9  elapsed=0.274s  ckpt=/tmp/pretrain-lite-bench/ckpt.pt

$ pretrain-lite train --steps 200 --checkpoint-every 50 --log-every 50 --out /tmp/pretrain-lite-200 --seed 42
step   50/200  loss 3.225444  lr 2.663794e-03  grad_norm 0.8243
step  100/200  loss 3.071487  lr 1.714891e-03  grad_norm 0.5638
step  150/200  loss 2.974556  lr 7.264925e-04  grad_norm 0.5370
step  200/200  loss 3.024583  lr 3.001734e-04  grad_norm 0.7335
done  steps=200  final_loss=3.024583  tokens/s=20359.4  elapsed=1.257s
```

Random-init cross-entropy on 256 byte classes is about `ln(256) ≈ 5.545`. The 8-step smoke run starts at `5.542786`. After 200 steps on the tiny built-in corpus, greedy decoding still prefers spaces; temperature sampling from the same checkpoint produced:

```text
prompt "The "  temperature 0.9  seed 0
'The dmm cmaaid-yt.aoTtaeftrsod\nihlna'
```

A separate overfit check on the repeating byte string `abcd...` drove loss from `5.5547` to `0.0045` in 80 steps and greedily generated `abcdabcdabcdabcd`.

Throughput numbers above are short CPU wall-clock measurements, not a hardware-normalized benchmark.

## Project structure

```text
src/pretrain_lite/
  attention.py      GQA, causal mask, KV expansion
  checkpoint.py     atomic save/load, RNG capture
  cli.py            train / resume / inspect-checkpoint / generate
  config.py         ModelConfig, TrainConfig
  corpus.py         built-in byte corpus
  data.py           token stream and stateful batcher
  ffn.py            SwiGLU
  generate.py       autoregressive decoding
  model.py          TransformerLM
  rmsnorm.py        RMSNorm
  rope.py           RoPE caches and rotate_half
  scheduler.py      linear warmup + cosine decay
  trainer.py        accumulation, clipping, fit/resume
tests/              behavioral unit and CLI tests
docs/architecture.md
```

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Abimael Silva.
