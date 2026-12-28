# Architecture

`pretrain-lite` is a small, inspectable pre-training stack. Each module owns one concern and can be tested without the CLI.

```
CLI (train / resume / inspect-checkpoint / generate)
        │
        ▼
   Trainer ──► CosineWarmupScheduler
        │              │
        │              ▼
        ├── CausalLMBatcher (stateful cursor)
        ├── TransformerLM (RoPE, RMSNorm, SwiGLU, GQA)
        └── Atomic checkpoint (fsync + os.replace)
```

## Model

Decoder-only Transformer:

1. Token embedding
2. `n_layers` pre-norm blocks
   - RMSNorm → Grouped-Query Attention with RoPE on Q/K and a causal mask
   - RMSNorm → SwiGLU feed-forward
3. Final RMSNorm and LM head (optional weight tying)

RoPE cosine/sine tables are precomputed up to `max_seq_len` and stored as buffers.

## Training

Each optimizer step:

1. Zero gradients
2. Run `grad_accum_steps` micro-batches; each loss is divided by `grad_accum_steps`
3. Clip the global gradient norm
4. `optimizer.step()` then `scheduler.step()`

The batcher walks a packed token stream with an integer cursor. Wrapping the corpus increments an epoch counter. Both values are checkpointed.

## Checkpoints

Writes go to a temporary file in the destination directory, then:

1. `flush()` and `os.fsync()` the file
2. `os.replace()` onto the final path
3. `fsync` the directory on POSIX

A checkpoint stores model weights, optimizer state, scheduler state, completed step count, dataloader cursor, Python/`torch` RNG, configs, and metrics. Training also writes `ckpt-step-XXXXXX.pt` so a run can resume from a mid-point with the original schedule horizon.
