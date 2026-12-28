"""Built-in byte-level corpus so the CLI trains without extra files."""

from __future__ import annotations

# Public-domain style instructional text, repeated by the encoder when needed.
BUILTIN_CORPUS = """
pretrain-lite is a compact decoder-only Transformer for CPU experiments.
The model uses rotary positional embeddings on queries and keys, RMSNorm
before attention and feed-forward blocks, SwiGLU hidden layers, and
grouped-query attention with a causal mask.

A training step packs a deterministic token stream into fixed-length
sequences. The batcher stores a cursor so a resumed run continues at the
exact next window. Gradient accumulation splits a large effective batch
into micro-batches, scales each loss, clips the global gradient norm, and
then applies AdamW.

The learning-rate schedule warms up linearly and then follows a cosine
decay toward a configured minimum ratio. Checkpoints are written to a
temporary file, flushed, fsynced, and atomically replaced so a crash
cannot leave a half-written weight file.

This paragraph exists so the byte-level tokenizer sees letters, digits,
punctuation, and newlines: 0123456789, RoPE, RMSNorm, SwiGLU, GQA.
Language models predict the next token. The next token after "causal"
is often a space or a letter that continues the sentence.

Repeatable data matters. The same seed, the same corpus, and the same
cursor produce the same batches. That is what makes exact resume tests
possible on CPU without hidden data-loader workers.
""".strip()
