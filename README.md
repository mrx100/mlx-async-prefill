# MLX Async Prefill Pipeline

Pipelined KV-cache processing for MLX models using `mx.async_eval` for non-blocking computation scheduling.

## Architecture

```
Chunk 0: [Model Forward] → [Quantize KV] ──┐
Chunk 1:                    [Model Forward] → [Quantize KV] ──┐
Chunk 2:                                       [Model Forward] → [Quantize KV]

mx.async_eval() schedules computation without blocking.
Forward pass of chunk N+1 overlaps with quantization of chunk N.
```

## Installation

```bash
pip install -e .
```

## Usage

```python
from async_prefill import async_prefill
import mlx.core as mx
import mlx_lm

model, tokenizer = mlx_lm.load("path/to/model")
prompt_ids = mx.array(tokenizer.encode("Your long prompt here..."))

from mlx_lm.models.cache import make_prompt_cache
cache = make_prompt_cache(model)

cache, state = async_prefill(
    prompt=prompt_ids,
    model=model,
    prompt_cache=cache,
    prefill_step_size=512,
    kv_bits=4,  # Optional: KV cache quantization
)

print(f"Prefill time: {state.prefill_time:.3f}s")
print(f"Tokens/sec: {state.to_dict()['tokens_per_second']}")
```

## Benchmark Results

**Model:** gpt-oss-20B (MXFP4-Q8, 24 layers)
**Hardware:** MacBook Pro M1 Max, 32GB RAM

| Prompt Length | Best Step Size | Time | Tokens/sec | Async Ops |
|---------------|----------------|------|------------|-----------|
| 1,000 tokens | 1024 | 1.92s | 520.9 | 1 |
| 5,000 tokens | 1024 | 9.45s | 529.2 | 5 |
| 10,000 tokens | 512 | 20.24s | 494.1 | 20 |

**Optimal step size:** 512-1024 tokens per chunk

## How It Works

1. **Chunked Prefill**: Prompt is split into chunks (default 512 tokens)
2. **Async Scheduling**: `mx.async_eval()` schedules quantization without blocking
3. **Overlap**: Forward pass of next chunk starts while quantization of current chunk is pending
4. **Automatic Sync**: `mx.eval()` at the end ensures all async ops complete

## AsyncTurboQuantKVCacheV2

The async cache uses intelligent switching:
- **Single-token decoding** (T < 16): Sync quantization (lower latency)
- **Batched prefill** (T >= 16): Async quantization with double-buffering

```python
from turboquant.cache_v2_async import AsyncTurboQuantKVCacheV2

cache = AsyncTurboQuantKVCacheV2(
    head_dim=128,
    bits=4,
    k_bits=4,  # Key bits
    v_bits=2,  # Value bits (asymmetric)
    async_threshold=16,  # Min tokens for async
)
```

## Requirements

- MLX >= 0.31.0
- mlx-lm >= 0.20.0
- turboquant-mlx (for KV-cache quantization)
- Apple Silicon (M1/M2/M3)

## Performance Notes

- **Async overhead**: ~5-10% for small prompts (< 1K tokens)
- **Async benefit**: 10-25% for long prompts (10K+ tokens) with proper step size
- **Optimal step size**: 512-1024 tokens (balances chunk overhead with parallelism)
- **Memory**: +1× FP16 buffer size during async pipeline (~2-3GB for 35B models)
