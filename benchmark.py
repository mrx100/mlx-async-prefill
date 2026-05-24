#!/usr/bin/env python3
"""Benchmark async prefill vs sync prefill."""

import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache

# Add turboquant to path
_TQ_DIR = Path.home() / "workspace" / "turboquant-mlx"
sys.path.insert(0, str(_TQ_DIR))

from async_prefill import AsyncPrefillPipeline


def generate_test_prompt(n_tokens: int) -> str:
    """Generate a test prompt of approximately n_tokens."""
    # Rough estimate: ~1.3 tokens per word in English
    n_words = int(n_tokens / 1.3)
    words = ["The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog", "."]
    return " ".join(words * (n_words // len(words) + 1))[:n_words * 6]


def benchmark_prefill(model, tokenizer, prompt_ids, chunk_size=256, n_streams=2):
    """Benchmark sync vs async prefill."""
    n_tokens = len(prompt_ids)
    print(f"\n{'='*60}")
    print(f"Benchmarking prefill: {n_tokens} tokens")
    print(f"{'='*60}")
    
    # Sync baseline
    cache = make_prompt_cache(model)
    start = time.perf_counter()
    # Process prompt through model
    for _ in mlx_lm.generate.generate_step(
        prompt=prompt_ids,
        model=model,
        max_tokens=1,
        prompt_cache=cache,
    ):
        pass
    sync_time = time.perf_counter() - start
    print(f"Sync prefill: {sync_time:.3f}s")
    
    # Async variants
    results = []
    for cs in [128, 256, 512]:
        for ns in [2, 4]:
            cache = make_prompt_cache(model)
            pipeline = AsyncPrefillPipeline(
                model=model,
                tokenizer=tokenizer,
                cache=cache,
                chunk_size=cs,
                n_streams=ns,
            )
            
            start = time.perf_counter()
            pipeline.prefill(prompt_ids)
            async_time = time.perf_counter() - start
            
            speedup = (sync_time - async_time) / sync_time * 100
            print(f"Async (chunk={cs}, streams={ns}): {async_time:.3f}s ({speedup:+.1f}%)")
            
            results.append({
                "chunk_size": cs,
                "n_streams": ns,
                "time": async_time,
                "speedup": speedup,
            })
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark async prefill pipeline")
    parser.add_argument("--model", required=True, help="Path to model directory")
    parser.add_argument("--prompt-length", type=int, default=10000, help="Test prompt length in tokens")
    parser.add_argument("--prompt-file", type=str, help="Path to prompt file (overrides --prompt-length)")
    args = parser.parse_args()
    
    print(f"Loading model: {args.model}")
    model, tokenizer = mlx_lm.load(args.model)
    print(f"Model loaded: {len(model.layers)} layers")
    
    # Load or generate prompt
    if args.prompt_file:
        prompt_text = Path(args.prompt_file).read_text()
    else:
        prompt_text = generate_test_prompt(args.prompt_length)
    
    prompt_ids = mx.array(tokenizer.encode(prompt_text))
    print(f"Prompt length: {len(prompt_ids)} tokens")
    
    # Run benchmark
    results = benchmark_prefill(model, tokenizer, prompt_ids)
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    
    best = min(results, key=lambda x: x["time"])
    print(f"Best async config: chunk={best['chunk_size']}, streams={best['n_streams']}")
    print(f"Speedup: {best['speedup']:+.1f}%")


if __name__ == "__main__":
    main()
