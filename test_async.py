#!/usr/bin/env python3
"""Tests for async prefill pipeline."""

import sys
import time
from pathlib import Path

import mlx.core as mx

# Add turboquant to path
_TQ_DIR = Path.home() / "workspace" / "turboquant-mlx"
sys.path.insert(0, str(_TQ_DIR))

from turboquant.cache_v2 import TurboQuantKVCacheV2
from turboquant.cache_v2_async import AsyncTurboQuantKVCacheV2


def test_async_cache_init():
    """Test async cache initialization."""
    cache = AsyncTurboQuantKVCacheV2(head_dim=128, bits=4, k_bits=4, v_bits=2)
    assert cache._async_enabled == True, "Async should be enabled on MLX >= 0.31"
    assert cache._quant_stream is not None, "Stream should be created"
    print("✓ test_async_cache_init passed")


def test_async_cache_single_token():
    """Test async cache with single-token decoding."""
    cache = AsyncTurboQuantKVCacheV2(
        head_dim=128, bits=4, k_bits=4, v_bits=2,
        use_rotation=True, use_normalization=True,
    )
    
    # Single token
    keys = mx.random.normal((1, 8, 1, 128))
    values = mx.random.normal((1, 8, 1, 128))
    result = cache.update_and_fetch(keys, values)
    
    # First call should be sync (buffer init)
    assert cache._sync_fallback_count >= 1, "First call should be sync fallback"
    assert cache.offset == 1, "Offset should be 1"
    print("✓ test_async_cache_single_token passed")


def test_async_cache_batched():
    """Test async cache with batched input."""
    cache = AsyncTurboQuantKVCacheV2(
        head_dim=128, bits=4, k_bits=4, v_bits=2,
        use_rotation=True, use_normalization=True,
        async_threshold=16,
    )
    
    # First call: sync (init)
    keys = mx.random.normal((1, 8, 16, 128))
    values = mx.random.normal((1, 8, 16, 128))
    result = cache.update_and_fetch(keys, values)
    
    # Second call: should be async (batch >= threshold)
    keys = mx.random.normal((1, 8, 32, 128))
    values = mx.random.normal((1, 8, 32, 128))
    result = cache.update_and_fetch(keys, values)
    
    mx.eval(cache.state)
    
    # Check stats
    stats = cache.async_stats
    assert stats["async_enabled"] == True, "Async should be enabled"
    print(f"✓ test_async_cache_batched passed (async_ops={stats['async_ops_count']})")


def test_async_vs_sync_comparison():
    """Compare async vs sync performance."""
    n_iterations = 50
    batch_size = 64
    head_dim = 128
    n_heads = 8
    
    # Sync cache
    sync_cache = TurboQuantKVCacheV2(
        head_dim=head_dim, bits=4, k_bits=4, v_bits=2,
        use_rotation=True, use_normalization=True,
    )
    
    start = time.perf_counter()
    for _ in range(n_iterations):
        keys = mx.random.normal((1, n_heads, batch_size, head_dim))
        values = mx.random.normal((1, n_heads, batch_size, head_dim))
        sync_cache.update_and_fetch(keys, values)
    mx.eval(sync_cache.state)
    sync_time = time.perf_counter() - start
    
    # Async cache
    async_cache = AsyncTurboQuantKVCacheV2(
        head_dim=head_dim, bits=4, k_bits=4, v_bits=2,
        use_rotation=True, use_normalization=True,
        async_threshold=16,
    )
    
    start = time.perf_counter()
    for _ in range(n_iterations):
        keys = mx.random.normal((1, n_heads, batch_size, head_dim))
        values = mx.random.normal((1, n_heads, batch_size, head_dim))
        async_cache.update_and_fetch(keys, values)
    mx.eval(async_cache.state)
    async_time = time.perf_counter() - start
    
    speedup = (sync_time - async_time) / sync_time * 100
    print(f"✓ test_async_vs_sync_comparison passed")
    print(f"  Sync:  {sync_time:.3f}s")
    print(f"  Async: {async_time:.3f}s")
    print(f"  Diff:  {speedup:+.1f}%")


if __name__ == "__main__":
    print("Running async prefill tests...")
    print(f"MLX version: {mx.__version__}")
    
    test_async_cache_init()
    test_async_cache_single_token()
    test_async_cache_batched()
    test_async_vs_sync_comparison()
    
    print("\nAll tests passed!")
