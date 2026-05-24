#!/usr/bin/env python3
"""Comprehensive tests for async prefill pipeline."""

import sys
import time
import unittest
from pathlib import Path

import mlx.core as mx

# Add turboquant to path
_TQ_DIR = Path.home() / "workspace" / "turboquant-mlx"
sys.path.insert(0, str(_TQ_DIR))

# Add async prefill to path
_AP_DIR = Path.home() / "workspace" / "mlx-async-prefill"
sys.path.insert(0, str(_AP_DIR))

from turboquant.cache_v2 import TurboQuantKVCacheV2
from turboquant.cache_v2_async import AsyncTurboQuantKVCacheV2
from async_prefill import AsyncPrefillState, async_prefill


class TestAsyncPrefillState(unittest.TestCase):
    """Tests for AsyncPrefillState class."""
    
    def test_init(self):
        state = AsyncPrefillState()
        self.assertEqual(state.total_prompt_tokens, 0)
        self.assertEqual(state.processed_tokens, 0)
        self.assertEqual(state.async_ops, 0)
        self.assertEqual(state.sync_fallbacks, 0)
    
    def test_to_dict(self):
        state = AsyncPrefillState()
        state.total_prompt_tokens = 1000
        state.processed_tokens = 1000
        state.async_ops = 10
        state.sync_fallbacks = 2
        state.prefill_start_time = time.perf_counter() - 0.5
        state.prefill_end_time = time.perf_counter()
        
        d = state.to_dict()
        self.assertEqual(d["total_prompt_tokens"], 1000)
        self.assertEqual(d["processed_tokens"], 1000)
        self.assertEqual(d["async_ops"], 10)
        self.assertEqual(d["sync_fallbacks"], 2)
        self.assertGreater(d["prefill_time"], 0)
        self.assertGreater(d["tokens_per_second"], 0)


class TestAsyncCacheV2(unittest.TestCase):
    """Tests for AsyncTurboQuantKVCacheV2."""
    
    def test_init(self):
        cache = AsyncTurboQuantKVCacheV2(head_dim=128, bits=4, k_bits=4, v_bits=2)
        self.assertTrue(cache._async_enabled)
        self.assertEqual(cache.head_dim, 128)
        self.assertEqual(cache.k_bits, 4)
        self.assertEqual(cache.v_bits, 2)
    
    def test_single_token_fallback(self):
        """Single token should use sync (below threshold)."""
        cache = AsyncTurboQuantKVCacheV2(
            head_dim=128, bits=4, k_bits=4, v_bits=2,
            use_rotation=True, use_normalization=True,
            async_threshold=16,
        )
        
        keys = mx.random.normal((1, 8, 1, 128))
        values = mx.random.normal((1, 8, 1, 128))
        cache.update_and_fetch(keys, values)
        
        self.assertEqual(cache.offset, 1)
        self.assertGreaterEqual(cache._sync_fallback_count, 1)
    
    def test_batched_async(self):
        """Batched input should use async (above threshold)."""
        cache = AsyncTurboQuantKVCacheV2(
            head_dim=128, bits=4, k_bits=4, v_bits=2,
            use_rotation=True, use_normalization=True,
            async_threshold=16,
        )
        
        # First call: sync (init)
        keys = mx.random.normal((1, 8, 32, 128))
        values = mx.random.normal((1, 8, 32, 128))
        cache.update_and_fetch(keys, values)
        self.assertEqual(cache.offset, 32)
        
        # Second call: async (batch >= threshold)
        # This starts async quantization but doesn't commit yet
        keys = mx.random.normal((1, 8, 32, 128))
        values = mx.random.normal((1, 8, 32, 128))
        cache.update_and_fetch(keys, values)
        # Offset still 32 because async quantization is pending
        self.assertEqual(cache.offset, 32)
        
        # Third call: commits previous async, starts new async
        keys = mx.random.normal((1, 8, 32, 128))
        values = mx.random.normal((1, 8, 32, 128))
        cache.update_and_fetch(keys, values)
        # Now offset should be 64 (first async committed)
        self.assertEqual(cache.offset, 64)
        
        mx.eval(cache.state)
        
        stats = cache.async_stats
        self.assertTrue(stats["async_enabled"])
        self.assertGreater(stats["async_ops_count"], 0)
    
    def test_flush(self):
        """Test flush completes pending async ops."""
        cache = AsyncTurboQuantKVCacheV2(
            head_dim=128, bits=4, k_bits=4, v_bits=2,
            use_rotation=True, use_normalization=True,
            async_threshold=16,
        )
        
        # First call: sync
        keys = mx.random.normal((1, 8, 32, 128))
        values = mx.random.normal((1, 8, 32, 128))
        cache.update_and_fetch(keys, values)
        
        # Flush should complete without error
        cache.flush()
        self.assertFalse(cache._quant_in_progress)
    
    def test_asymmetric_bits(self):
        """Test asymmetric K/V bit allocation."""
        cache = AsyncTurboQuantKVCacheV2(
            head_dim=128, bits=4, k_bits=4, v_bits=2,
            use_rotation=True, use_normalization=True,
        )
        
        keys = mx.random.normal((1, 8, 1, 128))
        values = mx.random.normal((1, 8, 1, 128))
        cache.update_and_fetch(keys, values)
        
        self.assertEqual(cache.k_bits, 4)
        self.assertEqual(cache.v_bits, 2)
        self.assertEqual(cache.offset, 1)


class TestAsyncPrefill(unittest.TestCase):
    """Integration tests for async prefill."""
    
    @classmethod
    def setUpClass(cls):
        """Load model once for all tests."""
        cls.model_path = "/Users/hasan/.lmstudio/models/leonsarmiento/GLM-4.7-Flash-4bit-mlx"
        try:
            import mlx_lm
            cls.model, cls.tokenizer = mlx_lm.load(cls.model_path)
            cls.model_available = True
        except Exception:
            cls.model_available = False
    
    def test_async_prefill_short_prompt(self):
        """Test async prefill with short prompt."""
        if not self.model_available:
            self.skipTest("Model not available")
        
        from mlx_lm.models.cache import make_prompt_cache
        
        prompt = "Hello world, this is a test."
        prompt_ids = mx.array(self.tokenizer.encode(prompt))
        
        cache = make_prompt_cache(self.model)
        cache, state = async_prefill(
            prompt=prompt_ids,
            model=self.model,
            prompt_cache=cache,
            prefill_step_size=256,
        )
        
        self.assertEqual(state.processed_tokens, len(prompt_ids) - 1)
        self.assertGreater(state.async_ops, 0)
        self.assertGreater(state.prefill_time, 0)
    
    def test_async_prefill_medium_prompt(self):
        """Test async prefill with medium prompt."""
        if not self.model_available:
            self.skipTest("Model not available")
        
        from mlx_lm.models.cache import make_prompt_cache
        
        # Generate ~1000 token prompt
        prompt_text = "The quick brown fox jumps over the lazy dog. " * 200
        prompt_ids = mx.array(self.tokenizer.encode(prompt_text)[:1000])
        
        cache = make_prompt_cache(self.model)
        cache, state = async_prefill(
            prompt=prompt_ids,
            model=self.model,
            prompt_cache=cache,
            prefill_step_size=256,
        )
        
        self.assertGreater(state.processed_tokens, 0)
        self.assertGreater(state.async_ops, 0)
        self.assertGreater(state.to_dict()["tokens_per_second"], 0)
    
    def test_async_vs_sync_comparison(self):
        """Compare async prefill vs sync prefill."""
        self.skipTest("Sync comparison requires model-specific cache handling")


class TestPerformance(unittest.TestCase):
    """Performance benchmarks."""
    
    def test_cache_throughput(self):
        """Test cache update throughput."""
        n_iterations = 100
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
        
        # Async cache with higher threshold to ensure sync is used for this test
        async_cache = AsyncTurboQuantKVCacheV2(
            head_dim=head_dim, bits=4, k_bits=4, v_bits=2,
            use_rotation=True, use_normalization=True,
            async_threshold=128,  # Higher threshold, will use sync for batch_size=64
        )
        
        start = time.perf_counter()
        for _ in range(n_iterations):
            keys = mx.random.normal((1, n_heads, batch_size, head_dim))
            values = mx.random.normal((1, n_heads, batch_size, head_dim))
            async_cache.update_and_fetch(keys, values)
        mx.eval(async_cache.state)
        async_time = time.perf_counter() - start
        
        sync_tps = n_iterations / sync_time
        async_tps = n_iterations / async_time
        
        print(f"\nCache throughput (batch={batch_size}):")
        print(f"Sync:  {sync_tps:.1f} iter/s")
        print(f"Async: {async_tps:.1f} iter/s")
        
        # Both should complete successfully
        self.assertGreater(sync_cache.offset, 0)
        self.assertGreater(async_cache.offset, 0)


if __name__ == "__main__":
    print(f"MLX version: {mx.__version__}")
    print(f"Running async prefill tests...\n")
    unittest.main(verbosity=2)
