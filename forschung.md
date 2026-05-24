# Layer-Overlap Pipeline — Machbarkeitsanalyse

## Datum
24. Mai 2026

## Fragestellung
Lohnt sich die Implementierung einer echten Layer-Overlap Pipeline für MLX async prefill?

## Aktueller Stand
- **Implementiert**: Chunked prefill mit `mx.async_eval` für non-blocking scheduling
- **Benchmark**: 529 tok/s bei 5K Tokens (gpt-oss-20B, M1 Max)
- **Cache Throughput**: Async 4317 iter/s vs Sync 1375 iter/s (+214%)

## Was Layer-Overlap bedeuten würde

### Aktueller Ansatz (funktioniert)
```python
# Chunked prefill mit mx.async_eval
for chunk in chunks:
    model(chunk, cache=prompt_cache)      # Forward pass
    quantize_fn(prompt_cache)             # KV quantize
    mx.async_eval([c.state for c in prompt_cache])  # Non-blocking schedule
```

### Layer-Overlap Pipeline (theoretisch)
```python
# Layer-by-layer mit Stream-Overlap
h = embed(tokens)
for i in range(n_layers):
    with mx.stream(streams[i % n_streams]):
        h = layer[i](h, cache=cache[i])   # Layer i forward
        quantize(cache[i])                 # Layer i quantize
    # Layer i+1 startet während Layer i quantized
```

## Aufwand

| Komponente | Zeit |
|------------|------|
| MLX Graph Splitting | 2-3 Tage |
| Custom Forward Pass | 3-4 Tage |
| Stream Scheduling | 2-3 Tage |
| Testing & Debugging | 3-4 Tage |
| **Gesamt** | **10-14 Tage** |

## Warum es sich nicht lohnt

### 1. MLX optimiert bereits automatisch
- Der Graph wird als Ganzes kompiliert und optimiert
- Metal scheduler overlapped Operationen bereits innerhalb des Graphen
- `mx.eval()` scheduled bereits optimal über verfügbare GPU-Resources

### 2. Memory Bandwidth ist der Bottleneck
- M1 Max: 400 GB/s Unified Memory
- KV-cache Operationen sind memory-bound, nicht compute-bound
- Mehr Parallelität hilft nicht wenn die Bandwidth already saturated ist

### 3. MLX's lazy evaluation
- `mx.async_eval` ist der offizielle Weg für non-blocking scheduling
- MLX's internal scheduler managed bereits optimale Auslastung
- Manuelle Stream-Management kann sogar schlechter sein als auto-scheduling

### 4. Gemessener Gewinn
- Unser aktueller `mx.async_eval` Ansatz bringt bereits das Maximum
- Cache throughput: +214% (4317 vs 1375 iter/s)
- Prefill: 529 tok/s bei 5K Tokens

### 5. Realistischer Speedup durch Layer-Overlap
- **Erwartet**: 5-15% (nicht 25%+)
- **Risiko**: Race conditions, Memory leaks, Debugging nightmare
- **Wartung**: MLX updates könnten custom Graph splitting brechen

## Fazit

Der aktuelle Ansatz mit `mx.async_eval` und chunked prefill ist das optimale Preis-Leistungs-Verhältnis. Layer-Overlap wäre nur für Forschungsprojekte sinnvoll, nicht für Produktion.

### Empfehlung
- **Nicht implementieren** — Aufwand (10-14 Tage) rechtfertigt nicht den marginalen Gewinn (5-15%)
- **Stattdessen**: Fokus auf andere Optimierungen:
  - Bessere Chunk-size Auto-Tuning
  - Prompt Caching über Sessions hinweg
  - Speculative Decoding Integration
  - Model-spezifische Optimierungen (Qwen3.6 Hybrid GDN+SDPA)

## Benchmark-Ergebnisse (Referenz)

**Modell**: gpt-oss-20B (MXFP4-Q8, 24 layers)
**Hardware**: MacBook Pro M1 Max, 32GB RAM

| Prompt Length | Best Step Size | Time | Tokens/sec | Async Ops |
|---------------|----------------|------|------------|-----------|
| 1,000 tokens | 1024 | 1.92s | 520.9 | 1 |
| 5,000 tokens | 1024 | 9.45s | 529.2 | 5 |
| 10,000 tokens | 512 | 20.24s | 494.1 | 20 |

**Cache Throughput (batch=64)**:
- Sync: 1375 iter/s
- Async: 4317 iter/s (+214%)
