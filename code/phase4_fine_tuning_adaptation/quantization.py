"""Module 4.4 — Quantization for Serving

GenAI Mastery Track · Phase 4
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-4-*.html.
"""

def serving_memory_gb(params_b, weight_bits, layers, kv_heads, head_dim,
                      context, batch, kv_bits=16):
    """Weights AND cache. At long context the cache is the binding constraint (1.4)."""
    weights = params_b * 1e9 * weight_bits / 8 / 1e9
    kv = 2 * layers * context * kv_heads * head_dim * (kv_bits / 8) * batch / 1e9
    return {"weights_gb": round(weights, 1),
            "kv_cache_gb": round(kv, 1),
            "total_gb": round(weights + kv, 1)}

# 8B model, 4-bit weights, 32 layers, 8 KV heads, head_dim 128
serving_memory_gb(8, 4, 32, 8, 128, context=8_000,  batch=32)
#   weights 4.0 GB, kv 16.8 GB  -> the CACHE is the problem, not the weights
serving_memory_gb(8, 4, 32, 8, 128, context=8_000,  batch=32, kv_bits=8)
#   weights 4.0 GB, kv  8.4 GB  -> quantizing the cache doubles concurrency


def quantization_gate(eval_fn, baseline_scores, quantized_model, tolerances):
    """Never ship a quantized model on benchmark parity alone. Test YOUR tasks,
    at YOUR context lengths, including the long ones."""
    scores = eval_fn(quantized_model)
    failures = [
        f"{task}: {scores[task]:.3f} vs baseline {baseline_scores[task]:.3f} "
        f"(tolerance {tolerances[task]})"
        for task in baseline_scores
        if baseline_scores[task] - scores.get(task, 0) > tolerances[task]
    ]
    return {"pass": not failures, "failures": failures, "scores": scores}
