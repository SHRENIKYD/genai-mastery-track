"""Module 1.4 — Context Windows & the KV Cache

GenAI Mastery Track · Phase 1
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-1-*.html.
"""

def kv_cache_gb(layers, tokens, kv_heads, head_dim, dtype_bytes=2, batch=1):
    return 2 * layers * tokens * kv_heads * head_dim * dtype_bytes * batch / 1e9

# A 70B-class model: 80 layers, 8 KV heads (GQA), head_dim 128, fp16
kv_cache_gb(80, 32_000,  8, 128)            # ->  10.5 GB   one 32k sequence
kv_cache_gb(80, 32_000,  8, 128, batch=16)  # -> 167.8 GB   sixteen of them
kv_cache_gb(80, 32_000, 64, 128)            # ->  83.9 GB   same model WITHOUT GQA
