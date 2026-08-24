"""Smoke tests for the reference implementations in code/.

Not exhaustive — these assert the properties each snippet exists to demonstrate
(causal masking actually masks, RRF ranks by rank not score, MMR prefers
diversity, the egress allowlist blocks exfiltration, and so on).

    pytest tests/ -q          or          python tests/test_reference_code.py
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

CODE = pathlib.Path(__file__).resolve().parent.parent / "code"


def load(rel: str):
    path = CODE / rel
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P1 = "phase1_foundational_mechanics/"
P2 = "phase2_prompt_engineering_control/"
P3 = "phase3_advanced_rag/"
P4 = "phase4_fine_tuning_adaptation/"
P5 = "phase5_agents_multimodal/"
P6 = "phase6_production_ops_security/"


# ---------------------------------------------------------------- phase 1
def test_bpe_learns_merges_and_compresses():
    m = load(P1 + "bpe_tokenizer.py")
    words = ["hello ", "world ", "hello ", "there ", "hello world "] * 50
    merges = m.train_bpe(words, 300)
    ids = m.encode("hello world", merges)
    assert merges, "no merges learned"
    assert len(ids) < len("hello world".encode()), "encoding did not compress"


def test_attention_rows_sum_to_one_and_mask_holds():
    m = load(P1 + "attention.py")
    B, T, d, h = 2, 6, 8, 2
    rng = np.random.default_rng(0)
    X = rng.normal(size=(B, T, d))
    W = [rng.normal(size=(d, d)) * 0.1 for _ in range(4)]
    out, weights = m.mha(X, *W, h)
    assert out.shape == (B, T, d)
    assert np.allclose(weights.sum(-1), 1.0), "softmax rows must be a distribution"
    assert np.allclose(np.triu(weights[0, 0], 1), 0.0), "causal mask leaked to the future"


def test_anisotropy_baseline_is_a_real_floor():
    m = load(P1 + "embeddings_a.py")
    X = np.random.default_rng(1).normal(size=(500, 64)) + 2.0  # deliberately anisotropic
    r = m.anisotropy_baseline(X)
    assert 0 < r["mean"] < 1
    assert r["p99"] >= r["mean"], "p99 of random pairs must sit above the mean"


def test_sampling_temperature_and_truncation():
    m = load(P1 + "sampling.py")
    z = np.array([5.0, 4.0, 1.0, 0.1, -3.0])
    assert m.sample(z, temperature=0) == 0, "T=0 must be argmax"
    assert m.entropy_bits(z, 2.0) > m.entropy_bits(z, 0.2), "higher T => higher entropy"
    for _ in range(300):
        assert m.sample(z, temperature=1.0, top_p=0.9) in (0, 1), "nucleus admitted a tail token"


def test_kv_cache_gqa_saving_is_exactly_the_head_ratio():
    m = load(P1 + "kv_cache.py")
    gqa = m.kv_cache_gb(80, 32_000, 8, 128)
    mha = m.kv_cache_gb(80, 32_000, 64, 128)
    assert 10 < gqa < 11
    assert mha / gqa == pytest.approx(8.0), "GQA saving must equal the KV-head ratio"


# ---------------------------------------------------------------- phase 2
def test_wilson_interval_behaves_at_the_boundary():
    m = load(P2 + "eval_statistics.py")
    lo, hi = m.wilson(19, 20)
    assert 0 < lo < 0.95 < hi <= 1.0
    assert m.wilson(20, 20)[1] <= 1.0, "Wald would exceed 1.0 here; Wilson must not"
    assert m.wilson(0, 20)[0] >= 0.0


def test_paired_compare_needs_disagreements():
    m = load(P2 + "eval_statistics.py")
    same = [True] * 50
    assert m.paired_compare(same, same)["verdict"] == "insufficient evidence"


# ---------------------------------------------------------------- phase 3
def test_rrf_fuses_on_rank_not_score():
    m = load(P3 + "hybrid_search.py")
    fused = m.rrf([["a", "b", "c"], ["c", "a", "d"]])
    assert fused[0][0] == "a", "appearing high in both lists should win"


def test_bm25_finds_the_rare_identifier():
    m = load(P3 + "hybrid_search.py")
    docs = [["error", "code", "xr4471"], ["coffee", "hot", "mug"], ["xr4471", "spec", "sheet"]]
    assert set(m.BM25(docs).search(["xr4471"])) == {0, 2}


def test_retrieval_metrics():
    m = load(P3 + "rag_eval.py")
    assert m.recall_at_k(["a", "x", "b"], {"a", "b"}, 3) == 1.0
    assert m.mrr(["x", "a"], {"a"}) == 0.5
    assert m.ndcg_at_k(["a", "b"], {"a": 3.0, "b": 1.0}, 2) == pytest.approx(1.0)


def test_mmr_prefers_diversity_over_a_near_duplicate():
    m = load(P3 + "reranking_assembly.py")
    v = np.array([[1.0, 0.0], [0.99, 0.14], [0.0, 1.0]])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    assert set(m.mmr(v, [0.9, 0.89, 0.5], k=2, lam=0.5)) == {0, 2}


# ---------------------------------------------------------------- phase 4
def test_breakeven_pays_back_on_high_volume():
    m = load(P4 + "breakeven.py")
    r = m.breakeven(5_000_000, 800, 150, 3.0, 15.0, 0.15, 0.20, 4000, 2000, 1500, 3000)
    assert r["verdict"] == "pays back" and r["payback_months"] < 1


def test_dedupe_and_decontaminate():
    m = load(P4 + "dataset_engineering.py")
    ex = [
        {"input": "the quick brown fox jumps over the lazy dog again", "output": "a"},
        {"input": "the quick brown fox jumps over the lazy dog again", "output": "a"},
        {"input": "completely different sentence with other words entirely here", "output": "b"},
    ]
    assert len(m.dedupe(ex)) == 2
    holdout = [{"input": "completely different sentence with other words entirely here", "output": "b"}]
    assert len(m.decontaminate(ex, holdout, n=5)) == 2


def test_kv_quantization_halves_the_cache():
    m = load(P4 + "quantization.py")
    a = m.serving_memory_gb(8, 4, 32, 8, 128, 8000, 32)
    b = m.serving_memory_gb(8, 4, 32, 8, 128, 8000, 32, kv_bits=8)
    assert a["kv_cache_gb"] / b["kv_cache_gb"] == pytest.approx(2.0)
    assert a["kv_cache_gb"] > a["weights_gb"], "at long context the cache dominates"


# ---------------------------------------------------------------- phase 5
def test_image_token_cost_scales_with_detail():
    m = load(P5 + "vision.py")
    full = m.image_tokens(1654, 2339)          # A4 at 200 DPI, high detail
    crop = m.image_tokens(600, 200)            # a cropped field
    assert full == 85 + 170 * 20 == 3485
    assert m.image_tokens(1654, 2339, "low") == 85
    assert crop < full / 5, "cropping should be dramatically cheaper"


def test_bargein_truncates_history_to_what_was_heard():
    m = load(P5 + "realtime_audio.py")
    said = "Sure, I can help with that. Let me look it up."
    heard = m.truncate_on_bargein(said, 30)
    assert heard.endswith("[interrupted]")
    assert "look it up" not in heard, "history kept text the user never heard"


def test_latency_budget_names_the_worst_stage():
    m = load(P5 + "realtime_audio.py")
    b = m.LatencyBudget(800)
    b.record("ttft", 500)
    b.record("tts", 120)
    assert b.report()["worst_stage"] == "ttft"


# ---------------------------------------------------------------- phase 6
def test_lethal_trifecta_is_detected():
    m = load(P6 + "threat_model.py")
    risky = m.RouteThreatProfile("support", True, True, True, True, ["markdown_images"])
    assert risky.trifecta
    assert any("CRITICAL" in f for f in risky.findings())
    safe = m.RouteThreatProfile("readonly", True, False, False, False, [])
    assert not safe.trifecta


def test_egress_allowlist_and_output_sanitisation():
    m = load(P6 + "guardrails.py")
    assert m.check_egress("https://docs.example.com/x")[0]
    assert not m.check_egress("https://evil.com/?d=secret")[0]
    assert not m.check_egress("http://docs.example.com/x")[0], "plain http must be refused"
    text, stripped = m.sanitize_output(
        "see ![x](https://evil.com/?d=SECRET) and [ok](https://docs.example.com/a)"
    )
    assert "evil.com" not in text, "exfiltration channel survived sanitisation"
    assert "docs.example.com" in text, "allowlisted link should be preserved"
    assert stripped


def test_canary_rollback_triggers():
    m = load(P6 + "release.py")
    base = {"eval_score": .90, "error_rate": .01, "p95_ms": 800,
            "cost_task": .004, "refusal": .08, "resolution_rate": .70}
    assert m.canary_check(dict(base, eval_score=.80, n=500), base)["action"] == "rollback"
    assert m.canary_check(dict(base, n=500), base)["action"] == "promote"
    assert m.canary_check(dict(base, n=10), base)["action"] == "wait", "must wait for samples"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
