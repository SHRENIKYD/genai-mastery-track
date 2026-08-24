# Generative AI Mastery Track

A complete, modular engineering curriculum that takes you from what a token actually is to
running a governed, observable, cost-controlled LLM platform in production.

**6 phases · 34 modules · 12 milestone projects · 35 reference implementations · 20 tests**

📖 **[Read the track map →](https://SHRENIKYD.github.io/genai-mastery-track/)**

---

## What makes this different

Every module is written twice.

- **"Explain to a 10-Year-Old"** — one analogy from the physical world that makes the mechanism
  click before any notation appears. If the analogy doesn't survive contact with the math, it gets
  replaced.
- **"Deep Technical Architecture"** — mathematical intuition, tensor-level data flow, every
  parameter that matters, named failure modes, and the code you would actually write.

Every phase ships two projects: a **toy** build to learn the surface area in an afternoon, and a
**production** build with a real business problem attached — latency, scale, security, and cost
included. And every concept maps to where it converts into money.

**260 named failure modes** across the six phases, each with a mechanism and a fix.

---

## The track

| Phase | Title | Modules | Covers |
|:-----:|-------|:-------:|--------|
| **01** | [Foundational Mechanics](phases/phase-1-foundational-mechanics.html) | 5 | BPE tokenization, embeddings & anisotropy, attention derived from scratch, KV cache & prefill/decode, the sampling surface |
| **02** | [Prompt Engineering & Control](phases/phase-2-prompt-engineering-control.html) | 5 | Prompts as versioned artifacts, in-context learning, reasoning control, constrained decoding, evaluating changes honestly |
| **03** | [Advanced RAG Architecture](phases/phase-3-advanced-rag.html) | 6 | Ingestion, chunking, ANN recall & filtering, hybrid search & RRF, re-ranking & assembly, Ragas evaluation |
| **04** | [Fine-Tuning & Model Adaptation](phases/phase-4-fine-tuning-adaptation.html) | 6 | The adaptation decision, dataset engineering, LoRA/QLoRA, quantization, DPO, pre-registered gates |
| **05** | [Agentic Workflows & Multi-Modal](phases/phase-5-agents-multimodal.html) | 6 | Tool calling, ReAct built by hand, memory & compaction, orchestration, vision, realtime voice |
| **06** | [Production Ops & Security](phases/phase-6-production-ops-security.html) | 6 | Threat model & lethal trifecta, guardrails, caching, cost & latency, observability, release control |

Then the **capstone**: one real workflow, end to end, behind five gates — quality, latency, cost,
security, operability.

### Two shortcuts

- **Shipping something next month?** Run `1 → 2 → 3 → 6`, then come back for 4 and 5.
- **Interviewing or teaching?** Run `1 → 2 → 5 → 3` — mechanics and agents carry the most
  conversational weight.

Phases 1–3 are strictly sequential. 4 and 5 can be swapped.

---

## Load-bearing ideas

Four threads run through all six phases. If you take nothing else:

1. **Prefill vs decode** (1.4) — prefill is compute-bound and drives time-to-first-token; decode is
   memory-bandwidth-bound and drives tokens-per-second. This one distinction resolves nearly every
   latency argument you will ever have, and it reappears in voice budgets (5.6), KV quantization
   (4.4), and cost engineering (6.4).
2. **Cache-prefix ordering** (1.4 → 2.1) — stable content first, volatile content last. The cheapest
   cost lever in the track. A timestamp at the top of a system prompt takes your cache hit rate to
   zero and nothing errors.
3. **Evidence before conclusion** — schema field order (2.4), citation verification (3.5), read-back
   after mutating actions (5.2), grounding spans in vision (5.5). One principle, four layers.
4. **Hallucination is a property of the objective, not a defect** (1.5) — which is why every
   mitigation that works is structural (retrieval, constrained decoding, tool delegation) and none
   of them are prompt wording.

---

## Reference code

35 implementations extracted from the notes, one per module, with a test suite that asserts the
property each one exists to demonstrate.

```bash
pip install -r requirements.txt
pytest tests/ -q
```

```
20 passed
```

The tests are not exhaustive — they check that causal masking actually masks, that RRF ranks by rank
rather than score, that MMR prefers diversity over a near-duplicate, that the egress allowlist blocks
exfiltration, and that the canary gate rolls back. They caught one arithmetic error in the notes
during writing, which is roughly the bar they are set at.

```
code/
├── phase1_foundational_mechanics/   bpe_tokenizer · embeddings · attention · kv_cache · sampling
├── phase2_prompt_engineering_control/  prompt_registry · few_shot_selection · self_consistency
│                                       structured_extraction · eval_statistics
├── phase3_advanced_rag/             ingestion · chunking · ann_recall · hybrid_search
│                                    reranking_assembly · rag_eval
├── phase4_fine_tuning_adaptation/   breakeven · dataset_engineering · qlora · quantization
│                                    preference_data · release_gate
├── phase5_agents_multimodal/        tool_registry · react_loop · memory · multi_agent
│                                    vision · realtime_audio
└── phase6_production_ops_security/  threat_model · guardrails · caching · cost_routing
                                     observability · release
```

Most files run on `numpy` alone. `qlora.py` needs `transformers`, `peft`, and `bitsandbytes`;
`structured_extraction.py` needs `pydantic`. Snippets that are illustrative rather than complete
programs say so in their docstring.

---

## Repository layout

```
├── index.html            The track map — syllabus, projects, ROI, capstone gates
├── phases/               Six standalone HTML documents, one per phase
├── code/                 Reference implementations, grouped by phase
├── tests/                Smoke tests for the reference code
└── requirements.txt
```

The HTML pages are fully self-contained (no build step, no JS framework, no external assets beyond
Google Fonts) and render in light and dark themes. Open `index.html` directly, or serve the
directory:

```bash
python3 -m http.server 8000
```

### GitHub Pages

Settings → Pages → Source: **Deploy from a branch** → `main` / `(root)`.
`index.html` is the entry point; no build step or Jekyll config is needed.

---

## Prerequisites

- Python 3.11+, comfortable with type hints and async
- Linear algebra through matrix multiplication and dot products
- Basic probability: distributions, sampling, expectation
- Git, Docker, and one cloud or local GPU by Phase 4

Suggested cadence: 8–10 hours per week over 14–20 weeks, roughly 60% building and 40% reading and
deriving.

---

## Caveats

- **Pricing and hardware figures are calculators, not quotes.** The token-cost and VRAM helpers are
  order-of-magnitude tools — re-run them against current pricing rather than trusting the worked
  examples inline.
- **Phase 4 needs a framework.** Fine-tuning uses HuggingFace `transformers`/`peft`; everything else
  is deliberately framework-free so you see the mechanism rather than an abstraction over it.
- **Token counts are tokenizer-specific.** A budget computed with one vendor's tokenizer can be 20%
  wrong for another (Module 1.1, F6).

---

## License

- **Written content** (`index.html`, `phases/`) — [CC BY 4.0](LICENSE-CONTENT).
  Use it, adapt it, teach from it; credit the source.
- **Code** (`code/`, `tests/`) — [MIT](LICENSE).

---

*Rev. 2026.08*
