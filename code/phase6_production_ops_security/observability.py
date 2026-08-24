"""Module 6.5 — Observability & Online Evaluation

GenAI Mastery Track · Phase 6
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-6-*.html.
"""

import time, contextlib, hashlib

@contextlib.contextmanager
def llm_span(tracer, *, model: str, model_version: str, prompt_fp: str,
             tenant: str, feature: str, params: dict):
    """OTel GenAI-style span. Redaction is a property of the span, not a hope."""
    with tracer.start_as_current_span("gen_ai.chat") as span:
        span.set_attribute("gen_ai.request.model", model)
        span.set_attribute("gen_ai.request.model_version", model_version)
        span.set_attribute("gen_ai.request.temperature", params.get("temperature"))
        span.set_attribute("app.prompt_fingerprint", prompt_fp)
        span.set_attribute("app.tenant", tenant)
        span.set_attribute("app.feature", feature)
        t0 = time.monotonic()
        rec = {}
        try:
            yield rec
        finally:
            span.set_attribute("gen_ai.usage.input_tokens",  rec.get("in", 0))
            span.set_attribute("gen_ai.usage.output_tokens", rec.get("out", 0))
            span.set_attribute("gen_ai.usage.cached_tokens", rec.get("cached", 0))
            span.set_attribute("gen_ai.response.finish_reason", rec.get("finish", ""))
            span.set_attribute("app.cost_usd", rec.get("cost", 0.0))
            span.set_attribute("app.ttft_ms", rec.get("ttft_ms", 0))
            span.set_attribute("app.total_ms", round((time.monotonic() - t0) * 1000))
            # Content is referenced, never inlined: separate store, separate retention,
            # deletable independently of the metrics.
            if (body := rec.get("body")):
                span.set_attribute("app.content_ref",
                                   content_store.put(body, tenant=tenant))


def online_eval_sampler(trace, judges, rate: float = 0.02) -> dict | None:
    """Run judges ASYNCHRONOUSLY, off the request path. Never make a user wait
    for an evaluation. Bias the sample toward the tail, not just uniformly."""
    interesting = (trace.refused or trace.escalated or
                   trace.latency_ms > trace.p95_target or trace.thumbs_down)
    if not interesting and hash(trace.id) % 1000 >= rate * 1000:
        return None
    return {"trace_id": trace.id,
            "faithfulness": judges.faithfulness(trace.answer, trace.context),
            "relevancy":    judges.relevancy(trace.answer, trace.question),
            "citations_valid": judges.citations(trace.answer, trace.chunks),
            "sampled_because": "tail" if interesting else "random"}
