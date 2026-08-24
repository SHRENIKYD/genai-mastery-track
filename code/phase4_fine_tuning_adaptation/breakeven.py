"""Module 4.1 — The Adaptation Decision Matrix

GenAI Mastery Track · Phase 4
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-4-*.html.
"""

def breakeven(monthly_calls, in_tok, out_tok,
              incumbent_in, incumbent_out,        # $ per 1M tokens
              tuned_in, tuned_out,
              training_cost, eval_cost, monthly_serving, monthly_maintenance):
    """Cost per CALL is the wrong unit. Cost per month, including the people, is right."""
    per_call_inc   = (in_tok * incumbent_in + out_tok * incumbent_out) / 1e6
    per_call_tuned = (in_tok * tuned_in     + out_tok * tuned_out)     / 1e6

    monthly_saving = monthly_calls * (per_call_inc - per_call_tuned) \
                     - monthly_serving - monthly_maintenance
    upfront = training_cost + eval_cost

    if monthly_saving <= 0:
        return {"verdict": "never pays back", "monthly_saving": round(monthly_saving, 2)}
    return {"verdict": "pays back",
            "monthly_saving": round(monthly_saving, 2),
            "payback_months": round(upfront / monthly_saving, 1),
            "note": "add a re-training cycle each time the base model is upgraded"}

# 5M calls/mo, 800 in / 150 out, frontier $3/$15 -> tuned 8B self-hosted ~$0.15/$0.20
# Saving is large; payback is usually weeks. The maintenance term is what kills
# marginal cases — every base-model upgrade re-opens the whole project.
