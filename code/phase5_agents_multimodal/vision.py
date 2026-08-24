"""Module 5.5 — Vision & Document Intelligence

GenAI Mastery Track · Phase 5
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-5-*.html.
"""

def image_tokens(width: int, height: int, detail: str = "high",
                 tile: int = 512, base: int = 85, per_tile: int = 170) -> int:
    """Approximate; every provider differs. Compute it before designing a pipeline."""
    if detail == "low":
        return base
    tiles = -(-width // tile) * -(-height // tile)     # ceil division both axes
    return base + per_tile * tiles

# One A4 scan at 200 DPI (1654x2339), high detail:
image_tokens(1654, 2339)          # ~3,485 tokens  -> 40 pages = 139k tokens
image_tokens(1654, 2339, "low")   # 85 tokens      -> useful only for routing
image_tokens(600, 200)            # ~425 tokens    -> a CROP of the field you need


def extract_page(call, page_image, schema, region=None):
    """Crop first, constrain the output, and demand verifiable grounding."""
    img = crop_and_upscale(page_image, region) if region else page_image
    return call(
        messages=[{"role": "user", "content": [
            {"type": "image", "image": img, "detail": "high"},
            {"type": "text", "text":
             "Extract the fields defined by the schema. For every value, return the "
             "verbatim text as it appears AND its bounding box. If a field is not "
             "visible, return null — never infer it from context."}]},
        ],
        schema=schema,           # constrained decoding — Module 2.4
        temperature=0,
    )
