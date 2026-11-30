import os
from google import genai
from google.genai import types
from pydantic import BaseModel

MODEL_PRIORITY = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-4-hydrogen",
]

IMAGE_MODEL_FALLBACKS = [
    "gemini-3-pro-image-preview",
    "gemini-2.5-flash-image",
    "gemini-2.5-flash-image-preview",
    "gemini-2.0-flash-exp-image-generation",
]

_CACHED_IMAGE_MODELS: list[str] | None = None


def _get_client() -> genai.Client:
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


class PhotoAudit(BaseModel):
    lighting_score: int
    background_clutter: bool
    needs_studio_cleanup: bool
    improvement_tip: str


class MultilingualListing(BaseModel):
    title_en: str
    short_title: str
    description_en: str
    description_bn: str
    description_hi: str
    suggested_price_inr: str
    seo_tags: list[str]


class ProductAnalysis(BaseModel):
    audit: PhotoAudit
    listing: MultilingualListing
    bg_scene_prompt: str
    replace_from: str
    replace_to: str
    preserve_geometry: bool


class QuickPrompt(BaseModel):
    product_prompt: str
    suggested_price_inr: str


def _generate_structured(contents: list, schema: type[BaseModel], models: list[str] | None = None):
    """Tries reliable Gemini models in order and returns (parsed_result, model_name)."""
    client = _get_client()
    last_error = None
    for model_name in (models or MODEL_PRIORITY):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            if response.parsed is not None:
                return response.parsed, model_name
        except Exception as exc:
            last_error = exc
            print(f"[KarigarLens] {model_name} failed ({type(exc).__name__}): {exc}")
    raise last_error


def _get_image_models() -> list[str]:
    """Discovers active Gemini image-editing models on the key (cached per process)."""
    global _CACHED_IMAGE_MODELS
    if _CACHED_IMAGE_MODELS is not None:
        return _CACHED_IMAGE_MODELS

    discovered = []
    try:
        client = _get_client()
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            lower = name.lower()
            if "gemini" in lower and "image" in lower:
                discovered.append(name)
        discovered.sort(reverse=True)
    except Exception as exc:
        print(f"[KarigarLens] Image model discovery skipped: {exc}")

    merged = []
    for name in discovered + IMAGE_MODEL_FALLBACKS:
        if name not in merged:
            merged.append(name)
    _CACHED_IMAGE_MODELS = merged
    return merged


def analyze_product(
    image_bytes: bytes,
    voice_transcript: str = "",
    price_inr: str = "250",
    mime_type: str = "image/jpeg",
) -> tuple[ProductAnalysis, str]:
    """Runs photo audit, EN/BN/HI listing, category+price scene prompt, and retouch plan in one call."""
    seller_context = (
        f"Seller note: '{voice_transcript}'."
        if voice_transcript.strip()
        else "No seller note provided; identify the exact product purely from the image."
    )
    prompt = (
        f"{seller_context} Target selling price: INR {price_inr}. "
        "1) Audit this product photo: lighting_score (1-10), background_clutter (bool), "
        "needs_studio_cleanup (bool), and a concise improvement_tip. "
        "2) Generate an e-commerce listing in English (title_en, description_en), "
        "short_title (a crisp 2 to 4 word English product name under 24 characters for a promo card), "
        "Bengali (description_bn), and Hindi (description_hi) with suggested_price_inr and 3-5 seo_tags. "
        "3) Write bg_scene_prompt: a 7 to 12 word English photography background scene "
        "(ONLY plain letters and spaces, NO punctuation) tailored to BOTH the actual product category AND the INR price tier: "
        "- For electronics, earbuds, gadgets, or gaming gear: NEVER use linen or rustic wood; use sleek dark slate or matte charcoal tech desk with subtle studio rim lighting and soft reflection (under INR 1500) or glossy dark obsidian studio pedestal with dramatic rim lighting (INR 1500+). "
        "- For pottery, terracotta, wood, or everyday crafts: warm sunlit rustic wooden table under INR 500; clean modern stone surface for INR 500 to 1500; cream marble pedestal with golden boutique lighting above INR 1500. "
        "- For sarees, clothing, or jewelry: soft ivory linen drape with daylight under INR 1500; luxury velvet and marble boutique display above INR 1500. "
        "4) Plan ONE generative retouch using replace_from, replace_to, and preserve_geometry (ONLY plain letters and spaces): "
        "- Case A (Hands, arms, fingers, or people touching/inside the product): set replace_from to 'human hands and arms', "
        "set replace_to to a tasteful decorative replacement fitting the product (for a pot or vase: "
        "'fresh orange marigold flowers and green leaves arranged neatly inside the clean clay rim'; "
        "for other items: 'clean finished product edge with subtle craft accent'), and set preserve_geometry to false. "
        "- Case B (No hands/people, but the product has dust, dirt, dents, scratches, scuffs, smudges, or flat lighting): "
        "set replace_from to a 2 to 4 word name of the product (e.g. 'earbuds and charging case'), "
        "set replace_to to a 9 to 14 word factory-new commercial photography description keeping the exact colors and signature features "
        "(e.g. 'brand new pristine spotless smooth matte navy gaming earbuds inside dent free case with crisp glowing cyan LED'), "
        "and set preserve_geometry to true. "
        "- Case C (Already spotless studio quality and unobstructed): set replace_from and replace_to to '' and preserve_geometry to true."
    )
    return _generate_structured(
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        schema=ProductAnalysis,
    )


def generate_studio_image(
    image_bytes: bytes,
    bg_scene_prompt: str,
    price_inr: str = "250",
    replace_from: str = "",
    replace_to: str = "",
    preserve_geometry: bool = True,
    mime_type: str = "image/jpeg",
) -> tuple[bytes, str, str]:
    """Uses Gemini image editing to remove dents/dust, replace hand areas with clean design, and restyle."""
    client = _get_client()
    if replace_from.strip() and replace_to.strip() and not preserve_geometry:
        retouch_clause = (
            f"Completely remove any {replace_from} touching or entering the product, "
            f"and replace that area naturally with {replace_to} while completing the product's rim and pattern cleanly. "
        )
    else:
        retouch_clause = (
            "Completely restore the product surface to brand-new factory condition: "
            "remove all dust particles, dents, scuffs, scratches, lint, smudges, and harsh flash glare, "
            "making matte or glossy finishes look smooth, crisp, and freshly manufactured. "
        )

    edit_prompt = (
        "Transform this raw phone photo into an ultra-sharp, commercial e-commerce studio product photograph. "
        "Keep the exact same product design, proportions, colors, and signature features faithful to the original. "
        f"{retouch_clause}"
        f"Place the restored product naturally onto this background scene tailored for an INR {price_inr} item: {bg_scene_prompt}. "
        "Use crisp studio key and rim lighting, natural soft contact shadows, sharp high-resolution textures, and rich balanced contrast. "
        "Do not add any text, labels, borders, or watermarks."
    )

    last_error = None
    for model_name in _get_image_models():
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    edit_prompt,
                ],
                config=types.GenerateContentConfig(
                    response_modalities=["TEXT", "IMAGE"],
                ),
            )
            candidates = getattr(response, "candidates", None) or []
            for cand in candidates:
                parts = getattr(getattr(cand, "content", None), "parts", None) or []
                for part in parts:
                    inline = getattr(part, "inline_data", None)
                    if inline and inline.data:
                        out_mime = inline.mime_type or "image/png"
                        return inline.data, out_mime, model_name
        except Exception as exc:
            last_error = exc
            print(f"[KarigarLens] Image model {model_name} failed ({type(exc).__name__}): {exc}")

    raise last_error or RuntimeError("No Gemini image-editing model returned an image.")


def describe_product_quick(image_bytes: bytes, mime_type: str = "image/jpeg") -> QuickPrompt:
    """Fast vision call to auto-fill product details and suggested price on photo upload."""
    prompt = (
        "Look at this product photo. "
        "1) Write product_prompt: a clear, concise 1-sentence seller description in English "
        "(8 to 15 words) naming the exact product, material/style, and key visual features. "
        "2) Write suggested_price_inr: a realistic Indian market selling price as plain digits only (e.g. '450' or '899')."
    )
    result, _ = _generate_structured(
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        schema=QuickPrompt,
    )
    return result


def embed_product_for_search(text_summary: str) -> list[float]:
    """Generates search vectors with fallback across Gemini embedding models."""
    client = _get_client()
    last_error = None
    for model_name in ("gemini-embedding-001", "gemini-embedding-2", "text-embedding-004"):
        try:
            result = client.models.embed_content(model=model_name, contents=text_summary)
            return result.embeddings[0].values
        except Exception as exc:
            last_error = exc
    raise last_error
