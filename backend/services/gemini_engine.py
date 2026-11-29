import os
from google import genai
from google.genai import types
from pydantic import BaseModel

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


class PhotoAudit(BaseModel):
    lighting_score: int
    background_clutter: bool
    needs_studio_cleanup: bool
    improvement_tip: str


class MultilingualListing(BaseModel):
    title_en: str
    description_en: str
    description_bn: str
    description_hi: str
    suggested_price_inr: str
    seo_tags: list[str]


def _generate_structured(models: list[str], contents: list, schema: type[BaseModel]):
    """Tries each Gemini model in order, automatically falling back on 503/429 spikes."""
    last_error = None
    for model_name in models:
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
                return response.parsed
        except Exception as exc:
            last_error = exc
            print(f"[KarigarLens] {model_name} failed ({type(exc).__name__}): trying fallback...")
    raise last_error


def audit_product_photo(image_bytes: bytes, mime_type: str = "image/jpeg") -> PhotoAudit:
    """Fast photo quality gate using Gemini 3.5 Flash-Lite with fallback."""
    return _generate_structured(
        models=["gemini-3.5-flash-lite", "gemini-4-hydrogen"],
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            "Audit this product photo for e-commerce readiness: lighting (1-10), background clutter, and studio cleanup need.",
        ],
        schema=PhotoAudit,
    )


def generate_artisan_listing(
    image_bytes: bytes, voice_transcript: str, mime_type: str = "image/jpeg"
) -> MultilingualListing:
    """Generates structured English, Bengali, and Hindi listing with automatic model fallback."""
    prompt = (
        f"Seller voice note: '{voice_transcript}'. "
        "Inspect the product image and generate a compelling e-commerce listing in English, Bengali, and Hindi "
        "with fair INR pricing guidance and concise SEO tags."
    )
    return _generate_structured(
        models=["gemini-4-hydrogen", "gemini-3.5-flash-lite"],
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        schema=MultilingualListing,
    )


def embed_product_for_search(text_summary: str) -> list[float]:
    """Generates multimodal-compatible search vectors using Gemini Embedding 2."""
    result = client.models.embed_content(
        model="gemini-embedding-2",
        contents=text_summary,
    )
    return result.embeddings[0].values
