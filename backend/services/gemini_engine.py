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


def _get_client() -> genai.Client:
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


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


class ProductAnalysis(BaseModel):
    audit: PhotoAudit
    listing: MultilingualListing
    bg_scene_prompt: str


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


def analyze_product(
    image_bytes: bytes,
    voice_transcript: str,
    price_inr: str = "250",
    mime_type: str = "image/jpeg",
) -> tuple[ProductAnalysis, str]:
    """Runs photo audit, EN/BN/HI listing, and price-matched scene prompt in one Gemini call."""
    prompt = (
        f"Seller note: '{voice_transcript}'. Target selling price: INR {price_inr}. "
        "1) Audit this product photo: lighting_score (1-10), background_clutter (bool), "
        "needs_studio_cleanup (bool), and a concise improvement_tip. "
        "2) Generate an e-commerce listing in English (title_en, description_en), "
        "Bengali (description_bn), and Hindi (description_hi) with suggested_price_inr and 3-5 seo_tags. "
        "3) Write bg_scene_prompt: a short 6 to 10 word English photography background scene "
        "(ONLY plain letters and spaces, NO punctuation) suitable for BOTH the product type and the INR price tier. "
        "Under INR 500 use warm authentic everyday settings like sunlit rustic wooden table; "
        "INR 500 to 1500 use modern lifestyle settings like sleek matte desk or minimalist linen surface; "
        "above INR 1500 use luxury boutique settings like cream marble pedestal with warm golden studio lighting."
    )
    return _generate_structured(
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        schema=ProductAnalysis,
    )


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
