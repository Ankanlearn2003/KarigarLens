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
    description_en: str
    description_bn: str
    description_hi: str
    suggested_price_inr: str
    seo_tags: list[str]


class ProductAnalysis(BaseModel):
    audit: PhotoAudit
    listing: MultilingualListing
    bg_scene_prompt: str
    obstructing_objects: str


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
    voice_transcript: str,
    price_inr: str = "250",
    mime_type: str = "image/jpeg",
) -> tuple[ProductAnalysis, str]:
    """Runs photo audit, EN/BN/HI listing, scene prompt, and obstruction check in one Gemini call."""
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
        "above INR 1500 use luxury boutique settings like cream marble pedestal with warm golden studio lighting. "
        "4) Write obstructing_objects: if hands, arms, fingers, legs, or unwanted objects touch or block the product, "
        "list them in 2-4 plain words (e.g. 'human hands and arms'); otherwise return an empty string ''."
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
    obstructing_objects: str = "",
    mime_type: str = "image/jpeg",
) -> tuple[bytes, str, str]:
    """Uses Gemini image editing to clean dust, remove hands/obstructions, relight, and restyle the scene."""
    client = _get_client()
    remove_clause = (
        f"Completely remove any {obstructing_objects} touching, holding, or overlapping the product, "
        "and naturally reconstruct the hidden edges and rim of the product. "
        if obstructing_objects.strip()
        else ""
    )
    edit_prompt = (
        "Transform this raw phone photo into a crisp, commercial e-commerce studio product photograph. "
        "Keep the exact same product design, shape, colors, textures, and key features completely faithful to the original. "
        "Deep-clean the entire product surface: remove all dust particles, lint, smudges, dirt, scratches, and harsh camera flash glare. "
        f"{remove_clause}"
        f"Place the cleaned product naturally onto this background scene tailored for an INR {price_inr} item: {bg_scene_prompt}. "
        "Apply balanced professional studio lighting, realistic soft contact shadows, sharp focus, and rich natural colors. "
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
