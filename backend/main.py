import os
import tempfile
import traceback
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="KarigarLens API",
    description="10-Second Voice-to-Storefront AI Studio powered by Google Gemini & Cloudinary",
    version="0.3.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _has_gemini_key() -> bool:
    return bool(os.getenv("GEMINI_API_KEY"))


def _has_cloudinary_keys() -> bool:
    return all(
        os.getenv(k)
        for k in ("CLOUDINARY_CLOUD_NAME", "CLOUDINARY_API_KEY", "CLOUDINARY_API_SECRET")
    )


def _fallback_audit() -> dict:
    return {
        "lighting_score": 4,
        "background_clutter": True,
        "needs_studio_cleanup": True,
        "improvement_tip": "Dim lighting and cluttered backdrop detected; triggering Cloudinary studio upgrade.",
    }


def _fallback_listing(voice_transcript: str, price_inr: str) -> dict:
    return {
        "title_en": "Handcrafted Local Artisan Product",
        "description_en": f"Authentic handmade item crafted by local artisans. Seller note: {voice_transcript}",
        "description_bn": "স্থানীয় শিল্পীদের হাতে তৈরি খাঁটি হস্তশিল্প। সরাসরি কারিগরের কাছ থেকে সংগৃহীত।",
        "description_hi": "स्थानीय कारीगरों द्वारा हस्तनिर्मित प्रामाणिक उत्पाद। सीधे कलाकार से प्राप्त।",
        "suggested_price_inr": f"₹{price_inr}",
        "seo_tags": ["#HandmadeInIndia", "#VocalForLocal", "#KarigarLens"],
    }


@app.get("/")
def root():
    return {
        "service": "KarigarLens Backend API",
        "status": "live",
        "gemini_ready": _has_gemini_key(),
        "cloudinary_ready": _has_cloudinary_keys(),
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/models")
def list_available_models():
    """Debug endpoint to inspect active Gemini models on your API key."""
    if not _has_gemini_key():
        return {"models": [], "error": "GEMINI_API_KEY not set"}
    try:
        from services.gemini_engine import _get_client

        client = _get_client()
        names = [m.name for m in client.models.list() if "gemini" in (m.name or "").lower()]
        return {"count": len(names), "models": names[:25]}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


@app.post("/api/transform")
async def transform_product(
    image: UploadFile = File(...),
    voice_transcript: str = Form("Handcrafted local artisan product, Rs 250"),
    price_inr: str = Form("250"),
):
    image_bytes = await image.read()
    mime_type = image.content_type or "image/jpeg"
    errors = {}
    gemini_model_used = None

    # --- 1. Gemini Pipeline (Single Combined Call) ---
    if _has_gemini_key():
        try:
            from services.gemini_engine import analyze_product

            analysis, gemini_model_used = analyze_product(
                image_bytes, voice_transcript=voice_transcript, mime_type=mime_type
            )
            audit = analysis.audit.model_dump()
            listing = analysis.listing.model_dump()
            gemini_mode = "live"
        except Exception as exc:
            traceback.print_exc()
            errors["gemini"] = f"{type(exc).__name__}: {exc}"
            audit = _fallback_audit()
            listing = _fallback_listing(voice_transcript, price_inr)
            gemini_mode = "fallback_on_error"
    else:
        audit = _fallback_audit()
        listing = _fallback_listing(voice_transcript, price_inr)
        gemini_mode = "preview_no_api_key"

    # --- 2. Cloudinary Pipeline ---
    if _has_cloudinary_keys():
        tmp_path = None
        try:
            from services.cloudinary_studio import upload_and_transform_product

            suffix = os.path.splitext(image.filename or "upload.jpg")[1] or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(image_bytes)
                tmp_path = tmp.name

            media = upload_and_transform_product(
                file_path=tmp_path,
                title=listing["title_en"][:30],
                price_inr=price_inr,
            )
            cloudinary_mode = "live"
        except Exception as exc:
            traceback.print_exc()
            errors["cloudinary"] = f"{type(exc).__name__}: {exc}"
            media = {
                "public_id": "fallback/sample",
                "original_url": None,
                "studio_url": None,
                "whatsapp_flyer_url": None,
            }
            cloudinary_mode = "fallback_on_error"
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
    else:
        media = {
            "public_id": "preview/sample",
            "original_url": None,
            "studio_url": None,
            "whatsapp_flyer_url": None,
        }
        cloudinary_mode = "preview_no_api_key"

    return {
        "mode": {"gemini": gemini_mode, "cloudinary": cloudinary_mode},
        "gemini_model_used": gemini_model_used,
        "errors": errors or None,
        "audit": audit,
        "listing": listing,
        "media": media,
    }


@app.post("/api/search")
async def semantic_search(query: str = Form(...)):
    if _has_gemini_key():
        try:
            from services.gemini_engine import embed_product_for_search

            vector = embed_product_for_search(query)
            return {"query": query, "embedding_dims": len(vector), "mode": "live"}
        except Exception as exc:
            return {"query": query, "mode": "error", "error": f"{type(exc).__name__}: {exc}"}

    return {
        "query": query,
        "embedding_dims": 0,
        "mode": "preview_no_api_key",
    }
