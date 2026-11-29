import os
import tempfile
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="KarigarLens API",
    description="10-Second Voice-to-Storefront AI Studio powered by Google Gemini & Cloudinary",
    version="0.1.0",
)

# Allow GitHub Pages / Vercel frontend to call this backend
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


@app.post("/api/transform")
async def transform_product(
    image: UploadFile = File(...),
    voice_transcript: str = Form("Handcrafted local artisan product, Rs 250"),
    price_inr: str = Form("250"),
):
    """
    Runs the full KarigarLens pipeline:
    1. Gemini 3.5 Flash-Lite -> Photo Quality Audit
    2. Gemini 4 Hydrogen     -> EN / BN / HI Structured Catalog
    3. Cloudinary GenAI      -> Studio Background Replace + WhatsApp Flyer
    Falls back cleanly to preview mode if API keys are not set yet.
    """
    image_bytes = await image.read()
    mime_type = image.content_type or "image/jpeg"

    # --- 1. Gemini Pipeline ---
    if _has_gemini_key():
        from services.gemini_engine import audit_product_photo, generate_artisan_listing

        audit = audit_product_photo(image_bytes, mime_type=mime_type).model_dump()
        listing = generate_artisan_listing(
            image_bytes, voice_transcript=voice_transcript, mime_type=mime_type
        ).model_dump()
        gemini_mode = "live"
    else:
        audit = {
            "lighting_score": 4,
            "background_clutter": True,
            "needs_studio_cleanup": True,
            "improvement_tip": "Dim lighting and cluttered backdrop detected; triggering Cloudinary studio upgrade.",
        }
        listing = {
            "title_en": "Handcrafted Local Artisan Product",
            "description_en": f"Authentic handmade item crafted by local artisans. Seller note: {voice_transcript}",
            "description_bn": "স্থানীয় শিল্পীদের হাতে তৈরি খাঁটি হস্তশিল্প। সরাসরি কারিগরের কাছ থেকে সংগৃহীত।",
            "description_hi": "स्थानीय कारीगरों द्वारा हस्तनिर्मित प्रामाणिक उत्पाद। सीधे कलाकार से प्राप्त।",
            "suggested_price_inr": f"₹{price_inr}",
            "seo_tags": ["#HandmadeInIndia", "#VocalForLocal", "#KarigarLens"],
        }
        gemini_mode = "preview_no_api_key"

    # --- 2. Cloudinary Pipeline ---
    if _has_cloudinary_keys():
        from services.cloudinary_studio import upload_and_transform_product

        suffix = os.path.splitext(image.filename or "upload.jpg")[1] or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name

        try:
            media = upload_and_transform_product(
                file_path=tmp_path,
                title=listing["title_en"][:30],
                price_inr=price_inr,
            )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        cloudinary_mode = "live"
    else:
        media = {
            "public_id": "preview/sample",
            "original_url": None,
            "studio_url": None,
            "whatsapp_flyer_url": None,
            "note": "Add CLOUDINARY_* env vars in Render to enable live Generative AI transformations.",
        }
        cloudinary_mode = "preview_no_api_key"

    return {
        "mode": {"gemini": gemini_mode, "cloudinary": cloudinary_mode},
        "audit": audit,
        "listing": listing,
        "media": media,
    }


@app.post("/api/search")
async def semantic_search(query: str = Form(...)):
    """Placeholder endpoint ready to upgrade with gemini-embedding-2 + Supabase pgvector."""
    if _has_gemini_key():
        from services.gemini_engine import embed_product_for_search

        vector = embed_product_for_search(query)
        return {"query": query, "embedding_dims": len(vector), "mode": "live"}

    return {
        "query": query,
        "embedding_dims": 0,
        "mode": "preview_no_api_key",
        "message": "Set GEMINI_API_KEY and connect Supabase pgvector to enable live cross-modal search.",
    }
