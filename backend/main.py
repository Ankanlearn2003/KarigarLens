import asyncio
import os
import tempfile
import traceback
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="KarigarLens API",
    description="Voice-to-Storefront Studio powered by Google Gemini & Cloudinary",
    version="0.6.3",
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
        "lighting_score": 5,
        "background_clutter": True,
        "needs_studio_cleanup": True,
        "improvement_tip": "Adjust lighting and place the item on a clean surface matching its style.",
    }


def _fallback_listing(voice_transcript: str, price_inr: str) -> dict:
    note = f" Seller note: {voice_transcript}" if voice_transcript.strip() else ""
    return {
        "title_en": "Handcrafted Local Artisan Product",
        "short_title": "Local Artisan Product",
        "description_en": f"Authentic handmade item crafted by local artisans.{note}",
        "description_bn": "স্থানীয় শিল্পীদের হাতে তৈরি খাঁটি হস্তশিল্প। সরাসরি কারিগরের কাছ থেকে সংগৃহীত।",
        "description_hi": "स्थानीय कारीगरों द्वारा हस्तनिर्मित प्रामाणिक उत्पाद। सीधे कलाकार से प्राप्त।",
        "suggested_price_inr": f"₹{price_inr}",
        "seo_tags": ["#HandmadeInIndia", "#VocalForLocal", "#KarigarLens"],
    }


def _fallback_bg_prompt(price_inr: str) -> str:
    try:
        amount = float("".join(ch for ch in str(price_inr) if ch.isdigit() or ch == ".") or 250)
    except ValueError:
        amount = 250
    if amount >= 1500:
        return "luxury cream marble pedestal with warm golden boutique lighting"
    if amount >= 500:
        return "modern minimalist matte tabletop with soft directional studio lighting"
    return "warm sunlit rustic wooden table with soft natural morning light"


@app.api_route("/", methods=["GET", "HEAD"])
def root():
    return {
        "service": "KarigarLens Backend API",
        "status": "live",
        "gemini_ready": _has_gemini_key(),
        "cloudinary_ready": _has_cloudinary_keys(),
        "docs": "/docs",
    }


@app.api_route("/health", methods=["GET", "HEAD"])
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
        return {"count": len(names), "models": names[:35]}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


@app.post("/api/auto-prompt")
async def auto_prompt(image: UploadFile = File(...)):
    if not _has_gemini_key():
        return {"product_prompt": "", "suggested_price_inr": ""}
    try:
        from services.gemini_engine import describe_product_quick

        image_bytes = await image.read()
        mime_type = image.content_type or "image/jpeg"
        quick = await asyncio.to_thread(
            describe_product_quick, image_bytes, mime_type=mime_type
        )
        clean_price = "".join(ch for ch in str(quick.suggested_price_inr) if ch.isdigit()) or "250"
        return {
            "product_prompt": quick.product_prompt,
            "suggested_price_inr": clean_price,
        }
    except Exception as exc:
        print(f"[KarigarLens] auto-prompt failed: {exc}")
        return {"product_prompt": "", "suggested_price_inr": ""}


@app.post("/api/transform")
async def transform_product(
    image: UploadFile = File(...),
    voice_transcript: str = Form(""),
    price_inr: str = Form("250"),
):
    image_bytes = await image.read()
    mime_type = image.content_type or "image/jpeg"
    errors = {}
    gemini_model_used = None
    image_model_used = None
    replace_from = ""
    replace_to = ""
    preserve_geometry = True
    studio_image_bytes = None

    # --- 1. Gemini Vision Audit + Listing + Price-Aware Scene + Retouch Plan ---
    if _has_gemini_key():
        try:
            from services.gemini_engine import analyze_product

            analysis, gemini_model_used = await asyncio.to_thread(
                analyze_product,
                image_bytes,
                voice_transcript=voice_transcript,
                price_inr=price_inr,
                mime_type=mime_type,
            )
            audit = analysis.audit.model_dump()
            listing = analysis.listing.model_dump()
            bg_scene_prompt = analysis.bg_scene_prompt
            replace_from = analysis.replace_from or ""
            replace_to = analysis.replace_to or ""
            preserve_geometry = bool(analysis.preserve_geometry)
            gemini_mode = "live"
        except Exception as exc:
            traceback.print_exc()
            errors["gemini"] = f"{type(exc).__name__}: {exc}"
            audit = _fallback_audit()
            listing = _fallback_listing(voice_transcript, price_inr)
            bg_scene_prompt = _fallback_bg_prompt(price_inr)
            gemini_mode = "fallback_on_error"

        # --- 1b. Gemini Full Studio Image Retouch (if enabled on API key) ---
        try:
            from services.gemini_engine import generate_studio_image

            studio_image_bytes, _, image_model_used = await asyncio.to_thread(
                generate_studio_image,
                image_bytes=image_bytes,
                bg_scene_prompt=bg_scene_prompt,
                price_inr=price_inr,
                replace_from=replace_from,
                replace_to=replace_to,
                preserve_geometry=preserve_geometry,
                mime_type=mime_type,
            )
        except Exception as exc:
            traceback.print_exc()
            errors["gemini_image"] = f"{type(exc).__name__}: {exc}"
    else:
        audit = _fallback_audit()
        listing = _fallback_listing(voice_transcript, price_inr)
        bg_scene_prompt = _fallback_bg_prompt(price_inr)
        gemini_mode = "preview_no_api_key"

    # --- 2. Cloudinary Delivery + GenReplace/GenBgReplace/GenRestore ---
    if _has_cloudinary_keys():
        tmp_path = None
        try:
            from services.cloudinary_studio import upload_and_transform_product

            suffix = os.path.splitext(image.filename or "upload.jpg")[1] or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(image_bytes)
                tmp_path = tmp.name

            media = await asyncio.to_thread(
                upload_and_transform_product,
                file_path=tmp_path,
                title=listing.get("short_title") or listing["title_en"],
                price_inr=price_inr,
                bg_scene_prompt=bg_scene_prompt,
                studio_image_bytes=studio_image_bytes,
                replace_from=replace_from,
                replace_to=replace_to,
                preserve_geometry=preserve_geometry,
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
        "image_model_used": image_model_used,
        "bg_scene_prompt": bg_scene_prompt,
        "retouch_plan": {
            "replace_from": replace_from,
            "replace_to": replace_to,
            "preserve_geometry": preserve_geometry,
        },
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

            vector = await asyncio.to_thread(embed_product_for_search, query)
            return {"query": query, "embedding_dims": len(vector), "mode": "live"}
        except Exception as exc:
            return {"query": query, "mode": "error", "error": f"{type(exc).__name__}: {exc}"}

    return {
        "query": query,
        "embedding_dims": 0,
        "mode": "preview_no_api_key",
    }
