import os
import re
import tempfile
import cloudinary
import cloudinary.uploader
from cloudinary.utils import cloudinary_url


def _configure_cloudinary():
    cloudinary.config(
        cloud_name=os.getenv("CLOUDINARY_CLOUD_NAME"),
        api_key=os.getenv("CLOUDINARY_API_KEY"),
        api_secret=os.getenv("CLOUDINARY_API_SECRET"),
        secure=True,
    )


def _sanitize_prompt(prompt: str) -> str:
    cleaned = " ".join(re.sub(r"[^a-zA-Z0-9 ]+", " ", prompt or "").split())
    return cleaned[:90] or "warm sunlit wooden tabletop with soft natural light"


def _sanitize_overlay_text(text: str, max_len: int = 28) -> str:
    cleaned = " ".join(re.sub(r"[^a-zA-Z0-9 -]+", " ", text or "").split())
    return cleaned[:max_len] or "Local Artisan Product"


def upload_and_transform_product(
    file_path: str,
    title: str,
    price_inr: str,
    bg_scene_prompt: str = "warm sunlit wooden tabletop with soft natural light",
    studio_image_bytes: bytes | None = None,
    obstructing_objects: str = "",
) -> dict:
    """Uploads raw photo + Gemini-retouched studio photo (or runs upgraded Cloudinary GenAI fallback)."""
    _configure_cloudinary()

    raw_upload = cloudinary.uploader.upload(
        file_path,
        folder="karigarlens/products",
        resource_type="image",
    )
    public_id = raw_upload["public_id"]
    original_url = raw_upload["secure_url"]

    safe_prompt = _sanitize_prompt(bg_scene_prompt)
    safe_title = _sanitize_overlay_text(title, max_len=26)
    safe_price = re.sub(r"[^0-9.,]", "", str(price_inr)) or "250"

    banner_overlay = {
        "overlay": {
            "font_family": "Arial",
            "font_size": 34,
            "font_weight": "bold",
            "text": f" {safe_title} - Rs {safe_price} ",
        },
        "color": "#FBBF24",
        "background": "#0F172A",
        "gravity": "south",
        "y": 28,
    }

    # Path A: Full Gemini-retouched studio photo uploaded to Cloudinary (instant load, dust & hands cleaned)
    if studio_image_bytes:
        studio_tmp = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                tmp.write(studio_image_bytes)
                studio_tmp = tmp.name
            studio_upload = cloudinary.uploader.upload(
                studio_tmp,
                folder="karigarlens/studio",
                resource_type="image",
            )
            studio_public_id = studio_upload["public_id"]
        finally:
            if studio_tmp and os.path.exists(studio_tmp):
                os.remove(studio_tmp)

        studio_url, _ = cloudinary_url(
            studio_public_id,
            secure=True,
            transformation=[
                {"width": 1000, "crop": "limit"},
                {"effect": "sharpen:30"},
                {"quality": "auto", "fetch_format": "auto"},
            ],
        )

        whatsapp_flyer_url, _ = cloudinary_url(
            studio_public_id,
            secure=True,
            transformation=[
                {"width": 900, "height": 900, "crop": "fill", "gravity": "auto"},
                banner_overlay,
                {"quality": "auto", "fetch_format": "auto"},
            ],
        )

        return {
            "public_id": studio_public_id,
            "original_url": original_url,
            "studio_url": studio_url,
            "whatsapp_flyer_url": whatsapp_flyer_url,
            "studio_engine": "gemini_image_retouch",
        }

    # Path B: Upgraded Cloudinary fallback (removes hands/obstructions or restores surface + scene replace + improve)
    safe_remove = _sanitize_prompt(obstructing_objects) if obstructing_objects.strip() else ""
    cleanup_step = (
        {"effect": f"gen_remove:prompt_{safe_remove};multiple_true"}
        if safe_remove
        else {"effect": "gen_restore"}
    )

    studio_url, _ = cloudinary_url(
        public_id,
        secure=True,
        transformation=[
            {"width": 1000, "crop": "limit"},
            cleanup_step,
            {"effect": f"gen_background_replace:prompt_{safe_prompt}"},
            {"effect": "improve"},
            {"effect": "sharpen:50"},
            {"quality": "auto", "fetch_format": "auto"},
        ],
    )

    whatsapp_flyer_url, _ = cloudinary_url(
        public_id,
        secure=True,
        transformation=[
            {"width": 900, "height": 900, "crop": "fill", "gravity": "auto"},
            {"effect": f"gen_background_replace:prompt_{safe_prompt}"},
            {"effect": "improve"},
            banner_overlay,
            {"quality": "auto", "fetch_format": "auto"},
        ],
    )

    return {
        "public_id": public_id,
        "original_url": original_url,
        "studio_url": studio_url,
        "whatsapp_flyer_url": whatsapp_flyer_url,
        "studio_engine": "cloudinary_genai_fallback",
    }
