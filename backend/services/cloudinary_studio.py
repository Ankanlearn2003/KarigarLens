import os
import re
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
) -> dict:
    """Uploads raw photo and generates an enhanced, scene-replaced studio image + WhatsApp card."""
    _configure_cloudinary()

    upload_result = cloudinary.uploader.upload(
        file_path,
        folder="karigarlens/products",
        resource_type="image",
    )
    public_id = upload_result["public_id"]
    original_url = upload_result["secure_url"]

    safe_prompt = _sanitize_prompt(bg_scene_prompt)
    safe_title = _sanitize_overlay_text(title, max_len=26)
    safe_price = re.sub(r"[^0-9.,]", "", str(price_inr)) or "250"

    # Enhanced image + contextual background scene (no plain background cutout)
    studio_url, _ = cloudinary_url(
        public_id,
        secure=True,
        transformation=[
            {"width": 1000, "crop": "limit"},
            {"effect": f"gen_background_replace:prompt_{safe_prompt}"},
            {"effect": "enhance"},
            {"effect": "sharpen:45"},
            {"quality": "auto", "fetch_format": "auto"},
        ],
    )

    # Square WhatsApp catalog card built on top of the enhanced scene
    whatsapp_flyer_url, _ = cloudinary_url(
        public_id,
        secure=True,
        transformation=[
            {"width": 900, "height": 900, "crop": "fill", "gravity": "auto"},
            {"effect": f"gen_background_replace:prompt_{safe_prompt}"},
            {"effect": "enhance"},
            {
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
            },
            {"quality": "auto", "fetch_format": "auto"},
        ],
    )

    return {
        "public_id": public_id,
        "original_url": original_url,
        "studio_url": studio_url,
        "whatsapp_flyer_url": whatsapp_flyer_url,
    }
