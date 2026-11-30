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


def _sanitize_prompt(prompt: str, max_len: int = 110) -> str:
    cleaned = " ".join(re.sub(r"[^a-zA-Z0-9 ]+", " ", prompt or "").split())
    return cleaned[:max_len]


def _sanitize_overlay_text(text: str, max_len: int = 24) -> str:
    cleaned = " ".join(re.sub(r"[^a-zA-Z0-9 -]+", " ", text or "").split())
    if len(cleaned) <= max_len:
        return cleaned or "Studio Product"
    trimmed = cleaned[:max_len].rsplit(" ", 1)[0].strip()
    return trimmed or cleaned[:max_len]


def upload_and_transform_product(
    file_path: str,
    title: str,
    price_inr: str,
    bg_scene_prompt: str = "warm sunlit wooden tabletop with soft natural light",
    studio_image_bytes: bytes | None = None,
    replace_from: str = "",
    replace_to: str = "",
    preserve_geometry: bool = True,
) -> dict:
    """Uploads raw photo + Gemini studio image (or runs GenReplace + GenBgReplace + GenRestore + Studio Grade)."""
    _configure_cloudinary()

    raw_upload = cloudinary.uploader.upload(
        file_path,
        folder="karigarlens/products",
        resource_type="image",
    )
    public_id = raw_upload["public_id"]
    original_url = raw_upload["secure_url"]

    safe_prompt = _sanitize_prompt(bg_scene_prompt) or "warm sunlit wooden tabletop with soft natural light"
    safe_from = _sanitize_prompt(replace_from, max_len=50)
    safe_to = _sanitize_prompt(replace_to, max_len=110)
    safe_title = _sanitize_overlay_text(title, max_len=24)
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

    # Path A: Gemini image-to-image retouched photo uploaded directly to Cloudinary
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
                {"width": 1080, "crop": "limit"},
                {"effect": "unsharp_mask:60"},
                {"quality": "auto:best", "fetch_format": "auto"},
            ],
        )

        whatsapp_flyer_url, _ = cloudinary_url(
            studio_public_id,
            secure=True,
            transformation=[
                {"width": 960, "height": 960, "crop": "fill", "gravity": "auto"},
                banner_overlay,
                {"quality": "auto:best", "fetch_format": "auto"},
            ],
        )

        return {
            "public_id": studio_public_id,
            "original_url": original_url,
            "studio_url": studio_url,
            "whatsapp_flyer_url": whatsapp_flyer_url,
            "studio_engine": "gemini_image_retouch",
        }

    # Path B: Full Cloudinary GenAI retouch + studio color/sharpness finish
    studio_grade = [
        {"effect": "gen_restore"},
        {"effect": "improve"},
        {"effect": "contrast:12"},
        {"effect": "vibrance:15"},
        {"effect": "unsharp_mask:80"},
        {"quality": "auto:best", "fetch_format": "auto"},
    ]

    studio_transforms = [{"width": 1080, "crop": "limit"}]
    if safe_from and safe_to:
        mode_flag = ";preserve-geometry_true" if preserve_geometry else ";multiple_true"
        studio_transforms.append(
            {"effect": f"gen_replace:from_{safe_from};to_{safe_to}{mode_flag}"}
        )
    studio_transforms.append({"effect": f"gen_background_replace:prompt_{safe_prompt}"})
    studio_transforms.extend(studio_grade)

    studio_url, _ = cloudinary_url(
        public_id,
        secure=True,
        transformation=studio_transforms,
    )

    flyer_transforms = [{"width": 960, "height": 960, "crop": "fill", "gravity": "auto"}]
    if safe_from and safe_to:
        mode_flag = ";preserve-geometry_true" if preserve_geometry else ";multiple_true"
        flyer_transforms.append(
            {"effect": f"gen_replace:from_{safe_from};to_{safe_to}{mode_flag}"}
        )
    flyer_transforms.append({"effect": f"gen_background_replace:prompt_{safe_prompt}"})
    flyer_transforms.extend([
        {"effect": "gen_restore"},
        {"effect": "improve"},
        {"effect": "contrast:12"},
        {"effect": "vibrance:15"},
        {"effect": "unsharp_mask:80"},
        banner_overlay,
        {"quality": "auto:best", "fetch_format": "auto"},
    ])

    whatsapp_flyer_url, _ = cloudinary_url(
        public_id,
        secure=True,
        transformation=flyer_transforms,
    )

    return {
        "public_id": public_id,
        "original_url": original_url,
        "studio_url": studio_url,
        "whatsapp_flyer_url": whatsapp_flyer_url,
        "studio_engine": "cloudinary_gen_replace_restore",
    }
