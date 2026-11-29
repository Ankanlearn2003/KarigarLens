import os
import cloudinary
import cloudinary.uploader
from cloudinary import CloudinaryImage

cloudinary.config(
    cloud_name=os.getenv("CLOUDINARY_CLOUD_NAME"),
    api_key=os.getenv("CLOUDINARY_API_KEY"),
    api_secret=os.getenv("CLOUDINARY_API_SECRET"),
    secure=True,
)


def upload_and_transform_product(file_path: str, title: str, price_inr: str) -> dict:
    """Uploads raw artisan photo and generates studio-enhanced + WhatsApp flyer URLs."""
    upload_result = cloudinary.uploader.upload(
        file_path,
        folder="karigarlens/products",
        resource_type="image",
        tags=["karigarlens", "artisan-product"],
    )
    public_id = upload_result["public_id"]

    studio_url = CloudinaryImage(public_id).build_url(
        transformation=[
            {"effect": "gen_background_replace:prompt_clean minimalist warm studio tabletop with soft daylight"},
            {"effect": "gen_restore"},
            {"effect": "enhance"},
            {"width": 1080, "height": 1080, "crop": "fill", "gravity": "auto"},
            {"quality": "auto", "fetch_format": "auto"},
        ]
    )

    flyer_url = CloudinaryImage(public_id).build_url(
        transformation=[
            {"effect": "gen_background_replace:prompt_clean minimalist warm studio tabletop with soft daylight"},
            {"effect": "enhance"},
            {"width": 1080, "height": 1080, "crop": "fill", "gravity": "auto"},
            {
                "overlay": {
                    "font_family": "Arial",
                    "font_size": 48,
                    "font_weight": "bold",
                    "text": f"{title} | Rs. {price_inr}",
                },
                "color": "#FFFFFF",
                "background": "#111827",
                "gravity": "south",
                "y": 40,
            },
            {"quality": "auto", "fetch_format": "auto"},
        ]
    )

    return {
        "public_id": public_id,
        "original_url": upload_result["secure_url"],
        "studio_url": studio_url,
        "whatsapp_flyer_url": flyer_url,
    }
