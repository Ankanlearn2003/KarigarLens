# KarigarLens

> **10-Second Voice-to-Storefront AI Studio & Visual Discovery Engine for Local Artisans and Small Shopkeepers**

Built for **MLH Hack Days 2026 @ GDG On Campus TIEM Habra**.

## The Problem
Millions of local artisans, handloom weavers, and neighborhood shopkeepers make great products but struggle to sell online due to poor smartphone lighting, cluttered shop backgrounds, lack of photo-editing skills, and English copywriting barriers.

## The Solution
A seller snaps one casual smartphone photo and records a 5-second voice note in **Bengali, Hindi, or English**. In under 10 seconds, **KarigarLens** turns it into:
1. **Calibrated Photo Quality Audit** powered by Google Gemini (`gemini-3.5-flash-lite`)
2. **1-Click Studio-Grade Product Photo** powered by Cloudinary Generative AI (`e_gen_background_replace`, `e_gen_restore`, `e_enhance`) with an interactive **Before / After** slider
3. **Multilingual E-Commerce Listing** (English, Bengali, Hindi) powered by Google Gemini (`gemini-4-hydrogen`) with strict structured JSON output
4. **Downloadable WhatsApp Catalog Flyer** with dynamic price badges overlaid by Cloudinary (`l_text`)
5. **Cross-Modal Buyer Discovery** powered by `gemini-embedding-2` + Supabase `pgvector` (search by photo, voice, or text)

## System Architecture
```text
[Seller Photo + 5s Voice Note (BN/HI/EN)]
                   │
                   ▼
        [Next.js Mobile Web App]
                   │
                   ▼
       [FastAPI Orchestration API]
          ├──► Cloudinary Upload & Generative Studio Pipeline
          │      (Background Replace + Restore + Price Overlay Card)
          ├──► Google Gemini (`gemini-3.5-flash-lite`) → Photo Quality Audit
          ├──► Google Gemini (`gemini-4-hydrogen`)     → Structured Multilingual JSON
          └──► Google Gemini (`gemini-embedding-2`)    → Supabase pgvector Search
