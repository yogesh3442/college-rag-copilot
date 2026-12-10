from dataclasses import dataclass
import os
from dotenv import load_dotenv

# =====================================================================
# IS FILE ME TUMHE KOI BHI API KEY YA VALUE NAHI DALNI HAI.
# Ye code apne aap tumhari .env file se keys read aur verify karega.
# =====================================================================

load_dotenv()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    personal_api_url: str
    personal_api_key: str
    embed_model: str = "gemini-embedding-001"
    chat_model: str = "gemini-3.5-flash-lite"


def load_settings() -> Settings:
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    api_url = os.getenv("PERSONAL_API_URL", "https://onest-api.onrender.com").strip()
    api_key = os.getenv("PERSONAL_API_KEY", "").strip()

    if not gemini_key or gemini_key == "paste-your-real-gemini-key-here":
        raise ValueError(
            "GEMINI_API_KEY is missing or still set to the placeholder in .env."
        )

    if not api_key or api_key == "your-render-api-key-here":
        raise ValueError(
            "PERSONAL_API_KEY is missing or still set to the placeholder in .env."
        )

    if not api_url.startswith(("http://", "https://")):
        raise ValueError("PERSONAL_API_URL must start with http:// or https://.")

    return Settings(
        gemini_api_key=gemini_key,
        personal_api_url=api_url.rstrip("/"),
        personal_api_key=api_key,
    )

