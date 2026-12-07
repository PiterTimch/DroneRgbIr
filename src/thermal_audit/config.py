from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    model_type: Literal["auto", "supervised_pt", "patchcore"] = "auto"
    weights_dir: Path = Path("weights")
    supervised_weights_path: Path = Path("weights/supervised_late_seed46_c81349a21c73b56b.pt")
    patchcore_weights_path: Path = Path("weights/patchcore_wrn50_v2.pt")
    device: str = "auto"
    img_size: tuple[int, int] = (256, 256)
    pixel_threshold: float = 0.5
    min_zone_px: int = 40
    groq_api_key: str = ""
    gemini_api_key: str = ""
    openrouter_api_key: str = ""
    deepseek_api_key: str = ""

    @field_validator("img_size", mode="before")
    @classmethod
    def parse_img_size(cls, value):
        if isinstance(value, str):
            return tuple(int(x.strip()) for x in value.replace("x", ",").split(","))
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
