# app/config.py

from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # App
    app_name: str = "FlexiChat Service"
    debug: bool = False
    port: int = 8001
    host: str = "0.0.0.0"
    
    # MongoDB
    mongodb_url: str
    mongodb_db_name: str = "flexichat"
    
    # Redis
    redis_url: str = "redis://localhost:6379"
    
    # LLM Providers
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    google_api_key: str | None = None
    
    # Security
    secret_key: str
    
    # CORS
    allowed_origins: List[str] = ["http://localhost:3000"]
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False
    )


settings = Settings()