from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    PROJECT_NAME: str = "LLM Hallucination Platform"
    ENV: str = "local"
    
    # OpenAI
    OPENAI_API_KEY: str
    OPENAI_MODEL: str = "gpt-4-turbo-preview"
    
    # Vector DB (Weaviate)
    WEAVIATE_URL: str = "http://localhost:8080"
    WEAVIATE_API_KEY: Optional[str] = None
    WEAVIATE_CLASS: str = "ContextChunk"
    
    # Monitoring
    PROMETHEUS_ENABLED: bool = True
    
    # Mitigation
    MAX_RETRIES: int = 2
    STRICT_MODE: bool = False

    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
