from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    MODEL_NAME: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384
    DEDUP_THRESHOLD: float = 0.92
    HYBRID_ALPHA: float = 0.7
    DATA_DIR: str = "data"


settings = Settings()
