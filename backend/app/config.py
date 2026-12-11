from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "Intelligent Tabular Dataset Analysis & Optimisation System"
    app_version: str = "0.1.0"
    api_prefix: str = "/api"
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    # Storage & Database
    data_dir: Path = PROJECT_ROOT / "data"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    database_url: str = f"sqlite:///{PROJECT_ROOT / 'data' / 'app.db'}"
    max_upload_mb: int = 100

    # Data Quality & Profiling Thresholds
    near_constant_threshold: float = 0.95
    high_correlation_threshold: float = 0.85

    # Local Ollama AI Settings
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:4b"
    ollama_request_timeout: float = 240.0
    ollama_temperature: float = 0.1
    ollama_enabled: bool = True


settings = Settings()


def ensure_directories() -> None:
    """Create required local storage directories if they do not exist."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
