from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.enums import LogLevel
from app.paths import ENV_FILE


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    log_level: LogLevel = LogLevel.INFO
    log_to_file: bool = False
    tavily_api_key: SecretStr | None = None
    http_timeout_seconds: float = 15.0
    wikipedia_contact: str = ""
    google_api_key: SecretStr | None = None
    llm_model: str = "gemini-2.5-flash"
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2
    # JSON list in .env, e.g. CORS_ORIGINS=["http://localhost:5173"]; empty when the page is served by this app.
    cors_origins: list[str] = []
    api_docs_enabled: bool = True

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: object) -> object:
        """Accept 'info' as well as 'INFO'."""
        if isinstance(value, str):
            return value.strip().upper()
        return value


settings = Settings()
