from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.enums import LogLevel
from app.paths import ENV_FILE


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    log_level: LogLevel = LogLevel.INFO
    log_to_file: bool = False

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: object) -> object:
        """Accept 'info' as well as 'INFO'."""
        if isinstance(value, str):
            return value.strip().upper()
        return value


settings = Settings()
