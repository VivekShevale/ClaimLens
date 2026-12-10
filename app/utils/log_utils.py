import logging
from logging.handlers import RotatingFileHandler

from app.config import settings
from app.constants import LOG_FILE_BACKUP_COUNT, LOG_FILE_MAX_BYTES, LOG_FORMAT
from app.paths import LOGS_DIR


class LogUtils:
    """Configure and provide application-wide loggers."""

    @staticmethod
    def configure_logging() -> None:
        """Send logs to the console, and to a rotating file when LOG_TO_FILE is true."""
        formatter = logging.Formatter(LOG_FORMAT)
        handlers: list[logging.Handler] = [logging.StreamHandler()]
        if settings.log_to_file:
            handlers.append(LogUtils.create_file_handler())
        for handler in handlers:
            handler.setFormatter(formatter)
        logging.basicConfig(level=settings.log_level.value, handlers=handlers, force=True)

    @staticmethod
    def create_file_handler() -> RotatingFileHandler:
        """Create the rotating log file handler (logs/app.log)."""
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        return RotatingFileHandler(
            LOGS_DIR / "app.log",
            maxBytes=LOG_FILE_MAX_BYTES,
            backupCount=LOG_FILE_BACKUP_COUNT,
            encoding="utf-8",
        )

    @staticmethod
    def get_logger(name: str) -> logging.Logger:
        """Return a named logger for a module."""
        return logging.getLogger(name)
