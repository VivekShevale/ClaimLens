"""Download the ready-made NLI and reranker models into models/ at pinned revisions."""

from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError

from app.constants import (
    NLI_MODEL_FILES,
    NLI_MODEL_NAME,
    NLI_MODEL_REVISION,
    RERANKER_MODEL_FILES,
    RERANKER_MODEL_NAME,
    RERANKER_MODEL_REVISION,
)
from app.exceptions import DownloadError
from app.paths import NLI_MODEL_DIR, RERANKER_MODEL_DIR
from app.utils.log_utils import LogUtils

logger = LogUtils.get_logger(__name__)


def download_model(name: str, revision: str, files: list[str], dest: Path) -> None:
    try:
        snapshot_download(name, revision=revision, local_dir=dest, allow_patterns=files)
    except HfHubHTTPError as exc:
        logger.error("action=model.download status=failed model=%s reason=%s", name, exc)
        raise DownloadError() from exc
    logger.info("action=model.download status=success model=%s", name)


def main() -> None:
    LogUtils.configure_logging()
    download_model(NLI_MODEL_NAME, NLI_MODEL_REVISION, NLI_MODEL_FILES, NLI_MODEL_DIR)
    download_model(RERANKER_MODEL_NAME, RERANKER_MODEL_REVISION, RERANKER_MODEL_FILES, RERANKER_MODEL_DIR)


if __name__ == "__main__":
    main()
