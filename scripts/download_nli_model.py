"""Download the ready-made NLI model into models/nli_deberta_base at a pinned revision."""

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError

from app.constants import NLI_MODEL_FILES, NLI_MODEL_NAME, NLI_MODEL_REVISION
from app.exceptions import DownloadError
from app.paths import NLI_MODEL_DIR
from app.utils.log_utils import LogUtils

logger = LogUtils.get_logger(__name__)


def main() -> None:
    LogUtils.configure_logging()
    try:
        snapshot_download(
            NLI_MODEL_NAME, revision=NLI_MODEL_REVISION, local_dir=NLI_MODEL_DIR, allow_patterns=NLI_MODEL_FILES
        )
    except HfHubHTTPError as exc:
        logger.error("action=model.download status=failed model=%s reason=%s", NLI_MODEL_NAME, exc)
        raise DownloadError() from exc
    logger.info("action=model.download status=success model=%s", NLI_MODEL_NAME)


if __name__ == "__main__":
    main()
