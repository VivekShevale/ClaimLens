"""Download every dataset ClaimLens trains on, then build the processed files."""

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from app.constants import (
    CHECKSUM_CHUNK_BYTES,
    CLAIMBUSTER_MD5,
    CT22_FILE_CODES,
    CT22_URL,
    DOWNLOAD_TIMEOUT_SECONDS,
    DOWNLOAD_USER_AGENT,
    FEVER_SPLIT_OF,
    FEVER_URL,
    GLOVE_URL,
    ZENODO_URL,
)
from app.enums import Ct22Subtask
from app.exceptions import DataFileError, DownloadError
from app.paths import CLAIMBUSTER_RAW, CT22_RAW, FEVER_RAW, ROOT
from app.utils.log_utils import LogUtils

logger = LogUtils.get_logger(__name__)


def list_files() -> list[tuple[str, Path, str | None]]:
    """Return (url, destination, md5 or None) for every dataset file."""
    files: list[tuple[str, Path, str | None]] = [
        (ZENODO_URL.format(name), CLAIMBUSTER_RAW / name, checksum) for name, checksum in CLAIMBUSTER_MD5.items()
    ]
    for subtask, code in CT22_FILE_CODES.items():
        folder = CT22_RAW / subtask.value
        files.append((CT22_URL.format(f"CT22_english_{code}.zip"), folder / f"CT22_english_{code}.zip", None))
        gold = f"CT22_english_{code}_test_gold.zip"
        files.append((CT22_URL.format(f"test%2F{gold}"), folder / gold, None))
    files += [(FEVER_URL.format(name), FEVER_RAW / name, None) for name in FEVER_SPLIT_OF]
    return files


def md5(path: Path) -> str:
    digest = hashlib.md5()
    try:
        with open(path, "rb") as file:
            while chunk := file.read(CHECKSUM_CHUNK_BYTES):
                digest.update(chunk)
    except OSError as exc:
        logger.error("action=data.checksum status=failed file=%s", path.name)
        raise DataFileError() from exc
    return digest.hexdigest()


def fetch(url: str, dest: Path) -> None:
    """Stream url into dest."""
    request = urllib.request.Request(url, headers={"User-Agent": DOWNLOAD_USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response, open(dest, "wb") as file:
            shutil.copyfileobj(response, file)
    except (urllib.error.URLError, TimeoutError) as exc:
        logger.error("action=data.download status=failed file=%s reason=%s", dest.name, exc)
        raise DownloadError() from exc
    except OSError as exc:
        logger.error("action=data.download status=failed file=%s reason=write_failed", dest.name)
        raise DataFileError() from exc


def download(url: str, dest: Path, expected_md5: str | None) -> None:
    """Download url to dest unless it is already there with the right checksum."""
    if dest.exists() and (expected_md5 is None or md5(dest) == expected_md5):
        logger.info("action=data.download status=skipped file=%s", dest.relative_to(ROOT))
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    fetch(url, part)
    if expected_md5 is not None and md5(part) != expected_md5:
        part.unlink()
        logger.error("action=data.download status=failed file=%s reason=checksum_mismatch", dest.name)
        raise DownloadError()
    part.replace(dest)
    size_mb = dest.stat().st_size / 1e6
    logger.info("action=data.download status=success file=%s mb=%.1f", dest.relative_to(ROOT), size_mb)


def run_script(*args: str) -> None:
    try:
        subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True)
    except subprocess.CalledProcessError:
        logger.exception("action=data.run_script status=failed module=%s", args[0])
        raise


def download_glove() -> None:
    """Download GloVe 6B into a temporary folder, keep the subset and delete the zip."""
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "glove.6B.zip"
        download(GLOVE_URL, zip_path, None)
        run_script("scripts.build_glove_subset", str(zip_path))


def main() -> None:
    LogUtils.configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glove", action="store_true", help="also download GloVe 6B (862 MB) and keep a 50k subset")
    args = parser.parse_args()

    for url, dest, checksum in list_files():
        download(url, dest, checksum)
    run_script("scripts.prepare_claimbuster")
    for subtask in Ct22Subtask:
        run_script("scripts.prepare_ct22", subtask.value)
    run_script("scripts.prepare_fever")
    if args.glove:
        download_glove()


if __name__ == "__main__":
    main()
