import argparse
from pathlib import Path

import pytest

from app.cli import read_text


def test_read_text_rejects_a_file_that_is_not_utf8(tmp_path: Path) -> None:
    speech = tmp_path / "speech.txt"
    speech.write_bytes("Café owners say “no”.".encode("cp1252"))
    with pytest.raises(SystemExit, match="not UTF-8"):
        read_text(argparse.Namespace(text=None, file=str(speech)))


def test_read_text_reads_a_utf8_file(tmp_path: Path) -> None:
    speech = tmp_path / "speech.txt"
    speech.write_text("The Eiffel Tower is in Paris.", encoding="utf-8")
    assert read_text(argparse.Namespace(text=None, file=str(speech))) == "The Eiffel Tower is in Paris."
