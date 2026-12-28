"""IP Webcam address handling and error reporting (no camera needed)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from measurement.ipcam import grab_frame, snapshot_url  # noqa: E402


@pytest.mark.parametrize("typed, expected", [
    ("192.168.1.5:8080", ("http://192.168.1.5:8080/shot.jpg", None)),
    ("https://192.168.1.5:8080/video", ("https://192.168.1.5:8080/shot.jpg", None)),
    ("http://user:pass@192.168.1.5:8080", ("http://192.168.1.5:8080/shot.jpg", ("user", "pass"))),
])
def test_snapshot_url(typed, expected):
    assert snapshot_url(typed) == expected


def test_blank_address_is_a_readable_error():
    with pytest.raises(RuntimeError, match="Enter the IP Webcam address"):
        grab_frame("  ")
