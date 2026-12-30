"""Temporary diagnostic for FRK-209: fail with the stage hashes so CI's are readable."""

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]


def test_print_stage_hashes(tmp_path: Path) -> None:
    done = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "scripts/stage_hashes.py"), str(tmp_path)],
        capture_output=True, text=True, cwd=ROOT, timeout=600, check=False,
    )  # fmt: skip
    probe = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "scripts/libm_probe.py")],
        capture_output=True, text=True, cwd=ROOT, timeout=300, check=False,
    )  # fmt: skip
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0].replace("\n", " | ")
    raise AssertionError(
        "LIBMPROBE "
        + probe.stdout.strip()
        + probe.stderr[-300:]
        + " CPU "
        + cpu[:900]
        + " ENDPROBE STAGEHASHES "
        + done.stdout.replace("\n", " ")
        + done.stderr[-300:]
    )
