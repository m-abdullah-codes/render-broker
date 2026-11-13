"""Runs tests/blender_render_server_check.py in headless Blender (~5-15 s; skipped without Blender)."""
import subprocess
from pathlib import Path

import pytest

from render_broker.config import get_config


def test_render_server_keeps_persistent_data_across_views():
    exe = get_config().blender_exe
    try:
        subprocess.run([exe, "--version"], capture_output=True, timeout=120, check=True)
    except Exception:
        pytest.skip(f"Blender not runnable at {exe!r} (set RB_BLENDER_EXE)")
    script = Path(__file__).with_name("blender_render_server_check.py")
    p = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    out = p.stdout + p.stderr
    assert p.returncode == 0 and "RENDER SERVER CHECK PASSED" in out, out[-4000:]
