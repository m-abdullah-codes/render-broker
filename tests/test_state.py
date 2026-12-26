"""State files shared by several processes, and `health` without settings. No network.  uv run pytest -q"""
import subprocess
import sys
from pathlib import Path

import pytest

from render_broker.broker import Broker, JobStore
from render_broker.config import Config

HAMMER = """
import sys, time
from pathlib import Path
from render_broker.broker import JobStore
from render_broker.calibration import Calibration
from render_broker.storage import UploadIndex
root, end, i = Path(sys.argv[1]), time.time() + 3, 0
jobs, calib, uploads = JobStore(root), Calibration(root / "calibration.json"), UploadIndex(root / "uploaded.json")
while time.time() < end:
    i += 1
    assert jobs.update("j1", step=i).get("plan") == "keep me", "job details lost"
    calib.record_backend("vast", "optix" if i % 2 else "cuda")
    uploads.add(f"key{i % 20}", i, "x")
"""


def test_two_processes_share_the_state_files(tmp_path):
    """Issue #2: PermissionError on Windows, and a job file that was only locked was taken for a missing one."""
    JobStore(tmp_path).save({"id": "j1", "plan": "keep me"})
    procs = [subprocess.Popen([sys.executable, "-c", HAMMER, str(tmp_path)], stderr=subprocess.PIPE, text=True)
             for _ in range(2)]
    errors = [p.communicate(timeout=60)[1] for p in procs]
    assert [p.returncode for p in procs] == [0, 0], "\n".join(errors)
    assert JobStore(tmp_path).load("j1")["plan"] == "keep me"
    assert not list(tmp_path.glob("*.tmp"))


def test_a_locked_job_file_is_not_a_missing_job(tmp_path, monkeypatch):
    store = JobStore(tmp_path)
    store.save({"id": "j1", "plan": "keep me"})
    real, locked = Path.read_text, [True, True, True]

    def read_text(self, *a, **kw):
        if self.name == "j1.json" and locked:
            locked.pop()
            raise PermissionError(13, "locked by another process")
        return real(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert store.update("j1", step=1) == {"id": "j1", "plan": "keep me", "step": 1}
    assert store.update("j2", step=1) == {"id": "j2", "step": 1}  # really new


@pytest.mark.parametrize("url, says", [("", "not set up yet"), ("render-broker-cp.example.workers.dev", "https://")])
def test_health_explains_a_missing_control_plane(tmp_path, url, says):
    """Issue #3: it showed "unreachable: Request URL is missing an 'http://' or 'https://' protocol"."""
    cfg = Config(cp_url=url, home=tmp_path, providers=["vast"], blender_exe="no-such-blender")
    h = Broker(cfg).health()
    assert says in h["control_plane"] and "unreachable" not in h["control_plane"]
    assert any("RB_CP_URL" in p for p in h["problems"])
    assert not any("control plane has no" in p for p in h["problems"])
