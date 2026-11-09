"""Local simulator: 'rents' machines by starting worker/agent.py as a subprocess with your local
Blender (CPU). Exercises the whole pipeline (control plane, leases, uploads, accounting) for free."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from ..config import WORKER_DIR, env, env_float
from ..planner import Offer
from .base import LaunchSpec, Provider

_PROCS: dict[str, subprocess.Popen] = {}


def kill_tree(p: subprocess.Popen) -> None:
    """Kill the agent and its Blender child (a real provider destroys the whole machine)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        import signal

        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            p.kill()


class LocalProvider(Provider):
    name = "local"

    def can_launch(self) -> bool:
        return True

    def search(self, min_vram_mb: int, disk_gb: int) -> list[Offer]:
        return [Offer(
            provider="local", offer_id="local", gpu_name="LOCAL", vram_mb=65536,
            price_hr=env_float("RB_LOCAL_FAKE_PRICE", 0.10),  # fake price so cost accounting is visible
            inet_down_mbps=1000, inet_up_mbps=1000, boot_unbilled_s=0, boot_billed_s=5,
            available=int(env("RB_LOCAL_MAX", "2")),
        )]

    def launch(self, offer: Offer, count: int, spec: LaunchSpec) -> list[str]:
        ids = []
        log_dir = Path(tempfile.gettempdir()) / "rb-local-workers"
        log_dir.mkdir(exist_ok=True)
        for _ in range(count):
            iid = "loc" + uuid.uuid4().hex[:10]
            e = dict(os.environ)
            e.update(spec.env)
            e.update({
                "PROVIDER": "local",
                "RB_LOCAL_INSTANCE_ID": iid,
                "RB_FORCE_CPU": "1",
                "RB_NO_DESTROY": "1",
                "BLENDER_BIN": self.cfg.blender_exe,
                "WORK_DIR": str(Path(tempfile.gettempdir()) / "rb-work" / iid),
                "RENDER_SERVER_PY": str(WORKER_DIR / "render_server.py"),
                "PYTHONUNBUFFERED": "1",
            })
            log = open(log_dir / f"{iid}.log", "w", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-u", str(WORKER_DIR / "agent.py")], env=e, stdout=log,
                                 stderr=subprocess.STDOUT, cwd=str(WORKER_DIR), start_new_session=(os.name != "nt"))
            _PROCS[iid] = p
            ids.append(iid)
        return ids

    def destroy(self, instance_id: str) -> bool:
        p = _PROCS.pop(instance_id, None)
        if p and p.poll() is None:
            kill_tree(p)
        return True

    def list_ours(self) -> list[dict]:
        return [{"id": k, "label": "local", "status": "running" if p.poll() is None else f"exit {p.returncode}"}
                for k, p in _PROCS.items()]
