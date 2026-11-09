"""End-to-end test against a LOCAL control plane (wrangler dev) with the local provider (CPU Blender).

  cd controlplane && npx wrangler d1 migrations apply render-broker --local
  printf 'ADMIN_TOKEN=local-test-admin-token\nLEASE_SECONDS=20\nWORKER_LOST_SECONDS=30\n' > .dev.vars
  npx wrangler dev --local --test-scheduled --port 8787
  # other terminal, repo root:
  uv run python tests/e2e_local.py <scene.blend>

Checks: (A) two "sessions" submit at once and both finish; (B) a worker killed mid-render is
detected, its view re-queued and finished by a replacement machine; machines end themselves.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("RB_CP_URL", "http://127.0.0.1:8787")
os.environ.setdefault("RB_ADMIN_TOKEN", "local-test-admin-token")
os.environ.setdefault("RB_STORAGE", "cp")
os.environ.setdefault("RB_PROVIDERS", "local")
os.environ.setdefault("RB_LINGER_S", "15")
os.environ.setdefault("RB_LOCAL_MAX", "2")
os.environ.setdefault("RB_HOME", os.path.join(tempfile.gettempdir(), "rb-e2e-home"))

from render_broker.broker import Broker  # noqa: E402
from render_broker.providers.local import _PROCS, kill_tree  # noqa: E402

BLEND = sys.argv[1]
FINAL = {"done", "partial", "cancelled", "over_budget", "failed"}


def wait_job(b: Broker, job: str, timeout: float = 600, reap_every: float = 10) -> dict:
    t0 = time.time()
    last_reap = 0.0
    while time.time() - t0 < timeout:
        if time.time() - last_reap > reap_every:  # stands in for the 1-minute cron
            b.cp.reap()
            last_reap = time.time()
        b.supervise_once()
        s = b.status(job)
        if s.get("stage") == "failed" or s.get("status") in FINAL:
            return s
        time.sleep(3)
    raise TimeoutError(job)


def test_concurrent_sessions():
    print("== A: two sessions submit at the same time")
    py = sys.executable
    procs = [subprocess.Popen([py, "-m", "render_broker.cli", "submit", BLEND, "--quality", "preview", "--wait",
                               "--out", os.path.join(tempfile.gettempdir(), f"rb-e2e-out-{i}")],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for i in range(2)]
    outs = [p.communicate(timeout=900)[0] for p in procs]
    for i, o in enumerate(outs):
        tail = o.strip().splitlines()[-12:]
        print(f"-- session {i} exit={procs[i].returncode}\n   " + "\n   ".join(tail))
        assert procs[i].returncode == 0, "session failed"
        assert '"not_ready": []' in o, "views missing"
    print("A passed")


def test_preemption():
    print("== B: kill the machine that is rendering the only view")
    b = Broker()
    # let the warm pool from test A drain, otherwise a warm machine takes the view (which is the point of it)
    for _ in range(60):
        b.cp.reap()
        if b.cp.capacity(0, "").get("idle_workers", 0) == 0:
            break
        time.sleep(3)
    r = b.submit(BLEND, cameras=["Pano_Living"], quality="final", samples=2000, width=1000, height=500,
                 title="preempt", wait_s=120)
    job = r["job_id"]
    assert r.get("stage") in ("running", "launching"), r
    victim = None
    for _ in range(180):
        d = b.cp.get_job(job)
        leased = [t for t in d["tasks"] if t["status"] == "leased"]
        if leased:
            w = next((w for w in d["workers"] if w["id"] == leased[0]["lease_worker"]), None)
            if w and w.get("instance_id") in _PROCS:
                victim = w["instance_id"]
                break
        time.sleep(1)
    assert victim, "could not find the rendering machine"
    time.sleep(4)
    print("killing machine", victim)
    kill_tree(_PROCS.pop(victim))
    s = wait_job(b, job)
    d = b.cp.get_job(job)
    kinds = [e["kind"] for e in d["events"]]
    ended = [(w["id"], w["end_reason"]) for w in d["workers"]]
    print("status", s.get("status"), "views", s.get("views"), "cost", s.get("cost_usd"))
    print("workers", ended)
    print("events", kinds)
    assert s.get("status") == "done", s
    assert any(r and "lost" in r for _, r in ended), "killed worker not detected as lost"
    assert len(d["workers"]) >= 2, "no replacement machine was launched"
    print("B passed")


if __name__ == "__main__":
    if "--only-b" not in sys.argv:
        test_concurrent_sessions()
    test_preemption()
    print("ALL PASSED")
