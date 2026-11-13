"""End-to-end test against a LOCAL control plane (wrangler dev) with the local provider (CPU Blender).

  cd controlplane && npx wrangler d1 migrations apply render-broker --local
  printf 'ADMIN_TOKEN=local-test-admin-token\nLEASE_SECONDS=20\nWORKER_LOST_SECONDS=30\n' > .dev.vars
  npx wrangler dev --local --test-scheduled --port 8787
  # other terminal, repo root (scenes from tests/make_test_scene.py):
  uv run python tests/e2e_local.py <dir>/test_room.blend [--only a,b,c,d]

Checks: (A) two "sessions" submit at once and both finish; (B) a worker killed mid-render is
detected, its view re-queued and finished by a replacement machine; machines end themselves;
(C) a view longer than the reaper's idle limit, right after another view on the same machine, is not
killed (long_view.blend, ~3 min); (D) from the second view on one machine, a view changes only the camera
(persistent data kept), with the render time of each view (views_bench.blend).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("RB_CP_URL", "http://127.0.0.1:8787")
os.environ.setdefault("RB_ADMIN_TOKEN", "local-test-admin-token")
os.environ.setdefault("RB_STORAGE", "cp")
os.environ.setdefault("RB_PROVIDERS", "local")
os.environ.setdefault("RB_LINGER_S", "15")
os.environ.setdefault("RB_LOCAL_MAX", "2")
os.environ.setdefault("RB_HOME", os.path.join(tempfile.gettempdir(), "rb-e2e-home"))

from render_broker.broker import Broker  # noqa: E402
from render_broker.config import Config  # noqa: E402
from render_broker.providers.local import _PROCS, kill_tree  # noqa: E402

BLEND = sys.argv[1]
SCENES = Path(BLEND).resolve().parent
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


def drain_warm_pool(b: Broker) -> None:
    """Let earlier tests' warm machines leave, otherwise one of them takes the next job's views (which is
    the point of the warm pool, but not what these tests measure)."""
    for _ in range(60):
        b.cp.reap()
        if b.cp.capacity(0, "").get("idle_workers", 0) == 0:
            return
        time.sleep(3)


def test_preemption():
    print("== B: kill the machine that is rendering the only view")
    b = Broker()
    drain_warm_pool(b)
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


def one_machine() -> Broker:
    """A broker that plans a single machine, so every view of a job follows the previous one on it."""
    return Broker(Config(max_machines=1))


def test_long_view_after_another():
    print("== C: a view longer than the reaper's idle limit, right after another view on the same machine")
    b = one_machine()
    drain_warm_pool(b)
    r = b.submit(str(SCENES / "long_view.blend"), cameras=["Cam_Fast", "Cam_Slow"], quality="final",
                 title="long-view", wait_s=120)
    job = r["job_id"]
    s = wait_job(b, job, timeout=1500)
    d = b.cp.get_job(job)
    tasks = {t["name"]: t for t in d["tasks"]}
    own = [w for w in d["workers"] if w["job_id"] == job]
    slow = tasks["Cam_Slow"]
    print("status", s.get("status"), "views", {n: (t["status"], t["render_s"], t["attempts"]) for n, t in tasks.items()})
    print("workers", [(w["id"], w["status"], w["end_reason"]) for w in own])
    assert s.get("status") == "done", s
    assert (slow["render_s"] or 0) > 150, f"the slow view took {slow['render_s']} s; the test needs > 150 s"
    assert slow["attempts"] == 1, f"the slow view was rendered {slow['attempts']} times: its machine was ended mid-render"
    assert len(own) == 1 and not any((w["end_reason"] or "") == "reaper:idle" for w in own), own
    print("C passed")


def test_views_keep_persistent_data():
    print("== D: from the second view on one machine, only the camera changes (persistent data kept)")
    b = one_machine()
    drain_warm_pool(b)
    cams = [f"Cam_{i}" for i in range(5)]
    r = b.submit(str(SCENES / "views_bench.blend"), cameras=cams, quality="final", samples=1, title="views-bench",
                 wait_s=120)
    job = r["job_id"]
    s = wait_job(b, job, timeout=900)
    assert s.get("status") == "done", s
    tasks = sorted(b.cp.get_job(job)["tasks"], key=lambda t: t["started_at"] or 0)
    changed = []
    for t in tasks:  # the render server logs what each view changed: "[rb] view <task>: changed a, b"
        log = Path(tempfile.mkdtemp()) / "log.txt"
        b.storage.get_file(f"jobs/{job}/logs/{t['id']}.txt", log)
        m = re.search(rf"\[rb\] view {re.escape(t['id'])}: changed (.*)", log.read_text(encoding="utf-8", errors="replace"))
        changed.append(m.group(1).strip() if m else None)
        print(f"   {t['name']}  render {t['render_s']:6.2f}s  changed: {changed[-1]}")
    later = [t["render_s"] for t in tasks[1:]]
    print(f"   first view {tasks[0]['render_s']:.2f}s, later views mean {sum(later) / len(later):.2f}s")
    assert all(c == "Scene.camera" for c in changed[1:]), f"views after the first changed more than the camera: {changed}"
    print("D passed")


if __name__ == "__main__":
    only = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), None)
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    if "--only-b" in sys.argv:
        only = "b"
    run = set((only or "a,b,c,d").lower().split(","))
    if "a" in run:
        test_concurrent_sessions()
    if "b" in run:
        test_preemption()
    if "c" in run:
        test_long_view_after_another()
    if "d" in run:
        test_views_keep_persistent_data()
    print("ALL PASSED")
