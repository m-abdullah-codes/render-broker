"""Lease / reaper rules of the control plane, against a LOCAL `wrangler dev` (no Blender, a few seconds):

  cd controlplane && npx wrangler dev --local --test-scheduled --port 8787
  uv run python tests/cp_lease_check.py [http://127.0.0.1:8787]

A fake worker drives the worker API the way agent.py does: it leases the next view as soon as a render ends
and completes (or fails) the previous one from its upload thread. Checks:
  1. completing / failing a view while the next one is leased keeps the worker 'busy'
  2. finding nothing to lease while the previous view is still uploading keeps it 'busy'
  3. the reaper never ends a worker that holds a lease, even one marked idle long ago (that state is forced
     through wrangler's Local Explorer D1 API, which only exists on a local dev server)
  4. idle workers are still ended past linger_s + 90 s, and the warm pool still keeps a fresh idle one
     after its job and ends it once its linger is over
Its jobs use Blender series "0.0", so no real worker (or e2e test) leases them.
"""
from __future__ import annotations

import secrets
import sys
import time

import httpx

CP = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8787").rstrip("/")
ADMIN = {"Authorization": "Bearer local-test-admin-token"}  # controlplane/.dev.vars.example
LINGER = 30
results: list[tuple[bool, str]] = []


def check(ok, what):
    results.append((bool(ok), what))
    print(("PASS " if ok else "FAIL ") + what, flush=True)


def call(method, path, token=None, **kw):
    h = {"Authorization": f"Bearer {token}"} if token else ADMIN
    r = httpx.request(method, CP + path, headers=h, timeout=30, **kw)
    if r.status_code >= 400:
        raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text[:300]}")
    return r.json()


def sql(query, *params):
    """Runs SQL on the dev server's local D1 (Local Explorer API; params are strings, the INTEGER columns'
    affinity stores numbers as numbers)."""
    rows = call("POST", f"/cdn-cgi/local/explorer/api/d1/database/{DB}/raw",
                json={"sql": query, "params": [str(p) for p in params]})
    res = rows["result"][0]["results"]
    return [dict(zip(res["columns"], r)) for r in res["rows"]]


def new_job(n):
    jid = "cpchk" + secrets.token_hex(4)
    call("POST", "/v1/jobs", json={
        "id": jid, "scene_key": "scenes/none.blend", "scene_sha": "0" * 64, "blender_version": "0.0.1", "max_usd": 5,
        "tasks": [{"name": f"v{i}", "params": {"camera": "Cam"}} for i in range(n)]})
    pool = call("POST", "/v1/pools", json={"job_id": jid, "provider": "local", "gpu_name": "LOCAL", "price_hr": 0.1,
                                           "max_workers": 2, "ttl_s": 3600, "linger_s": LINGER})
    return jid, pool["pool_token"]


def register(pool_token):
    r = call("POST", "/v1/w/register", token=pool_token, json={
        "instance_id": "fake-" + secrets.token_hex(3), "gpu_detected": "CPU", "vram_mb": 65536, "blender_series": "0.0"})
    return r["worker_id"], r["worker_token"]


def worker(wid):
    return sql("SELECT status, idle_since, end_reason FROM workers WHERE id = ?", wid)[0]


def lease(tok):
    return (call("POST", "/v1/w/lease", token=tok, json={}).get("task") or {}).get("task_id")


def complete(tok, tid):
    call("POST", "/v1/w/complete", token=tok, json={"task_id": tid, "render_s": 1, "output_key": "x", "scene_sha": "0" * 64})


def cleanup():
    """Ends this script's jobs and fake workers (also those of an earlier, interrupted run)."""
    t = str(int(time.time()))
    sql("UPDATE tasks SET status = 'cancelled', lease_worker = NULL WHERE job_id LIKE 'cpchk%' AND status IN ('queued','leased')")
    sql("UPDATE jobs SET status = 'cancelled' WHERE id LIKE 'cpchk%' AND status = 'active'")
    sql("UPDATE workers SET status = 'dead', ended_at = ?, end_reason = 'test_cleanup' "
        "WHERE job_id LIKE 'cpchk%' AND status != 'dead'", t)
    sql("UPDATE pools SET status = 'closed' WHERE job_id LIKE 'cpchk%'")


def main():
    global DB
    DB = call("GET", "/cdn-cgi/local/explorer/api/d1/database")["result"][0]["uuid"]
    cleanup()

    # 1 + 2: the agent's overlap of "render view N+1" and "upload + complete view N"
    j1, p1 = new_job(3)
    w1, t1 = register(p1)
    a, b = lease(t1), lease(t1)
    complete(t1, a)
    check(worker(w1)["status"] == "busy", "complete while the next view is leased: worker stays busy")
    c = lease(t1)
    call("POST", "/v1/w/fail", token=t1, json={"task_id": b, "reason": "upload failed: test"})
    check(worker(w1)["status"] == "busy", "fail (upload) while the next view is leased: worker stays busy")
    b2 = lease(t1)  # the failed view, requeued
    complete(t1, c)
    check(b2 == b and worker(w1)["status"] == "busy", "complete while the requeued view is leased: busy")
    nothing = lease(t1)
    check(nothing is None and worker(w1)["status"] == "busy",
          "nothing to lease while the last view still uploads: worker stays busy")
    complete(t1, b2)
    st = worker(w1)
    check(st["status"] == "idle" and st["idle_since"], "last view completed: worker idle")
    check(call("GET", f"/v1/jobs/{j1}")["job"]["status"] == "done", "job done")

    # 3: the reaper never ends a lease holder, whatever its status says
    j2, p2 = new_job(1)
    w2, t2 = register(p2)
    d = lease(t2)
    sql("UPDATE workers SET status = 'idle', idle_since = ? WHERE id = ?", int(time.time()) - 3600, w2)
    call("POST", "/v1/reap")
    st = worker(w2)
    held = sql("SELECT status, lease_worker FROM tasks WHERE id = ?", d)[0]
    check(st["status"] != "dead" and held == {"status": "leased", "lease_worker": w2},
          f"reaper keeps a worker that holds a lease although marked idle an hour ago ({st['end_reason']})")
    complete(t2, d)
    check(worker(w2)["status"] == "idle", "its view completed: idle")

    # 4: idle machines still go; the warm pool still waits out linger_s after its job
    others = sql("SELECT COUNT(*) AS n FROM workers WHERE status = 'idle' AND id NOT IN (?, ?)", w1, w2)[0]["n"]
    sql("UPDATE workers SET idle_since = ? WHERE id = ?", int(time.time()) - (LINGER + 100), w1)
    sql("UPDATE workers SET idle_since = ? WHERE id = ?", int(time.time()), w2)
    rep = call("POST", "/v1/reap")
    check(worker(w1)["end_reason"] == "reaper:idle", "an idle worker past linger_s + 90 s is ended")
    if others == 0:
        check(worker(w2)["status"] == "idle" and rep.get("warm_pool_kept", 0) >= 1,
              "warm pool: a fresh idle worker of a finished job is kept")
    else:
        print(f"SKIP warm-pool keep check: {others} other idle workers in this local database")
    sql("UPDATE workers SET idle_since = ? WHERE id = ?", int(time.time()) - (LINGER + 5), w2)
    call("POST", "/v1/reap")
    check(worker(w2)["end_reason"] == "reaper:job_over", "warm worker past its linger is ended (job over)")


try:
    main()
except Exception as e:
    check(False, f"no exception ({type(e).__name__}: {e})")
finally:
    try:
        cleanup()
    except Exception as e:
        print("cleanup failed:", e)
failed = [w for ok, w in results if not ok]
print(f"CP LEASE CHECK {'FAILED: ' + '; '.join(failed) if failed else 'PASSED'} ({len(results)} checks)")
sys.exit(1 if failed else 0)
