#!/usr/bin/env python3
"""Render Broker worker agent. Runs on every rented GPU machine. Python stdlib only.

Life of a machine:
  register with the control plane (pool token -> worker token)
  loop: lease one view -> download scene (cached by hash) -> render in a warm Blender -> upload while
        the next view renders -> report
  nothing to do for `linger_s` seconds -> say bye -> destroy itself.

Kill switches implemented here (the control plane has its own, independent ones):
  * idle longer than linger_s           -> bye + self-destroy
  * hard TTL from the control plane      -> self-destroy, even mid-render
  * control plane unreachable for 180 s  -> self-destroy (orphan protection)
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CP_URL = os.environ.get("CP_URL", "").rstrip("/")
POOL_TOKEN = os.environ.get("POOL_TOKEN", "")
PROVIDER = os.environ.get("PROVIDER", "local")
HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER_BIN = os.environ.get("BLENDER_BIN") or shutil.which("blender") or "/opt/blender/blender"
WORK_DIR = os.environ.get("WORK_DIR") or os.path.join(tempfile.gettempdir(), "rb-work")
RENDER_SERVER = os.environ.get("RENDER_SERVER_PY") or os.path.join(HERE, "render_server.py")
FORCE_CPU = os.environ.get("RB_FORCE_CPU") == "1"
NO_DESTROY = os.environ.get("RB_NO_DESTROY") == "1"
CP_LOST_S = int(os.environ.get("RB_CP_LOST_S", "180"))
OOM_RE = re.compile(r"out of (gpu )?memory|CUDA_ERROR_OUT_OF_MEMORY|OPTIX_ERROR_.*ALLOC|cuMemAlloc", re.I)
# One "failed to load." is only a warning (Blender tries again); these two mean it goes on without the file.
LOST_RE = re.compile(r"Failed to load \d+ image file|Image file .+ does not exist", re.I)
SAMPLE_RE = re.compile(r"Sample (\d+)/(\d+)")
TILE_RE = re.compile(r"Rendered (\d+)/(\d+) Tiles")


def log(*a):
    print(time.strftime("%H:%M:%S"), "[agent]", *a, flush=True)


# Cloudflare's bot protection answers 403 to the default "Python-urllib" user agent.
_opener = urllib.request.build_opener()
_opener.addheaders = [("User-Agent", "render-broker-agent/1.0")]
urllib.request.install_opener(_opener)


class Shutdown(Exception):
    pass


class FilesMissing(RuntimeError):
    """The scene cannot be rendered as it should look on this machine. Such a picture must never count as done
    (23 Dec 2026: a plant came back pink, a wall without its relief, both counted as finished)."""


# ------------------------------------------------------------------ HTTP


class CP:
    def __init__(self):
        self.token = ""
        self.last_ok = time.time()

    def call(self, path: str, payload: dict | None = None, token: str | None = None, timeout: int = 30) -> dict:
        data = json.dumps(payload or {}).encode()
        req = urllib.request.Request(CP_URL + path, data=data, method="POST")
        req.add_header("content-type", "application/json")
        req.add_header("authorization", "Bearer " + (token or self.token))
        last = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    self.last_ok = time.time()
                    return json.loads(r.read() or b"{}")
            except urllib.error.HTTPError as e:
                self.last_ok = time.time()  # the control plane answered
                body = e.read().decode(errors="replace")[:500]
                if e.code in (401, 410):
                    raise Shutdown(f"control plane says {e.code}: {body}")
                if e.code in (400, 404, 409, 412):
                    raise RuntimeError(f"{path} -> {e.code}: {body}")
                last = e
            except Exception as e:  # network
                last = e
            time.sleep(min(10, 1.5 * (attempt + 1)))
        raise RuntimeError(f"{path} failed: {last}")


def http_download(url: str, dest: str, expect_sha: str | None = None) -> int:
    tmp = dest + ".part"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last = None
    for attempt in range(4):
        try:
            h = hashlib.sha256()
            n = 0
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
            if expect_sha and h.hexdigest() != expect_sha:
                raise RuntimeError(f"sha mismatch for {dest}")
            os.replace(tmp, dest)
            return n
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed {dest}: {last}")


def http_upload(url: str, path: str, content_type: str) -> int:
    size = os.path.getsize(path)
    last = None
    for attempt in range(4):
        try:
            with open(path, "rb") as f:
                req = urllib.request.Request(url, data=f, method="PUT")
                req.add_header("content-length", str(size))
                req.add_header("content-type", content_type)
                with urllib.request.urlopen(req, timeout=300) as r:
                    r.read()
            return size
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"upload failed {path}: {last}")


def http_put_text(url: str, text: str):
    try:
        req = urllib.request.Request(url, data=text.encode(errors="replace"), method="PUT")
        req.add_header("content-type", "text/plain")
        urllib.request.urlopen(req, timeout=60).read()
    except Exception as e:
        log("log upload failed:", e)


# ------------------------------------------------------------------ GPU


def gpu_info() -> tuple[str, int]:
    if FORCE_CPU or not shutil.which("nvidia-smi"):
        return ("CPU", int(os.environ.get("RB_FAKE_VRAM_MB", "65536")))
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], text=True, timeout=20
        )
        name, mem = out.strip().splitlines()[0].rsplit(",", 1)
        return (name.strip(), int(float(mem)))
    except Exception as e:
        log("nvidia-smi failed:", e)
        return ("unknown", 0)


def optix_loadable() -> bool:
    """Can this machine load the driver's OptiX library? Without it Blender renders with CUDA (~0.67x)."""
    if FORCE_CPU:
        return False
    try:
        import ctypes

        ctypes.CDLL("libnvoptix.so.1")
        return True
    except OSError:
        return False


def host_memory() -> tuple[int, int] | None:
    """(peak MB, limit MB) of this container from cgroup v2 or v1; limit 0 when unlimited. None when unreadable."""
    def rd(*paths):
        for p in paths:
            try:
                v = open(p).read().strip()
                return 0 if v == "max" else int(v)
            except Exception:
                continue
        return None
    peak = rd("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes")
    lim = rd("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if peak is None:
        return None
    lim = 0 if (lim is None or lim > 1 << 50) else lim
    return peak // 2**20, lim // 2**20


class VramSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.enabled = not FORCE_CPU and bool(shutil.which("nvidia-smi"))

    def reset(self):
        self.peak = 0

    def run(self):
        while self.enabled:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=10
                )
                self.peak = max(self.peak, int(float(out.strip().splitlines()[0])))
            except Exception:
                pass
            time.sleep(2)


# ------------------------------------------------------------------ Blender process


class BlenderServer:
    """A Blender process with one scene loaded; renders many views without reloading (persistent data)."""

    def __init__(self, blend_path: str, scene_tag: str):
        self.scene_tag = scene_tag        # which .blend with which files (the control plane's name for it)
        self.lost = ""                    # Blender's own words about a file it could not load; stays for this process,
        self.lines = collections.deque(maxlen=400)    # because Blender goes on without the file for all later pictures
        self.msgs: "queue.Queue[dict]" = queue.Queue()
        self.progress = 0.0
        self.oom = False
        device = "CPU" if FORCE_CPU else os.environ.get("RB_DEVICE", "AUTO")
        cmd = [BLENDER_BIN, "-b", blend_path, "--python", RENDER_SERVER, "--", "--device", device]
        log("starting blender:", " ".join(cmd))
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        threading.Thread(target=self._reader, daemon=True).start()
        ready = self.wait_msg(lambda m: m.get("event") == "ready", timeout=900)
        if not ready:
            raise RuntimeError("blender did not become ready:\n" + self.tail())
        self.missing = ready.get("missing") or []
        self.devices = ready.get("devices")
        self.backend = str(ready.get("backend") or "").lower()
        log("blender ready, backend:", self.backend, "devices:", self.devices)

    def _reader(self):
        for line in self.proc.stdout:  # type: ignore[union-attr]
            line = line.rstrip("\n")
            if line.startswith("@@RB@@ "):
                try:
                    self.msgs.put(json.loads(line[7:]))
                except Exception:
                    pass
                continue
            self.lines.append(line)
            if OOM_RE.search(line):
                self.oom = True
            if LOST_RE.search(line):
                self.lost = line.strip()[:300]
            m = SAMPLE_RE.search(line)
            t = TILE_RE.search(line)
            if m and int(m.group(2)):
                frac = int(m.group(1)) / int(m.group(2))
                if t and int(t.group(2)):
                    frac = (int(t.group(1)) + frac) / int(t.group(2))
                self.progress = min(1.0, frac)
        self.msgs.put({"event": "exit", "code": self.proc.wait()})

    def wait_msg(self, pred, timeout: float) -> dict | None:
        end = time.time() + timeout
        while time.time() < end:
            try:
                m = self.msgs.get(timeout=1)
            except queue.Empty:
                continue
            if m.get("event") == "exit":
                return None
            if pred(m):
                return m
        return None

    def alive(self) -> bool:
        return self.proc.poll() is None

    def tail(self, n: int = 120) -> str:
        return "\n".join(list(self.lines)[-n:])

    def render(self, task_id: str, params: dict, out_base: str, timeout: float) -> dict:
        self.progress = 0.0
        self.oom = False
        self.proc.stdin.write(json.dumps({"cmd": "render", "id": task_id, "params": params, "out": out_base}) + "\n")  # type: ignore[union-attr]
        self.proc.stdin.flush()  # type: ignore[union-attr]
        res = self.wait_msg(lambda m: m.get("id") == task_id, timeout=timeout)
        if res is None:
            rc = self.proc.poll()
            mem = host_memory()
            if rc is None:
                why = f"blender timed out after {int(timeout)} s"
            elif rc in (-9, 137):
                why = "blender was killed (SIGKILL): most likely the container's RAM limit"
            else:
                why = f"blender exited with code {rc}"
            if mem:
                why += f" [host RAM peak {mem[0]/1024:.1f} of {mem[1]/1024:.1f} GB]" if mem[1] else f" [host RAM peak {mem[0]/1024:.1f} GB]"
            tail = " | ".join(l.strip() for l in self.tail(6).splitlines() if l.strip())[-300:]
            return {"ok": False, "error": why + (f" · last output: {tail}" if tail else ""), "oom": self.oom,
                    "host_oom": rc in (-9, 137)}
        res["oom"] = bool(res.get("oom")) or self.oom
        return res

    def kill(self):
        try:
            self.proc.kill()
        except Exception:
            pass


# ------------------------------------------------------------------ agent


class Agent:
    def __init__(self):
        self.cp = CP()
        self.gpu_name, self.vram_mb = gpu_info()
        self.sampler = VramSampler()
        self.blender: BlenderServer | None = None
        self.current_task: str | None = None
        self.stop = threading.Event()
        self.cancel_current = threading.Event()
        self.uploads = ThreadPoolExecutor(max_workers=2)
        self.pending: list = []
        self.cfg: dict = {}
        self.refused = 0                  # pictures this machine could not render because files were missing
        self.on_disk: dict[str, str] = {}  # file -> checksum of what we have put there
        self.blend_dir = os.path.join(WORK_DIR, "blend")
        os.makedirs(self.blend_dir, exist_ok=True)

    # ---- lifecycle

    def instance_id(self) -> str | None:
        return {
            "vast": os.environ.get("CONTAINER_ID"),
            "runpod": os.environ.get("RUNPOD_POD_ID"),
            "salad": os.environ.get("SALAD_MACHINE_ID"),
            "local": os.environ.get("RB_LOCAL_INSTANCE_ID"),
        }.get(PROVIDER)

    def blender_series(self) -> str | None:
        v = os.environ.get("BLENDER_VERSION")
        if not v:
            try:
                out = subprocess.check_output([BLENDER_BIN, "--version"], text=True, timeout=120)
                v = re.search(r"Blender (\d+\.\d+)", out).group(1)  # type: ignore[union-attr]
            except Exception:
                return None
        return ".".join(v.split(".")[:2])

    def register(self):
        series = self.blender_series()
        boot_s = None
        if os.environ.get("RB_BOOT_T0"):  # set by bootstrap.py at container start: the provider bills from then
            boot_s = round(max(0.0, min(3600.0, time.time() - float(os.environ["RB_BOOT_T0"]))), 1)
        r = self.cp.call(
            "/v1/w/register",
            {"instance_id": self.instance_id(), "gpu_detected": self.gpu_name, "vram_mb": self.vram_mb,
             "blender_series": series, "boot_s": boot_s, "optix": optix_loadable(),
             "ram_mb": (host_memory() or (0, 0))[1],
             "optix_diag": os.environ.get("RB_OPTIX_DIAG", "")[:300]},
            token=POOL_TOKEN,
        )
        if r.get("reject"):
            raise Shutdown("rejected: " + str(r.get("reason")))
        self.cp.token = r["worker_token"]
        self.cfg = r
        log(f"registered {r['worker_id']} gpu={self.gpu_name} vram={self.vram_mb}MB blender={series} linger={r['linger_s']}s")

    def watchdog(self):
        while not self.stop.is_set():
            t = time.time()
            if self.cfg and t > self.cfg["ttl_at"]:
                log("hard TTL reached -> stopping")
                self.hard_stop("ttl")
            if t - self.cp.last_ok > CP_LOST_S:
                log("control plane unreachable -> stopping")
                self.hard_stop("cp_lost")
            time.sleep(5)

    def heartbeat_loop(self):
        while not self.stop.is_set():
            time.sleep(self.cfg.get("heartbeat_s", 15))
            try:
                tid = self.current_task
                prog = self.blender.progress if (self.blender and tid) else None
                r = self.cp.call(
                    "/v1/w/heartbeat", {"task_id": tid, "progress": prog, "peak_vram_mb": self.sampler.peak}, timeout=20
                )
                if r.get("cancel") and tid and tid == self.current_task:
                    log("task cancelled by control plane:", tid)
                    self.cancel_current.set()
                    if self.blender:
                        self.blender.kill()
                if r.get("shutdown"):
                    self.hard_stop("shutdown")
            except Shutdown as e:
                log("heartbeat:", e)
                self.hard_stop("ended")
            except Exception as e:
                log("heartbeat error:", e)

    def hard_stop(self, reason: str):
        if self.stop.is_set():
            return
        self.stop.set()
        if self.blender:
            self.blender.kill()
        self.finish(reason)
        os._exit(0)

    def finish(self, reason: str):
        log("finishing:", reason)
        try:
            self.cp.call("/v1/w/bye", {"reason": reason}, timeout=20)
        except Exception as e:
            log("bye failed:", e)
        self_destroy()

    # ---- scene cache

    def ensure_scene(self, task: dict) -> str:
        """The scene and every file it needs, complete. The files are looked at for every new scene, and the .blend gets its
        name only when all of them are here: with the .blend there and one failed file, a machine used to render on without it."""
        sc = task["scene"]
        path = os.path.join(self.blend_dir, sc["sha"] + ".blend")
        t0, todo = time.time(), []
        for a in task.get("assets") or []:
            dest = os.path.join(self.blend_dir, a["rel"])
            # the same name may stand for new content: a changed texture keeps its name in the .blend
            known = self.on_disk.get(dest) == (a.get("sha") or a["key"])
            if not (known and os.path.exists(dest) and os.path.getsize(dest) == int(a.get("size") or os.path.getsize(dest))):
                todo.append((a, dest))

        def get(item) -> int:
            a, dest = item
            n = http_download(a["url"], dest, a.get("sha"))
            if a.get("size") and n != int(a["size"]):
                raise FilesMissing(f"{a['rel']}: {n} of {a['size']} bytes")
            self.on_disk[dest] = a.get("sha") or a["key"]
            return n

        try:
            with ThreadPoolExecutor(max_workers=8) as ex:
                blend = None
                if not os.path.exists(path):
                    if not sc.get("url"):
                        raise RuntimeError("scene not cached and no URL given")
                    blend = ex.submit(http_download, sc["url"], path + ".new", sc["sha"])
                total = sum(ex.map(get, todo))
                if blend:
                    total += blend.result()
                    os.replace(path + ".new", path)
        except FilesMissing:
            raise
        except Exception as e:
            raise FilesMissing(f"scene files could not be loaded: {e}") from e
        if total:
            log(f"downloaded scene + {len(todo)} assets, {total/1e6:.1f} MB in {time.time()-t0:.1f}s")
        return path

    def ensure_blender(self, path: str, tag: str):
        if self.blender and self.blender.alive() and self.blender.scene_tag == tag:
            return
        if self.blender:
            self.blender.kill()
        self.blender = BlenderServer(path, tag)

    def check_files(self, task: dict):
        """No picture without all its files, unless the job was submitted with files missing on purpose."""
        b = self.blender
        if not b or task["params"].get("allow_missing"):
            return
        missing = [m for m in b.missing if m.replace("\\", "/").startswith("//assets/")]     # what the job has sent
        if missing or b.lost:
            what = b.lost or f"{len(missing)} file(s) missing: {', '.join(missing[:3])}"
            b.kill()
            b.scene_tag = ""              # the next picture starts a new Blender, which loads every file again
            raise FilesMissing(what)

    # ---- one task

    def run_task(self, task: dict):
        tid = task["task_id"]
        self.current_task = tid
        self.cancel_current.clear()
        self.sampler.reset()
        log(f"task {tid} '{task['name']}' params={json.dumps(task['params'])[:300]}")
        out_dir = os.path.join(WORK_DIR, "out")
        os.makedirs(out_dir, exist_ok=True)
        try:
            path = self.ensure_scene(task)
            self.ensure_blender(path, task["scene"].get("tag") or task["scene"]["sha"])
            assert self.blender
            self.check_files(task)
            budget = max(600.0, self.cfg["ttl_at"] - time.time())
            res = self.blender.render(tid, task["params"], os.path.join(out_dir, tid), timeout=budget)
            if res.get("ok"):
                self.check_files(task)    # files that could not be read show up only while rendering
                self.refused = 0
        except Shutdown:
            raise
        except FilesMissing as e:
            self.refused += 1
            res = {"ok": False, "error": f"refused, {e}"}
            log(res["error"])
        except Exception as e:
            res = {"ok": False, "error": f"{type(e).__name__}: {e}", "oom": bool(self.blender and self.blender.oom)}
            traceback.print_exc()
        log_text = self.blender.tail(400) if self.blender else ""
        peak = self.sampler.peak or None
        if self.cancel_current.is_set():
            self._report_fail(tid, "cancelled", False, log_text, task)
        elif not res.get("ok"):
            if self.blender and not self.blender.alive():
                self.blender = None
            reason = "out of GPU memory" if res.get("oom") else str(res.get("error", "render failed"))
            log("render failed:", reason)
            self._report_fail(tid, reason, bool(res.get("oom")), log_text, task)
        else:
            fut = self.uploads.submit(self._upload_and_complete, task, res, peak, log_text)
            self.pending.append(fut)
        self.current_task = None
        if self.refused >= 2:             # not the scene's fault twice in a row on a good machine: this one goes
            for f in self.pending:
                f.result()
            self.hard_stop("bad_files")

    def _upload_and_complete(self, task: dict, res: dict, peak, log_text: str):
        try:
            ctype = {"jpg": "image/jpeg", "png": "image/png", "exr": "image/x-exr", "webp": "image/webp"}.get(
                res["file"].rsplit(".", 1)[-1].lower(), "application/octet-stream"
            )
            n = http_upload(task["output"]["url"], res["file"], ctype)
            http_put_text(task["log"]["url"], log_text)
            self.cp.call(
                "/v1/w/complete",
                {
                    "task_id": task["task_id"],
                    "render_s": res.get("render_s"),
                    "peak_vram_mb": peak,
                    "output_key": task["output"]["key"],
                    "output_bytes": n,
                    "scene_sha": task["scene"].get("tag") or task["scene"]["sha"],
                    "backend": str(res.get("backend") or "").lower() or None,
                    "denoiser": res.get("denoiser"),
                },
            )
            log(f"done {task['task_id']} in {res.get('render_s', 0):.1f}s, {n/1e6:.1f} MB, peak VRAM {peak} MB")
            try:
                os.remove(res["file"])
            except OSError:
                pass
        except Exception as e:
            log("upload/complete failed:", e)
            self._report_fail(task["task_id"], f"upload failed: {e}", False, log_text, task)

    def _report_fail(self, tid: str, reason: str, oom: bool, log_text: str, task: dict):
        if task.get("log", {}).get("url"):
            http_put_text(task["log"]["url"], log_text)
        try:
            self.cp.call("/v1/w/fail", {"task_id": tid, "reason": reason[:1500], "oom": oom, "log_tail": log_text[-4000:]})
        except Exception as e:
            log("fail report failed:", e)

    # ---- main loop

    def run(self):
        self.register()
        self.sampler.start()
        threading.Thread(target=self.watchdog, daemon=True).start()
        threading.Thread(target=self.heartbeat_loop, daemon=True).start()
        idle_since = time.time()
        linger = float(self.cfg.get("linger_s", 60))
        while not self.stop.is_set():
            cached = self.blender.scene_tag if (self.blender and self.blender.alive()) else None
            r = self.cp.call("/v1/w/lease", {"cached_scene": cached})
            task = r.get("task")
            if task:
                self.run_task(task)
                idle_since = time.time()
                continue
            self.pending = [f for f in self.pending if not f.done()]
            if r.get("shutdown"):
                break
            if not self.pending and time.time() - idle_since >= linger:
                break
            time.sleep(float(r.get("retry_after_s", 5)))
        for f in self.pending:
            f.result()
        if self.blender:
            self.blender.kill()
        self.stop.set()
        self.finish("idle")


def vast_stop_self():
    """STOP this Vast machine (the control plane deletes it once it is down). A stop ends GPU billing ~26 s
    after the call; a plain DELETE kept it billed 59-227 s (measured against Vast's charges). If the stop is
    refused, delete instead: never leave the machine running."""
    url = f"https://console.vast.ai/api/v0/instances/{os.environ['CONTAINER_ID']}/"
    auth = "Bearer " + os.environ["CONTAINER_API_KEY"]
    try:
        req = urllib.request.Request(url, data=json.dumps({"state": "stopped"}).encode(), method="PUT")
        req.add_header("authorization", auth)
        req.add_header("content-type", "application/json")
        body = json.loads(urllib.request.urlopen(req, timeout=30).read() or b"{}")
        if body.get("success", True):
            return
    except Exception as e:
        log("vast self-stop failed, deleting instead:", e)
    req = urllib.request.Request(url, method="DELETE")
    req.add_header("authorization", auth)
    urllib.request.urlopen(req, timeout=30).read()


def self_destroy():
    """Provider-side destroy from inside the machine, as a backup to the control plane's destroy."""
    if NO_DESTROY:
        log("RB_NO_DESTROY=1, not destroying")
        return
    try:
        if PROVIDER == "vast" and os.environ.get("CONTAINER_API_KEY") and os.environ.get("CONTAINER_ID"):
            vast_stop_self()
            log("vast self-stop requested")
        elif PROVIDER == "runpod" and os.environ.get("RUNPOD_POD_ID") and shutil.which("runpodctl"):
            subprocess.run(["runpodctl", "remove", "pod", os.environ["RUNPOD_POD_ID"]], timeout=60)
            log("runpod self-destroy requested")
    except Exception as e:
        log("self-destroy failed:", e)


def main():
    if not CP_URL or not POOL_TOKEN:
        log("CP_URL and POOL_TOKEN are required")
        sys.exit(2)
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    agent = Agent()
    try:
        agent.run()
    except Shutdown as e:
        log("shutdown:", e)
        self_destroy()
    except Exception:
        traceback.print_exc()
        agent.finish("crash")
    finally:
        if PROVIDER == "salad":
            # Salad restarts exited containers; idle quietly until the control plane stops the group.
            while True:
                time.sleep(3600)


if __name__ == "__main__":
    main()
