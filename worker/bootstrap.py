#!/usr/bin/env python3
"""Entry point on every worker machine (stdlib only).

0. Tell the control plane the container is running (the image download is over and, on Vast, GPU billing
   starts now; the control plane kills hosts that take too long to get here).
1. Fetch the agent version that matches the control plane (GET $CP_URL/v1/agent/*).
2. Make sure Blender $BLENDER_VERSION is installed: baked image -> already there; otherwise the prepared
   package from the control plane (slimmed Blender + the system libraries it needs, parallel download, gzip),
   else the official tarball from blender.org.
3. Make sure Blender's system libraries exist (apt-get only if something is still missing).
4. exec the agent.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BOOT_T0 = time.time()  # the provider bills from container start; the agent reports this so the ledger does too
CP_URL = os.environ.get("CP_URL", "").rstrip("/")
POOL_TOKEN = os.environ.get("POOL_TOKEN", "")
VERSION = os.environ.get("BLENDER_VERSION", "5.2.2")
RB_DIR = os.environ.get("RB_DIR", "/opt/rb")
BLENDER_HOME = f"/opt/blender-{VERSION}"
PKG = os.environ.get("RB_BLENDER_PKG") or f"blender-{VERSION}-linux-x64-rb1"
INSTANCE_ENV = {"vast": "CONTAINER_ID", "runpod": "RUNPOD_POD_ID"}.get(os.environ.get("PROVIDER", ""), "")
APT_LIBS = (
    "libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 libxext6 "
    "libgl1 libegl1 libglu1-mesa libwayland-client0 libwayland-cursor0 libwayland-egl1 libdbus-1-3 "
    "libfontconfig1 libfreetype6 ca-certificates"
).split()


def log(*a):
    print(time.strftime("%H:%M:%S"), "[bootstrap]", *a, flush=True)


# Cloudflare's bot protection answers 403 to the default "Python-urllib" user agent.
_opener = urllib.request.build_opener()
_opener.addheaders = [("User-Agent", "render-broker-agent/1.0")]
urllib.request.install_opener(_opener)


def fetch(url, dest, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as r, open(dest + ".part", "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(dest + ".part", dest)


def cp_call(path, payload=None, timeout=30):
    req = urllib.request.Request(CP_URL + path, data=None if payload is None else json.dumps(payload).encode(),
                                 method="GET" if payload is None else "POST")
    req.add_header("authorization", "Bearer " + POOL_TOKEN)
    if payload is not None:
        req.add_header("content-type", "application/json")
    return urllib.request.urlopen(req, timeout=timeout)


def self_destroy():
    """Never leave a paid machine running: ask the control plane, and on Vast also do it ourselves.
    Vast: STOP (GPU billing ends ~26 s later; the control plane deletes the stopped machine), and only if the
    stop is refused, DELETE (that keeps it billed for 1-4 more minutes)."""
    if os.environ.get("PROVIDER") == "vast" and os.environ.get("CONTAINER_API_KEY"):
        url = f"https://console.vast.ai/api/v0/instances/{os.environ.get('CONTAINER_ID')}/"
        auth = "Bearer " + os.environ["CONTAINER_API_KEY"]
        try:
            req = urllib.request.Request(url, data=json.dumps({"state": "stopped"}).encode(), method="PUT")
            req.add_header("authorization", auth)
            req.add_header("content-type", "application/json")
            if json.loads(urllib.request.urlopen(req, timeout=30).read() or b"{}").get("success", True):
                return
        except Exception:
            pass
        req = urllib.request.Request(url, method="DELETE")
        req.add_header("authorization", auth)
        try:
            urllib.request.urlopen(req, timeout=30).read()
        except Exception:
            pass


def stop_here(code):
    """Salad restarts containers that exit, which would boot (and bill) again: park instead; the control
    plane stops the container group."""
    if os.environ.get("PROVIDER") == "salad":
        while True:
            time.sleep(3600)
    sys.exit(code)


def report_started():
    """First thing after the container starts. Returns False if the job is already over (then we stop)."""
    try:
        with cp_call("/v1/w/started", {"instance_id": os.environ.get(INSTANCE_ENV) if INSTANCE_ENV else None}) as r:
            return not json.loads(r.read() or b"{}").get("shutdown")
    except Exception as e:
        log("started ping failed:", e)
        return True


def install_from_pkg() -> bool:
    """Prepared package from the control plane: parts downloaded in parallel, checked, unpacked with tar -xz."""
    try:
        with cp_call(f"/v1/w/pkg/{PKG}/manifest.json") as r:
            man = json.loads(r.read())
    except Exception as e:
        log(f"no prepared package {PKG} ({e}); using blender.org")
        return False
    t0 = time.time()
    parts = man["parts"]
    paths = [f"/tmp/rbpkg.{i:03d}" for i in range(len(parts))]

    def dl(i):
        last = None
        for _ in range(3):
            try:
                h = hashlib.sha256()
                with cp_call(f"/v1/w/pkg/{PKG}/{parts[i]['name']}", timeout=300) as r, open(paths[i], "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        h.update(chunk)
                        f.write(chunk)
                if h.hexdigest() != parts[i]["sha256"]:
                    raise RuntimeError("checksum mismatch")
                return
            except Exception as e:
                last = e
        raise RuntimeError(f"package part {i}: {last}")

    try:
        with ThreadPoolExecutor(max_workers=min(6, len(parts))) as ex:
            list(ex.map(dl, range(len(parts))))
        log(f"package {PKG}: {man.get('bytes', 0)/1e6:.0f} MB downloaded in {time.time()-t0:.1f}s")
        os.makedirs(BLENDER_HOME, exist_ok=True)
        p = subprocess.Popen(["tar", "-xzf", "-", "-C", BLENDER_HOME], stdin=subprocess.PIPE)
        for path in paths:
            with open(path, "rb") as f:
                shutil.copyfileobj(f, p.stdin, 1 << 20)
            os.remove(path)
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("tar failed")
    except Exception as e:
        log(f"package install failed ({e}); using blender.org")
        shutil.rmtree(BLENDER_HOME, ignore_errors=True)
        for path in paths:
            if os.path.exists(path):
                os.remove(path)
        return False
    log(f"blender ready from package in {time.time()-t0:.1f}s")
    return True


def use_bundled_libs():
    """The package carries the X11/GL libraries Blender links against (from Debian bookworm), so no apt-get."""
    d = os.path.join(BLENDER_HOME, "lib", "rb-syslibs")
    if os.path.isdir(d) and d not in os.environ.get("LD_LIBRARY_PATH", ""):
        os.environ["LD_LIBRARY_PATH"] = d + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")


def refresh_agent():
    os.makedirs(RB_DIR, exist_ok=True)
    for name in ("agent.py", "render_server.py"):
        try:
            fetch(f"{CP_URL}/v1/agent/{name}", os.path.join(RB_DIR, name), timeout=30)
        except Exception as e:
            if not os.path.exists(os.path.join(RB_DIR, name)):
                raise RuntimeError(f"cannot fetch {name} from control plane: {e}")
            log(f"using baked {name} ({e})")


def blender_ok(path):
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=120)
        return out.returncode == 0 and f"Blender {VERSION.rsplit('.', 1)[0]}" in out.stdout, out.stdout + out.stderr
    except Exception as e:
        return False, str(e)


def apt_install():
    if not shutil.which("apt-get"):
        log("no apt-get; cannot install libraries")
        return
    t0 = time.time()
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    subprocess.run(["apt-get", "update", "-qq"], env=env, check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "--no-install-recommends", *APT_LIBS], env=env, check=False)
    log(f"apt libraries installed in {time.time()-t0:.0f}s")


def ensure_blender():
    exe = os.path.join(BLENDER_HOME, "blender")
    if not os.path.exists(exe) and not os.environ.get("BLENDER_URL"):
        install_from_pkg()
    if not os.path.exists(exe):
        series = ".".join(VERSION.split(".")[:2])
        url = os.environ.get("BLENDER_URL") or (
            f"https://download.blender.org/release/Blender{series}/blender-{VERSION}-linux-x64.tar.xz"
        )
        t0 = time.time()
        tmp = "/tmp/blender.tar.xz"
        log("downloading", url)
        fetch(url, tmp, timeout=600)
        log(f"downloaded in {time.time()-t0:.0f}s, extracting")
        os.makedirs(BLENDER_HOME, exist_ok=True)
        if shutil.which("tar") and shutil.which("xz"):
            subprocess.run(["tar", "-xJf", tmp, "-C", BLENDER_HOME, "--strip-components=1"], check=True)
        else:
            with tarfile.open(tmp, "r:xz") as tf:
                for m in tf.getmembers():
                    parts = m.name.split("/", 1)
                    if len(parts) < 2 or not parts[1]:
                        continue
                    m.name = parts[1]
                    tf.extract(m, BLENDER_HOME)
        os.remove(tmp)
        log(f"blender ready in {time.time()-t0:.0f}s")
    use_bundled_libs()
    ok, out = blender_ok(exe)
    if not ok:
        log("blender does not start, installing system libraries:", out[-400:])
        apt_install()
        ok, out = blender_ok(exe)
        if not ok:
            raise RuntimeError("blender still fails to start:\n" + out[-2000:])
    return exe


OPTIX_DIRS = ["/usr/lib/wsl/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/nvidia/lib64",
              "/usr/local/nvidia/lib", "/usr/lib/nvidia", "/usr/lib"]


def find_optix() -> tuple[str | None, str]:
    """Locate libnvoptix.so.1 (OptiX lives in the NVIDIA driver, not in Blender). Some hosts mount it
    outside the loader path (WSL-based hosts such as Salad keep driver libs under /usr/lib/wsl), in which
    case Blender reports "OptiX initialization failed 7804" and falls back to ~0.67x speed CUDA.
    Returns (directory to add to LD_LIBRARY_PATH or None, diagnostic)."""
    import ctypes

    try:
        ctypes.CDLL("libnvoptix.so.1")
        return None, "loadable"
    except OSError:
        pass
    seen = []
    roots = OPTIX_DIRS + [os.path.join("/usr/lib/wsl/drivers", d) for d in
                          (os.listdir("/usr/lib/wsl/drivers") if os.path.isdir("/usr/lib/wsl/drivers") else [])]
    for d in roots:
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            if n.startswith("libnvoptix"):
                seen.append(os.path.join(d, n))
                try:
                    ctypes.CDLL(os.path.join(d, n))
                    return d, f"found {os.path.join(d, n)}"
                except OSError as e:
                    seen.append(f"(load failed: {e})")
    wsl = "wsl host" if os.path.isdir("/usr/lib/wsl") else "not wsl"
    return None, f"not found ({wsl}; candidates: {seen[:6]})"


def main():
    if not report_started():
        log("job already over; shutting down without booting")
        self_destroy()
        stop_here(0)
    refresh_agent()
    exe = os.environ.get("BLENDER_BIN") or ensure_blender()
    env = dict(os.environ, BLENDER_BIN=exe, RENDER_SERVER_PY=os.path.join(RB_DIR, "render_server.py"),
               NVIDIA_DRIVER_CAPABILITIES=os.environ.get("NVIDIA_DRIVER_CAPABILITIES", "all"),
               RB_BOOT_T0=str(BOOT_T0))
    optix_dir, diag = find_optix()
    if optix_dir:
        env["LD_LIBRARY_PATH"] = optix_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["RB_OPTIX_DIAG"] = diag[:300]
    log(f"OptiX: {diag}")
    log(f"boot finished in {time.time()-BOOT_T0:.1f}s")
    os.execve(sys.executable, [sys.executable, "-u", os.path.join(RB_DIR, "agent.py")], env)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log("FATAL:", e)
        # Never leave a paid machine running because boot failed: ask the control plane to kill us...
        try:
            cp_call("/v1/w/boot_failed", {"instance_id": os.environ.get(INSTANCE_ENV) if INSTANCE_ENV else None,
                                          "error": str(e), "boot_s": round(time.time() - BOOT_T0, 1)}).read()
        except Exception:
            pass
        # ...and on Vast also do it ourselves with the per-instance key.
        self_destroy()
        stop_here(1)
