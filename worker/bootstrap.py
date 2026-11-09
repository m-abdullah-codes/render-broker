#!/usr/bin/env python3
"""Entry point on every worker machine (stdlib only).

1. Fetch the agent version that matches the control plane (GET $CP_URL/v1/agent/*).
2. Make sure Blender $BLENDER_VERSION is installed (baked image: already there; stock image: download).
3. Make sure Blender's system libraries exist (apt-get only if something is missing).
4. exec the agent.

With the baked image (worker/Dockerfile) steps 2-3 are no-ops, so paid boot time is ~2-5 s.
With a stock image (python:3.12-slim) they cost ~40-70 s of paid time once per machine.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

BOOT_T0 = time.time()  # the provider bills from container start; the agent reports this so the ledger does too
CP_URL = os.environ.get("CP_URL", "").rstrip("/")
VERSION = os.environ.get("BLENDER_VERSION", "5.2.2")
RB_DIR = os.environ.get("RB_DIR", "/opt/rb")
BLENDER_HOME = f"/opt/blender-{VERSION}"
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
        inst = {"vast": "CONTAINER_ID", "runpod": "RUNPOD_POD_ID"}.get(os.environ.get("PROVIDER", ""), "")
        try:
            import json

            req = urllib.request.Request(
                CP_URL + "/v1/w/boot_failed",
                data=json.dumps({"instance_id": os.environ.get(inst), "error": str(e),
                                 "boot_s": round(time.time() - BOOT_T0, 1)}).encode(),
                method="POST",
            )
            req.add_header("content-type", "application/json")
            req.add_header("authorization", "Bearer " + os.environ.get("POOL_TOKEN", ""))
            urllib.request.urlopen(req, timeout=30).read()
        except Exception:
            pass
        # ...and on Vast also do it ourselves with the per-instance key.
        if os.environ.get("PROVIDER") == "vast" and os.environ.get("CONTAINER_API_KEY"):
            req = urllib.request.Request(
                f"https://console.vast.ai/api/v0/instances/{os.environ.get('CONTAINER_ID')}/", method="DELETE"
            )
            req.add_header("authorization", "Bearer " + os.environ["CONTAINER_API_KEY"])
            try:
                urllib.request.urlopen(req, timeout=30).read()
            except Exception:
                pass
        sys.exit(1)
