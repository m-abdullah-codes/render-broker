"""Runs your local Blender headless to inspect / prepare a scene. Results are cached by file
path + modification time, so asking twice about an unchanged file is instant."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

from . import statefile
from .config import BLENDER_SCRIPTS, Config

_LOCK = threading.Lock()
_RUNNING: dict[str, threading.Thread] = {}
_RESULTS: dict[str, dict] = {}


def _key(blend: Path, prepare: bool, max_texture: int) -> str:
    st = blend.stat()
    raw = f"{str(blend.resolve()).lower()}|{st.st_mtime_ns}|{st.st_size}|{int(prepare)}|{max_texture}"
    return hashlib.sha1(raw.encode()).hexdigest()[:20]


def _run(cfg: Config, blend: Path, out_dir: Path | None, max_texture: int, timeout: int) -> dict:
    fd, out_json = tempfile.mkstemp(suffix=".json", prefix="rb_inspect_")
    os.close(fd)
    cmd = [cfg.blender_exe, "--factory-startup", "-b", str(blend), "--python",
           str(BLENDER_SCRIPTS / "inspect_prepare.py"), "--", "--json", out_json, "--max-texture", str(max_texture)]
    if out_dir:
        cmd += ["--prepare", str(out_dir)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError:
        return {"ok": False, "error": f"Blender not found at {cfg.blender_exe!r}; set RB_BLENDER_EXE"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Blender inspection timed out after {timeout}s"}
    try:
        info = json.loads(Path(out_json).read_text(encoding="utf-8"))
    except Exception:
        info = {"ok": False, "error": "Blender produced no result", "log": (p.stdout + p.stderr)[-3000:]}
    finally:
        try:
            os.remove(out_json)
        except OSError:
            pass
    if not info.get("ok"):
        info.setdefault("log", (p.stdout + p.stderr)[-3000:])
    return info


def inspect(cfg: Config, blend_path: str, prepare: bool = False, max_texture: int = 0, wait_s: float | None = None,
            timeout: int = 3600) -> dict:
    """Returns the inspection (and prepared bundle) dict, or {"pending": True} if it is still running after wait_s."""
    blend = Path(blend_path).expanduser()
    if not blend.is_file():
        return {"ok": False, "error": f"no such file: {blend}"}
    key = _key(blend, prepare, max_texture)
    cache_dir = cfg.state_dir("inspect")
    cache_file = cache_dir / f"{key}.json"
    if key in _RESULTS:
        return _RESULTS[key]
    try:
        info = json.loads(statefile.read_text(cache_file))
    except (FileNotFoundError, ValueError):
        info = None
    if info is not None:
        if not prepare or Path(info.get("prepared", {}).get("blend", "")).exists():
            _RESULTS[key] = info
            return info

    def work():
        # A folder of its own: another session may be preparing the same scene right now, and with a shared one it
        # could upload a scene.blend that we are still writing. The stored result points to finished files only.
        out_dir = cfg.state_dir("prepared", f"{key}-{uuid.uuid4().hex[:8]}") if prepare else None
        info = _run(cfg, blend, out_dir, max_texture, timeout)
        info["cache_key"] = key
        if info.get("ok"):
            statefile.write_text(cache_file, json.dumps(info))
        elif out_dir:
            shutil.rmtree(out_dir, ignore_errors=True)
        _RESULTS[key] = info

    with _LOCK:
        t = _RUNNING.get(key)
        if t is None or not t.is_alive():
            if key in _RESULTS:
                return _RESULTS[key]
            t = threading.Thread(target=work, daemon=True)
            _RUNNING[key] = t
            t.start()
    t.join(timeout=wait_s)
    if t.is_alive():
        return {"ok": True, "pending": True, "message": "Blender is still reading the scene; call again shortly."}
    return _RESULTS.get(key, {"ok": False, "error": "inspection failed"})
