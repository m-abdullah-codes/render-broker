"""Runs INSIDE Blender on the worker:  blender -b scene.blend --python render_server.py -- --device AUTO

Keeps the scene loaded and renders one view per JSON command read from stdin, so a machine that
renders several cameras of the same scene builds the BVH / uploads textures only once
(render.use_persistent_data). Replies are single lines prefixed with "@@RB@@ ".

Persistent data only survives if nothing between two renders throws it away. Blender runs a property's
update callback on every write, even when the value does not change, and writing scene.render.engine frees
all persistent render data (ED_render_engine_changed -> RE_FreePersistentData): the next view then rebuilt
the render depsgraph, re-synced the whole scene and rebuilt the BVH. So a view writes only the settings
that differ (apply_params returns them); the second view of a job normally changes just the camera.
"""
import json
import os
import sys
import time
import traceback

import bpy

EXT = {"JPEG": "jpg", "PNG": "png", "OPEN_EXR": "exr", "WEBP": "webp"}


def emit(obj):
    sys.stdout.write("@@RB@@ " + json.dumps(obj) + "\n")
    sys.stdout.flush()


def arg(name, default=None):
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if name in argv and argv.index(name) + 1 < len(argv):
        return argv[argv.index(name) + 1]
    return default


def setup_devices(pref):
    """Enable the best GPU backend. Returns (backend, [device names])."""
    pref = (pref or "AUTO").upper()
    if pref == "CPU":
        for s in bpy.data.scenes:
            s.cycles.device = "CPU"
        return "CPU", ["CPU"]
    prefs = bpy.context.preferences.addons["cycles"].preferences
    order = ["OPTIX", "CUDA"] if pref in ("AUTO", "OPTIX") else [pref]
    for backend in order:
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        if hasattr(prefs, "refresh_devices"):
            prefs.refresh_devices()
        else:
            prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == backend]
        if devs:
            for d in prefs.devices:
                d.use = d.type == backend
            for s in bpy.data.scenes:
                s.cycles.device = "GPU"
            return backend, [d.name for d in devs]
    for s in bpy.data.scenes:
        s.cycles.device = "CPU"
    return "CPU", ["CPU"]


def _same(current, value):
    if isinstance(value, float) and isinstance(current, (int, float)):
        return abs(current - value) <= 1e-6 * max(1.0, abs(value))  # RNA floats are 32-bit
    return current == value


def assign(obj, attr, value, changed, optional=False):
    """obj.attr = value, but only when it differs (see the module docstring: a no-op write can throw away
    the persistent data). Records "Struct.attr" in `changed` when it writes.
    optional: the setting may be missing in this Blender version or refuse the value; skip it then."""
    if optional and (obj is None or not hasattr(obj, attr)):
        return False
    try:
        if _same(getattr(obj, attr), value):
            return False
        setattr(obj, attr, value)
    except Exception:
        if optional:
            return False
        raise
    changed.append(f"{getattr(getattr(obj, 'bl_rna', None), 'identifier', type(obj).__name__)}.{attr}")
    return True


def apply_params(scene, p, backend):
    """Set the scene up for one view. Returns (file format, settings that changed)."""
    changed = []
    cam = bpy.data.objects.get(p["camera"])
    if cam is None or cam.type != "CAMERA":
        raise RuntimeError(f"camera '{p['camera']}' not found")
    if "frame" in p:  # before the camera: frame_set applies camera markers, the requested camera must win
        frame = int(p["frame"])
        if scene.frame_current != frame or scene.frame_subframe != 0.0:
            scene.frame_set(frame)
            changed.append("Scene.frame")
    assign(scene, "camera", cam, changed)
    r = scene.render
    assign(r, "engine", "CYCLES", changed)  # writes only for a non-Cycles scene, before any persistent data
    assign(r, "resolution_x", int(p["width"]), changed)
    assign(r, "resolution_y", int(p["height"]), changed)
    assign(r, "resolution_percentage", 100, changed)
    assign(r, "use_border", False, changed)
    assign(r, "use_persistent_data", True, changed)
    c = scene.cycles
    if p.get("samples"):
        assign(c, "samples", int(p["samples"]), changed)
    if p.get("adaptive_threshold") is not None:
        assign(c, "use_adaptive_sampling", True, changed)
        assign(c, "adaptive_threshold", float(p["adaptive_threshold"]), changed)
    if p.get("denoise") is not None:
        assign(c, "use_denoising", bool(p["denoise"]), changed)
        if c.use_denoising:
            # OptiX denoiser on OptiX, OIDN (on GPU where supported) elsewhere
            assign(c, "denoiser", "OPTIX" if backend == "OPTIX" else "OPENIMAGEDENOISE", changed, optional=True)
            assign(c, "denoising_use_gpu", backend != "CPU", changed, optional=True)
    assign(c, "use_auto_tile", True, changed, optional=True)
    assign(c, "tile_size", int(p.get("tile_size", 2048)), changed, optional=True)
    if p.get("texture_limit"):
        assign(r, "use_simplify", True, changed)  # a write re-tags every subsurf / particle object
        assign(c, "texture_limit_render", str(p["texture_limit"]), changed, optional=True)
    if p.get("panorama"):
        assign(cam.data, "type", "PANO", changed)
        pano = cam.data if hasattr(cam.data, "panorama_type") else getattr(cam.data, "cycles", None)
        assign(pano, "panorama_type", "EQUIRECTANGULAR", changed, optional=True)
    fmt = p.get("format", "JPEG")
    s = r.image_settings
    assign(s, "media_type", "IMAGE", changed, optional=True)  # Blender 5.x
    assign(s, "file_format", fmt, changed)
    if fmt == "JPEG":
        assign(s, "color_mode", "RGB", changed)
        assign(s, "quality", int(p.get("quality", 92)), changed)
    elif fmt == "PNG":
        assign(s, "color_mode", "RGBA" if p.get("alpha") else "RGB", changed)
        assign(s, "color_depth", str(p.get("color_depth", "8")), changed)
        assign(s, "compression", 15, changed)
    elif fmt == "OPEN_EXR":
        assign(s, "color_mode", "RGBA", changed)
        assign(s, "color_depth", "16", changed)
        assign(s, "exr_codec", "DWAA", changed, optional=True)
    elif fmt == "WEBP":
        assign(s, "color_mode", "RGB", changed)
        assign(s, "quality", int(p.get("quality", 90)), changed)
    assign(r, "use_file_extension", True, changed)
    return fmt, changed


def fix_paths():
    """Scenes prepared on Windows store '//assets\\x.png'; make every relative path portable."""
    n = 0
    for coll, attr in ((bpy.data.images, "filepath_raw"), (bpy.data.volumes, "filepath"), (bpy.data.fonts, "filepath")):
        for idb in coll:
            if getattr(idb, "library", None) or getattr(idb, "packed_file", None):
                continue
            p = getattr(idb, attr, "")
            if p.startswith("//") and "\\" in p:
                setattr(idb, attr, p.replace("\\", "/"))
                if hasattr(idb, "reload"):
                    try:
                        idb.reload()
                    except Exception:
                        pass
                n += 1
    return n


def main():
    fixed = fix_paths()
    backend, devices = setup_devices(arg("--device", "AUTO"))
    missing = []
    for img in bpy.data.images:
        if img.source == "FILE" and not img.packed_file and img.users:
            if not os.path.exists(bpy.path.abspath(img.filepath_raw)):
                missing.append(img.filepath_raw)
    emit({"event": "ready", "backend": backend, "devices": devices, "blender": bpy.app.version_string,
          "scenes": [s.name for s in bpy.data.scenes], "paths_fixed": fixed, "missing": missing[:20]})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
        except Exception:
            continue
        if cmd.get("cmd") == "quit":
            break
        if cmd.get("cmd") != "render":
            continue
        tid = cmd.get("id")
        try:
            p = cmd["params"]
            scene = bpy.data.scenes.get(p.get("scene") or "") or bpy.context.scene
            fmt, changed = apply_params(scene, p, backend)
            out = cmd["out"] + "." + EXT.get(fmt, "img")
            scene.render.filepath = cmd["out"]
            if os.path.exists(out):
                os.remove(out)
            # in the task log: from the second view on this should list only the camera
            print(f"[rb] view {tid}: changed {', '.join(changed) or 'nothing'}", flush=True)
            t0 = time.time()
            result = bpy.ops.render.render(write_still=True, scene=scene.name)
            dt = time.time() - t0
            if "FINISHED" not in result or not os.path.exists(out):
                emit({"id": tid, "ok": False, "error": f"render returned {sorted(result)}; no output file"})
            else:
                emit({"id": tid, "ok": True, "render_s": round(dt, 2), "file": out, "backend": backend,
                      "changed": changed})
        except Exception as e:
            traceback.print_exc()
            emit({"id": tid, "ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":  # imported by tests/blender_render_server_check.py for apply_params
    try:
        main()
    finally:
        sys.stdout.flush()
        os._exit(0)  # do not run Blender's normal background exit path (no file save, no UI)
