"""Runs INSIDE Blender on the worker:  blender -b scene.blend --python render_server.py -- --device AUTO

Keeps the scene loaded and renders one view per JSON command read from stdin, so a machine that
renders several cameras of the same scene builds the BVH / uploads textures only once
(render.use_persistent_data). Replies are single lines prefixed with "@@RB@@ ".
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


def set_if(obj, attr, value):
    if hasattr(obj, attr):
        try:
            setattr(obj, attr, value)
            return True
        except Exception:
            return False
    return False


def apply_params(scene, p, backend):
    cam = bpy.data.objects.get(p["camera"])
    if cam is None or cam.type != "CAMERA":
        raise RuntimeError(f"camera '{p['camera']}' not found")
    scene.camera = cam
    if "frame" in p:
        scene.frame_set(int(p["frame"]))
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = int(p["width"])
    r.resolution_y = int(p["height"])
    r.resolution_percentage = 100
    r.use_border = False
    r.use_persistent_data = True
    c = scene.cycles
    if p.get("samples"):
        c.samples = int(p["samples"])
    if p.get("adaptive_threshold") is not None:
        c.use_adaptive_sampling = True
        c.adaptive_threshold = float(p["adaptive_threshold"])
    if p.get("denoise") is not None:
        c.use_denoising = bool(p["denoise"])
        if c.use_denoising:
            # OptiX denoiser on OptiX, OIDN (on GPU where supported) elsewhere
            if backend == "OPTIX":
                set_if(c, "denoiser", "OPTIX")
            else:
                set_if(c, "denoiser", "OPENIMAGEDENOISE")
            set_if(c, "denoising_use_gpu", backend != "CPU")
    set_if(c, "use_auto_tile", True)
    set_if(c, "tile_size", int(p.get("tile_size", 2048)))
    if p.get("texture_limit"):
        r.use_simplify = True
        set_if(c, "texture_limit_render", str(p["texture_limit"]))
    if p.get("panorama"):
        cam.data.type = "PANO"
        if not set_if(cam.data, "panorama_type", "EQUIRECTANGULAR"):
            set_if(cam.data.cycles, "panorama_type", "EQUIRECTANGULAR")
    fmt = p.get("format", "JPEG")
    s = r.image_settings
    set_if(s, "media_type", "IMAGE")  # Blender 5.x
    s.file_format = fmt
    if fmt == "JPEG":
        s.color_mode = "RGB"
        s.quality = int(p.get("quality", 92))
    elif fmt == "PNG":
        s.color_mode = "RGBA" if p.get("alpha") else "RGB"
        s.color_depth = str(p.get("color_depth", "8"))
        s.compression = 15
    elif fmt == "OPEN_EXR":
        s.color_mode = "RGBA"
        s.color_depth = "16"
        set_if(s, "exr_codec", "DWAA")
    elif fmt == "WEBP":
        s.color_mode = "RGB"
        s.quality = int(p.get("quality", 90))
    r.use_file_extension = True
    return fmt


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
            fmt = apply_params(scene, p, backend)
            out = cmd["out"] + "." + EXT.get(fmt, "img")
            scene.render.filepath = cmd["out"]
            if os.path.exists(out):
                os.remove(out)
            t0 = time.time()
            result = bpy.ops.render.render(write_still=True, scene=scene.name)
            dt = time.time() - t0
            if "FINISHED" not in result or not os.path.exists(out):
                emit({"id": tid, "ok": False, "error": f"render returned {sorted(result)}; no output file"})
            else:
                emit({"id": tid, "ok": True, "render_s": round(dt, 2), "file": out, "backend": backend})
        except Exception as e:
            traceback.print_exc()
            emit({"id": tid, "ok": False, "error": f"{type(e).__name__}: {e}"})


try:
    main()
finally:
    sys.stdout.flush()
    os._exit(0)  # do not run Blender's normal background exit path (no file save, no UI)
