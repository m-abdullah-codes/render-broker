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
PROXY = "RB_PROXY_CAM"  # the one active camera of "camera_proxy" views (see _proxy_view)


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


def _animated(idb):
    ad = getattr(idb, "animation_data", None)
    return bool(ad and (ad.action or len(ad.drivers) or len(ad.nla_tracks)))


def _static_world(ob):
    """World matrix of a camera whose placement needs no depsgraph evaluation (object parenting only; no constraints,
    animation or drivers on it, its parents or its camera data), computed from the local transforms. None otherwise,
    or when the matrix has shear (an object cannot hold it)."""
    from mathutils import Matrix
    if _animated(ob.data):
        return None
    chain, o = [], ob
    while o is not None:
        if len(o.constraints) or _animated(o) or (o.parent is not None and o.parent_type != "OBJECT"):
            return None
        chain.append(o)
        o = o.parent
    m = Matrix.Identity(4)
    for o in reversed(chain):  # root first: world = parent world @ parent inverse @ basis
        m = m @ (o.matrix_parent_inverse if o.parent is not None else Matrix.Identity(4)) @ o.matrix_basis
    loc, rot, scale = m.decompose()
    back = Matrix.LocRotScale(loc, rot, scale)
    if max(abs(back[i][j] - m[i][j]) for i in range(4) for j in range(4)) > 1e-5:
        return None
    return m


def _copy_rna(src, dst, changed, depth=0):
    """Copy a camera datablock's writable settings (and its dof / stereo / cycles structs) onto the proxy's."""
    id_props = {q.identifier for q in bpy.types.ID.bl_rna.properties}
    for prop in src.bl_rna.properties:
        k = prop.identifier
        if k == "rna_type" or (depth == 0 and k in id_props) or k in ("angle", "angle_x", "angle_y"):
            continue  # angle*: derived from lens and sensor
        if prop.type == "POINTER":
            if depth == 0 and k in ("dof", "stereo", "cycles"):
                s2, d2 = getattr(src, k, None), getattr(dst, k, None)
                if s2 is not None and d2 is not None:
                    _copy_rna(s2, d2, changed, 1)
            elif k == "focus_object":
                assign(dst, k, getattr(src, k), changed)
            continue
        if prop.type == "COLLECTION" or prop.is_readonly:
            continue
        v = getattr(src, k)
        if getattr(prop, "is_array", False):
            v = tuple(v)
            if tuple(getattr(dst, k)) != v:
                setattr(dst, k, v)
                changed.append(f"{PROXY}.{k}")
            continue
        assign(dst, k, v, changed, optional=True)


def _plain(v):
    return v.to_dict() if hasattr(v, "to_dict") else (v.to_list() if hasattr(v, "to_list") else v)


def _copy_idprops(src, dst, skip=()):
    """Mirror src's custom properties on dst (drivers read them as scene.camera["..."]), except `skip`.
    Returns the keys that changed (added, modified or removed)."""
    keys = [k for k in src.keys() if not k.startswith("_") and k != "cycles" and k not in skip]
    hit = set()
    for k in [k for k in dst.keys() if not k.startswith("_") and k != "cycles" and k not in keys]:
        del dst[k]
        hit.add(k)
    for k in keys:
        v, cur = _plain(src[k]), _plain(dst.get(k))
        if cur is None or not _same(cur, v):
            dst[k] = v
            hit.add(k)
    return hit


_PROXY_KEYS = set()  # camera property keys the last proxy view changed (main() re-runs only the drivers reading them)


def _proxy_view(scene, cam, m, changed, skip=()):
    """"camera_proxy": true keeps ONE camera active and gives it the requested camera's placement, settings and
    custom properties. Assigning scene.camera rebuilds the depsgraph relations and Cycles then re-syncs nearly the
    whole scene even with persistent data (measured: 35-75 s per view on an M1 Pro for camera-only changes;
    a synthetic test: switching cost ~70 % of a full sync, moving one camera ~15 %). Opt-in, and only for cameras
    whose world matrix is static (_static_world); everything else takes the normal path."""
    ob = bpy.data.objects.get(PROXY)
    if ob is None or ob.type != "CAMERA":
        ob = bpy.data.objects.new(PROXY, bpy.data.cameras.new(PROXY))
        ob.rotation_mode = "QUATERNION"
    if scene.collection.objects.get(PROXY) is None:
        scene.collection.objects.link(ob)
    assign(scene, "camera", ob, changed)  # the first proxy view only
    if any(abs(ob.matrix_world[i][j] - m[i][j]) > 1e-7 for i in range(4) for j in range(4)):
        ob.matrix_world = m
        changed.append(f"{PROXY}.matrix_world")
    _copy_rna(cam.data, ob.data, changed)
    keys = _copy_idprops(cam, ob, skip)
    if _copy_idprops(cam.data, ob.data, skip):
        keys.add(None)  # a camera-DATA property changed: drivers reading camera.data[...] count as "other camera data"
        ob.data.update_tag()
    if keys:
        # custom properties written from Python do not reach the evaluated copy the drivers read until the ID is
        # tagged: without this a held shot (same placement, new door state) kept the previous state (test P1 -> P1b)
        ob.update_tag(refresh={"OBJECT"})
        changed.append(f"{PROXY}.props")
    _PROXY_KEYS.clear()
    _PROXY_KEYS.update(keys)
    return ob


def noise_filter(scene, p, backend, changed):
    """The filter against noise follows the job ("denoiser": "optix" | "oidn") or else the scene, never the machine.
    Until 24 Dec 2026 it was OptiX's on machines with OptiX and Open Image Denoise on all others, whatever the scene
    said: with 24 to 48 samples films flickered, and some scenes came out 4.6 to 8.3 % brighter or darker.
    A driver on the setting (e.g. "4+0*frame") is the scene's choice as well: it is left alone."""
    c = scene.cycles
    assign(c, "denoising_use_gpu", backend != "CPU", changed, optional=True)
    if _filter_driver(scene) is None:
        wish = str(p.get("denoiser") or "").upper()
        if wish:
            assign(c, "denoiser", {"OIDN": "OPENIMAGEDENOISE"}.get(wish, wish), changed, optional=True)


def _filter_driver(scene):
    ad = scene.animation_data
    return next((fc for fc in ad.drivers if fc.data_path == "cycles.denoiser"), None) if ad else None


def used_filter(scene, backend):
    """Which filter this picture really gets, for the record: "" = none. Cycles takes Open Image Denoise when a
    scene asks for OptiX's on a machine without OptiX."""
    c = scene.cycles
    if not c.use_denoising:
        return ""
    name, fc = c.denoiser or "OPTIX", _filter_driver(scene)      # without OptiX that choice has no name and reads ""
    if fc is not None:
        try:
            number = int(eval(fc.driver.expression, {"__builtins__": {}}, {"frame": scene.frame_current}))
            name = {2: "OPTIX", 4: "OPENIMAGEDENOISE"}[number]
        except Exception:
            return "driver: " + fc.driver.expression[:60]
    return "optix" if name == "OPTIX" and backend == "OPTIX" else "oidn"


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
    m = _static_world(cam) if p.get("camera_proxy") else None
    if m is not None:  # "proxy_skip_props": camera keys NOT copied (e.g. a per-camera noise seed a patch does not need)
        cam = _proxy_view(scene, cam, m, changed, tuple(p.get("proxy_skip_props") or ()))  # panorama below -> proxy
    else:
        if p.get("camera_proxy"):
            changed.append("proxy-fallback")  # constrained / animated / bone-parented camera: switch normally
        assign(scene, "camera", cam, changed)
    r = scene.render
    assign(r, "engine", "CYCLES", changed)  # writes only for a non-Cycles scene, before any persistent data
    assign(r, "resolution_x", int(p["width"]), changed)
    assign(r, "resolution_y", int(p["height"]), changed)
    assign(r, "resolution_percentage", 100, changed)
    # optional region render: "border": [min_x, min_y, max_x, max_y] as fractions of the frame (Blender convention,
    # y up). The output keeps the full frame size (pixels outside the region are empty), so a patch can be pasted
    # straight into an earlier full render of the same view.
    b = p.get("border")
    if b:
        x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in b)
        if not (x1 > x0 and y1 > y0):
            raise RuntimeError(f"bad border {b}: need min < max within 0..1")
        assign(r, "use_border", True, changed)
        assign(r, "use_crop_to_border", False, changed)
        assign(r, "border_min_x", x0, changed)
        assign(r, "border_min_y", y0, changed)
        assign(r, "border_max_x", x1, changed)
        assign(r, "border_max_y", y1, changed)
    else:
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
        noise_filter(scene, p, backend, changed)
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


def camera_driven_ids():
    """IDs whose drivers read a property of the ACTIVE camera (variable target = the scene, path "camera[...]" or
    "camera.xxx"): per-view animation state (door open fraction, lift car height, display frame) baked on each camera.
    With persistent data a camera switch does not re-run these drivers: the render depsgraph keeps the values of the
    first view of the process, so a door stays at whatever state the machine rendered first (seen in production: a
    door flickered between machines' first views). Tagging them before each render re-runs them."""
    def reads_camera(ad):
        for fc in ad.drivers:
            for v in fc.driver.variables:
                for t in v.targets:
                    if t.id_type == "SCENE" and (t.data_path or "").startswith("camera"):
                        return True
        return False
    out = []
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.shape_keys, bpy.data.curves, bpy.data.cameras,
                 bpy.data.lights, bpy.data.materials, bpy.data.worlds, bpy.data.node_groups, bpy.data.scenes):
        for idb in coll:
            owners = [idb]
            nt = getattr(idb, "node_tree", None)  # drivers on a material/world/light node live on its embedded tree
            if nt is not None and coll is not bpy.data.node_groups:
                owners.append(nt)
            for o in owners:
                ad = getattr(o, "animation_data", None)
                if ad and reads_camera(ad):
                    out.append(o)
                    if o is not idb:
                        out.append(idb)  # re-sync the owner's shader as well
    return list({id(x): x for x in out}.values())


def camera_driver_keys(ids):
    """For each camera-driven ID: the set of camera custom-property keys its drivers read (camera["key"]), or None
    when a driver reads anything else of the camera (camera.location, camera.data[...]): those always re-run."""
    import re
    out = []
    for idb in ids:
        keys = set()
        owners = [idb]
        nt = getattr(idb, "node_tree", None)
        if nt is not None and not isinstance(idb, bpy.types.NodeTree):
            owners.append(nt)
        for o in owners:
            ad = getattr(o, "animation_data", None)
            for fc in (ad.drivers if ad else ()):
                for v in fc.driver.variables:
                    for t in v.targets:
                        dp = t.data_path or ""
                        if t.id_type != "SCENE" or not dp.startswith("camera"):
                            continue
                        mt = re.fullmatch(r"""camera\[(["'])(.+?)\1\]""", dp)
                        if mt and keys is not None:
                            keys.add(mt.group(2))
                        else:
                            keys = None
        out.append((idb, keys))
    return out


def tag_ids(ids):
    for idb in ids:  # see camera_driven_ids(): re-run the drivers that read the camera
        try:  # 'refresh' flags are accepted for objects only; a plain tag also re-runs drivers
            idb.update_tag(refresh={"TIME"}) if isinstance(idb, bpy.types.Object) else idb.update_tag()
        except (RuntimeError, TypeError):
            idb.update_tag()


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


def missing_files():
    """Pictures and clouds of the scene that are not on this machine."""
    out = []
    for img in bpy.data.images:
        if img.source not in ("FILE", "TILED") or img.packed_file or not img.users:
            continue
        path = bpy.path.abspath(img.filepath_raw)
        parts = [path.replace("<UDIM>", str(t.number)).replace("<UVTILE>", str(t.number)) for t in img.tiles] \
            if img.source == "TILED" else [path]
        if not all(os.path.exists(x) for x in parts):
            out.append(img.filepath_raw)
    out += [v.filepath for v in bpy.data.volumes
            if v.users and v.filepath and not v.packed_file and not os.path.exists(bpy.path.abspath(v.filepath))]
    return out


def main():
    fixed = fix_paths()
    backend, devices = setup_devices(arg("--device", "AUTO"))
    missing = missing_files()
    cam_driven = camera_driven_ids()
    cam_keys = camera_driver_keys(cam_driven)
    emit({"event": "ready", "backend": backend, "devices": devices, "blender": bpy.app.version_string,
          "scenes": [s.name for s in bpy.data.scenes], "paths_fixed": fixed, "missing": missing[:20],
          "camera_driven": len(cam_driven)})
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
            if cam_driven and "Scene.camera" in changed:  # a real switch (or the first proxy view): re-run all
                tag_ids(cam_driven)
                changed.append(f"drivers({len(cam_driven)})")
            elif cam_driven and f"{PROXY}.props" in changed:  # proxy view: only the drivers whose keys changed
                moved = [idb for idb, keys in cam_keys if keys is None or None in _PROXY_KEYS or keys & _PROXY_KEYS]
                tag_ids(moved)
                changed.append(f"drivers({len(moved)}/{len(cam_driven)})")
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
                      "denoiser": used_filter(scene, backend), "changed": changed})
        except Exception as e:
            traceback.print_exc()
            emit({"id": tid, "ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":  # imported by tests/blender_render_server_check.py for apply_params
    try:
        main()
    finally:
        sys.stdout.flush()
        os._exit(0)  # do not run Blender's normal background exit path (no file save, no UI)
