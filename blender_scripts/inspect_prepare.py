"""Runs inside your LOCAL Blender (headless):

  blender -b scene.blend --factory-startup --python inspect_prepare.py -- --json out.json [--prepare OUT_DIR] [--max-texture 4096]

Inspect: cameras, render settings, external files, a VRAM estimate (texture sizes come from file
headers, so 100 x 8K textures do not have to be decoded).
Prepare: hash every external file, point the scene at //assets/<sha256><ext>, save a compressed
copy. The original .blend is never modified.
"""
import hashlib
import json
import os
import struct
import sys
import tempfile
import traceback

import bpy

BYTES_PER_TRI = 120      # geometry + BVH (OptiX), rough
BYTES_PER_INSTANCE = 300
BYTES_PER_CURVE_POINT = 64


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {"json": None, "prepare": None, "max_texture": 0}
    i = 0
    while i < len(argv):
        k = argv[i].lstrip("-").replace("-", "_")
        if k in out and i + 1 < len(argv):
            out[k] = argv[i + 1]
            i += 2
        else:
            i += 1
    out["max_texture"] = int(out["max_texture"] or 0)
    return out


def sha256_file(path, cache={}):
    if path in cache:
        return cache[path]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    cache[path] = h.hexdigest()
    return cache[path]


# ---------------------------------------------------------------- image headers (no decoding)

def image_header(path):
    """(width, height, bytes_per_pixel_in_cycles) or None."""
    try:
        with open(path, "rb") as f:
            head = f.read(64 * 1024)
    except OSError:
        return None
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        w, h, depth, ctype = struct.unpack(">IIBB", head[16:26])
        ch = {0: 1, 2: 3, 3: 3, 4: 2, 6: 4}.get(ctype, 4)
        per = 1 if ch == 1 else 4
        return w, h, per * (2 if depth == 16 else 1)
    if head[:2] == b"\xff\xd8":
        i = 2
        while i < len(head) - 9:
            if head[i] != 0xFF:
                i += 1
                continue
            marker = head[i + 1]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                h, w = struct.unpack(">HH", head[i + 5:i + 9])
                ch = head[i + 9] if i + 9 < len(head) else 3
                return w, h, 1 if ch == 1 else 4
            seg = struct.unpack(">H", head[i + 2:i + 4])[0]
            i += 2 + seg
        return None
    if head[:4] == b"\x76\x2f\x31\x01":  # OpenEXR
        idx = head.find(b"dataWindow\x00box2i\x00")
        if idx >= 0:
            p = idx + len(b"dataWindow\x00box2i\x00") + 4
            x0, y0, x1, y1 = struct.unpack("<iiii", head[p:p + 16])
            return x1 - x0 + 1, y1 - y0 + 1, 8  # usually half float RGBA
        return None
    if head[:2] == b"#?":  # Radiance HDR
        for line in head.split(b"\n")[1:40]:
            parts = line.split()
            if len(parts) == 4 and parts[0] in (b"-Y", b"+Y"):
                return int(parts[3]), int(parts[1]), 16
        return None
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        if head[12:16] == b"VP8X":
            w = 1 + int.from_bytes(head[24:27], "little")
            h = 1 + int.from_bytes(head[27:30], "little")
            return w, h, 4
        if head[12:16] == b"VP8 ":
            w, h = struct.unpack("<HH", head[26:30])
            return w & 0x3FFF, h & 0x3FFF, 4
    return None


# ---------------------------------------------------------------- inspection

def texture_limit(scene):
    if scene.render.use_simplify:
        lim = getattr(scene.cycles, "texture_limit_render", "OFF")
        if lim and lim != "OFF":
            return int(lim)
    return 0


def image_files(img):
    """List of (tile_number or None, absolute path) for an image datablock's files on disk."""
    if img.packed_file or img.source not in ("FILE", "TILED", "MOVIE", "SEQUENCE"):
        return []
    raw = bpy.path.abspath(img.filepath_raw or img.filepath, library=img.library)
    raw = os.path.normpath(raw)
    if img.source == "TILED":
        token = "<UDIM>" if "<UDIM>" in raw else ("<UVTILE>" if "<UVTILE>" in raw else None)
        if token:
            return [(t.number, raw.replace(token, str(t.number))) for t in img.tiles]
    return [(None, raw)]


def inspect(info, max_texture):
    scene = bpy.context.scene
    lim = texture_limit(scene)
    if max_texture:
        lim = min(lim, max_texture) if lim else max_texture
    warnings, missing, external = [], [], []
    tex_bytes = 0
    n_images = 0
    for img in bpy.data.images:
        if img.users == 0 or img.type not in ("IMAGE", "MULTILAYER") or img.name in ("Render Result", "Viewer Node"):
            continue
        n_images += 1
        files = image_files(img)
        sizes = []
        for tile, path in files:
            exists = os.path.exists(path)
            external.append({"kind": "image", "name": img.name, "path": path, "exists": exists,
                             "size": os.path.getsize(path) if exists else 0, "source": img.source})
            if not exists:
                missing.append(path)
                continue
            hd = image_header(path)
            if hd:
                sizes.append(hd)
        if not files and img.packed_file is not None:
            try:
                w, h = img.size
                sizes.append((w, h, 16 if img.is_float else 4))
            except Exception:
                pass
        elif files and not sizes and not missing:
            try:
                w, h = img.size
                sizes.append((w, h, 16 if img.is_float else 4))
            except Exception:
                pass
        for (w, h, bpp) in sizes:
            if lim and max(w, h) > lim:
                s = lim / max(w, h)
                w, h = int(w * s), int(h * s)
            tex_bytes += w * h * bpp
        if img.source == "SEQUENCE":
            warnings.append(f"image sequence '{img.name}' is not supported for cloud rendering (use a single frame)")

    vol_bytes = 0
    for vol in bpy.data.volumes:
        if vol.packed_file:
            continue
        path = os.path.normpath(bpy.path.abspath(vol.filepath, library=vol.library))
        exists = os.path.exists(path)
        external.append({"kind": "volume", "name": vol.name, "path": path, "exists": exists,
                         "size": os.path.getsize(path) if exists else 0})
        if exists:
            vol_bytes += int(os.path.getsize(path) * 1.5)
        else:
            missing.append(path)
        if getattr(vol, "is_sequence", False):
            warnings.append(f"volume sequence '{vol.name}' is not supported (bake a single frame)")
    for font in bpy.data.fonts:
        if font.filepath in ("<builtin>", "") or font.packed_file:
            continue
        path = os.path.normpath(bpy.path.abspath(font.filepath, library=font.library))
        exists = os.path.exists(path)
        external.append({"kind": "font", "name": font.name, "path": path, "exists": exists,
                         "size": os.path.getsize(path) if exists else 0})
        if not exists:
            missing.append(path)
    for cf in getattr(bpy.data, "cache_files", []):
        warnings.append(f"cache file '{cf.name}' ({cf.filepath}) is not uploaded; bake it into the scene")
    for clip in bpy.data.movieclips:
        if clip.users:
            warnings.append(f"movie clip '{clip.name}' is not uploaded")
    libraries = [os.path.normpath(bpy.path.abspath(l.filepath)) for l in bpy.data.libraries]
    if libraries:
        warnings.append("linked libraries found; they will be packed into the upload copy if possible")

    # geometry (evaluated, with modifiers / geometry nodes / instancing)
    tris = 0
    instances = 0
    curve_points = 0
    seen = set()
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        for inst in dg.object_instances:
            ob = inst.object
            if inst.is_instance:
                instances += 1
            data = ob.data
            if data is None:
                continue
            key = data.as_pointer()
            if key in seen:
                continue
            seen.add(key)
            if ob.type == "MESH":
                try:
                    tris += len(data.loop_triangles)
                except Exception:
                    tris += sum(max(0, len(p.vertices) - 2) for p in data.polygons)
            elif ob.type == "CURVES":
                curve_points += len(data.points)
    except Exception as e:
        warnings.append(f"geometry count failed: {e}")
    geo_bytes = tris * BYTES_PER_TRI + instances * BYTES_PER_INSTANCE + curve_points * BYTES_PER_CURVE_POINT

    r = scene.render
    c = scene.cycles
    cams = []
    for ob in scene.objects:
        if ob.type != "CAMERA":
            continue
        d = ob.data
        pano = getattr(d, "panorama_type", None) or getattr(getattr(d, "cycles", None), "panorama_type", None)
        cams.append({"name": ob.name, "type": d.type, "panorama_type": pano if d.type == "PANO" else None,
                     "lens": round(d.lens, 2), "active": scene.camera is not None and scene.camera.name == ob.name,
                     "hide_render": ob.hide_render})
    info.update({
        "blender_version": bpy.app.version_string.split(" ")[0],
        "file": bpy.data.filepath,
        "scene": scene.name,
        "scenes": [s.name for s in bpy.data.scenes],
        "engine": r.engine,
        "resolution": [r.resolution_x, r.resolution_y, r.resolution_percentage],
        "samples": c.samples,
        "adaptive": bool(c.use_adaptive_sampling),
        "adaptive_threshold": float(c.adaptive_threshold),
        "denoise": bool(c.use_denoising),
        "texture_limit": lim,
        "cameras": cams,
        "vram": {"textures_mb": round(tex_bytes / 2**20), "geometry_mb": round(geo_bytes / 2**20),
                 "volumes_mb": round(vol_bytes / 2**20), "triangles": tris, "instances": instances,
                 "images": n_images},
        "external": external,
        "missing": sorted(set(missing)),
        "libraries": libraries,
        "warnings": warnings,
    })


# ---------------------------------------------------------------- prepare

def downscale_copy(img, path, max_px, tmpdir):
    """Write a downscaled copy of an 8-bit PNG/JPEG texture; returns new path or None."""
    hd = image_header(path)
    if not hd or max(hd[0], hd[1]) <= max_px or hd[2] > 4:
        return None
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".png", ".jpg", ".jpeg"):
        return None
    try:
        tmp = bpy.data.images.load(path, check_existing=False)
        s = max_px / max(tmp.size)
        tmp.scale(max(1, int(tmp.size[0] * s)), max(1, int(tmp.size[1] * s)))
        out = os.path.join(tmpdir, sha256_file(path)[:16] + f"_{max_px}{ext}")
        tmp.filepath_raw = out
        tmp.file_format = "PNG" if ext == ".png" else "JPEG"
        tmp.save()
        bpy.data.images.remove(tmp)
        return out
    except Exception as e:
        print("downscale failed", path, e)
        return None


def prepare(info, out_dir, max_texture):
    os.makedirs(out_dir, exist_ok=True)
    assets = {}
    tmpdir = tempfile.mkdtemp(prefix="rb_tex_")
    if bpy.data.libraries:
        try:
            bpy.ops.file.pack_libraries()
        except Exception as e:
            info["warnings"].append(f"could not pack linked libraries: {e}")

    def add(src, rel):
        assets[rel] = {"rel": rel, "key": rel, "src": src, "size": os.path.getsize(src), "sha": None}
        return rel

    for img in bpy.data.images:
        if img.library or img.packed_file or img.users == 0:
            continue
        files = [(t, p) for (t, p) in image_files(img) if os.path.exists(p)]
        if not files or img.source == "SEQUENCE":
            continue
        if img.source == "TILED" and files[0][0] is not None:
            shas = [sha256_file(p) for _, p in files]
            combo = hashlib.sha256("".join(shas).encode()).hexdigest()
            raw = bpy.path.abspath(img.filepath_raw)
            base = os.path.basename(raw)
            folder = f"assets/udim_{combo}"
            for (t, p) in files:
                add(p, f"{folder}/{base.replace('<UDIM>', str(t)).replace('<UVTILE>', str(t))}")
            img.filepath_raw = f"//{folder}/{base}"
            continue
        _, path = files[0]
        src = (downscale_copy(img, path, max_texture, tmpdir) if max_texture else None) or path
        sha = sha256_file(src)
        rel = add(src, f"assets/{sha}{os.path.splitext(src)[1].lower()}")
        assets[rel]["sha"] = sha
        img.filepath_raw = "//" + rel
    for vol in bpy.data.volumes:
        if vol.library or vol.packed_file:
            continue
        path = os.path.normpath(bpy.path.abspath(vol.filepath))
        if os.path.exists(path):
            sha = sha256_file(path)
            rel = add(path, f"assets/{sha}{os.path.splitext(path)[1].lower()}")
            assets[rel]["sha"] = sha
            vol.filepath = "//" + rel
    for font in bpy.data.fonts:
        if font.library or font.packed_file or font.filepath in ("<builtin>", ""):
            continue
        path = os.path.normpath(bpy.path.abspath(font.filepath))
        if os.path.exists(path):
            sha = sha256_file(path)
            rel = add(path, f"assets/{sha}{os.path.splitext(path)[1].lower()}")
            assets[rel]["sha"] = sha
            font.filepath = "//" + rel
    # drop unused datablocks so the upload is smaller
    try:
        bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass
    out_blend = os.path.join(out_dir, "scene.blend")
    bpy.ops.wm.save_as_mainfile(filepath=out_blend, copy=True, compress=True, relative_remap=False)
    info["prepared"] = {"blend": out_blend, "assets": list(assets.values())}


def main():
    a = args()
    info = {"ok": True}
    try:
        inspect(info, a["max_texture"])
        if a["prepare"]:
            prepare(info, a["prepare"], a["max_texture"])
    except Exception as e:
        info["ok"] = False
        info["error"] = f"{type(e).__name__}: {e}"
        info["traceback"] = traceback.format_exc()
    with open(a["json"], "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)


main()
