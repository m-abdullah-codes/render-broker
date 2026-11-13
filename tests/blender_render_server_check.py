"""Checks the worker's render server inside Blender (CPU, no network, ~15 s):

  blender -b --factory-startup --python-exit-code 1 --python tests/blender_render_server_check.py

* persistent data survives camera switches: every view of a scene renders in ONE Cycles session.
  Control case: writing scene.render.engine between views (what every view did before) starts a new one.
* a view writes only the settings that differ; repeating a view writes nothing
* the settings a view asks for are applied
tests/test_render_server.py runs this from pytest when Blender is installed. Exit code 0 = passed.
"""
import math
import os
import sys
import tempfile
import traceback

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = tempfile.mkdtemp(prefix="rb_rs_check_")
results = []


def check(ok, what):
    results.append((bool(ok), what))
    print(("PASS " if ok else "FAIL ") + what, flush=True)


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"  # the first view must switch it to Cycles
    scene.cycles.device = "CPU"
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, location=(0, 3, 0))
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -1))
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 5))
    for name, loc, rot in (("Cam_A", (0, -4, 0), (math.radians(90), 0, 0)),
                           ("Cam_B", (0, 0, 0), (math.radians(90), 0, 0))):
        bpy.ops.object.camera_add(location=loc, rotation=rot)
        bpy.context.active_object.name = name
    scene.camera = bpy.data.objects["Cam_A"]
    return scene


def view(cam, **kw):
    p = {"camera": cam, "width": 64, "height": 32, "samples": 2, "adaptive_threshold": 0.05, "denoise": False,
         "format": "JPEG", "quality": 80, "panorama": False}
    p.update(kw)
    return p


def main():
    scene = build_scene()
    sys.path.insert(0, os.path.join(HERE, "..", "worker"))
    import render_server  # its main loop only runs as a script

    import cycles.engine  # the Cycles add-on creates one session per render engine instance

    sessions = []
    create = cycles.engine.create

    def counting_create(engine, *a, **kw):
        sessions.append(engine.as_pointer())
        return create(engine, *a, **kw)

    cycles.engine.create = counting_create

    def render(p, name):
        fmt, changed = render_server.apply_params(scene, p, "CPU")
        scene.render.filepath = os.path.join(OUT, name)
        res = bpy.ops.render.render(write_still=True, scene=scene.name)
        ext = render_server.EXT[fmt]
        check("FINISHED" in res and os.path.exists(os.path.join(OUT, f"{name}.{ext}")), f"{name}: rendered {ext}")
        return changed

    a, b = view("Cam_A"), view("Cam_B", panorama=True)
    changed = render(a, "a1")
    check("RenderSettings.engine" in changed and scene.render.engine == "CYCLES", "first view switches to Cycles")
    check(scene.render.use_persistent_data and scene.render.resolution_x == 64 and scene.cycles.samples == 2
          and not scene.cycles.use_denoising and scene.render.image_settings.quality == 80, "settings applied")
    check(len(sessions) == 1, f"first render: one Cycles session (got {len(sessions)})")

    _, changed = render_server.apply_params(scene, a, "CPU")
    check(changed == [], f"repeating a view writes nothing (wrote {changed})")

    changed = render(b, "b1")
    check("Scene.camera" in changed and "RenderSettings.engine" not in changed, f"camera switch writes {changed}")
    check(bpy.data.objects["Cam_B"].data.type == "PANO", "panorama camera set up")
    changed = render(a, "a2")
    check(changed == ["Scene.camera"], f"switching back writes only the camera (wrote {changed})")
    check(len(sessions) == 1, f"camera switches keep the persistent data: one session (got {len(sessions)})")

    _, changed = render_server.apply_params(scene, view("Cam_A", frame=3), "CPU")
    check(changed == ["Scene.frame"] and scene.frame_current == 3, f"frame change (wrote {changed})")
    _, changed = render_server.apply_params(scene, view("Cam_A", frame=3), "CPU")
    check(changed == [], f"same frame again writes nothing (wrote {changed})")
    _, changed = render_server.apply_params(scene, view("Cam_A", texture_limit=1024), "CPU")
    check("RenderSettings.use_simplify" in changed and scene.cycles.texture_limit_render == "1024",
          f"texture limit applied (wrote {changed})")
    _, changed = render_server.apply_params(scene, view("Cam_A", texture_limit=1024), "CPU")
    check(changed == [], f"same texture limit again writes nothing (wrote {changed})")
    changed = render(view("Cam_A", texture_limit=1024, format="PNG"), "a3")
    check("ImageFormatSettings.file_format" in changed, f"format change (wrote {changed})")
    check(len(sessions) == 1, f"frame / texture limit / format changes keep the render engine (got {len(sessions)})")

    scene.render.engine = "CYCLES"  # what apply_params did on every view before
    render(b, "b2")
    check(len(sessions) == 2, "control: an engine write frees the persistent data, so the counter sees it "
          f"(got {len(sessions)} sessions)")

    try:
        render_server.apply_params(scene, view("NoSuchCamera"), "CPU")
        check(False, "unknown camera raises")
    except RuntimeError:
        check(True, "unknown camera raises")


try:
    main()
except Exception:
    traceback.print_exc()
    check(False, "no exception")
failed = [w for ok, w in results if not ok]
print(f"RENDER SERVER CHECK {'FAILED: ' + '; '.join(failed) if failed else 'PASSED'} ({len(results)} checks)", flush=True)
sys.stdout.flush()
os._exit(1 if failed else 0)
