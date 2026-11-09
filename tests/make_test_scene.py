"""Builds a tiny apartment-like test scene with an external texture, a normal camera and a 360 camera.

blender -b --factory-startup --python tests/make_test_scene.py -- OUT_DIR
"""
import math
import os
import sys

import bpy

out_dir = sys.argv[sys.argv.index("--") + 1]
os.makedirs(os.path.join(out_dir, "textures"), exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 64
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.05
scene.render.resolution_x = 640
scene.render.resolution_y = 360

# external checker texture (so the upload/remap path is exercised)
img = bpy.data.images.new("floor_checker", 256, 256)
px = []
for y in range(256):
    for x in range(256):
        c = 0.85 if ((x // 32) + (y // 32)) % 2 else 0.25
        px += [c, c * 0.9, c * 0.8, 1.0]
img.pixels = px
tex_path = os.path.join(out_dir, "textures", "floor_checker.png")
img.filepath_raw = tex_path
img.file_format = "PNG"
img.save()

# room: floor + 3 walls + ceiling
def box(name, loc, scale, mat):
    bpy.ops.mesh.primitive_cube_add(location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = scale
    ob.data.materials.append(mat)
    return ob

floor_mat = bpy.data.materials.new("Floor")
floor_mat.use_nodes = True
nt = floor_mat.node_tree
bsdf = nt.nodes["Principled BSDF"]
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = bpy.data.images.load(tex_path)
nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
wall_mat = bpy.data.materials.new("Wall")
wall_mat.use_nodes = True
wall_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.78, 0.72, 1)

box("Floor", (0, 0, -0.05), (4, 3, 0.05), floor_mat)
box("Ceiling", (0, 0, 2.85), (4, 3, 0.05), wall_mat)
box("WallBack", (0, 3, 1.4), (4, 0.05, 1.45), wall_mat)
box("WallLeft", (-4, 0, 1.4), (0.05, 3, 1.45), wall_mat)
box("WallRight", (4, 0, 1.4), (0.05, 3, 1.45), wall_mat)
box("Sofa", (0, 2.2, 0.4), (1.2, 0.4, 0.4), wall_mat)

bpy.ops.object.light_add(type="AREA", location=(0, 0, 2.7))
bpy.context.active_object.data.energy = 600
bpy.context.active_object.data.size = 2

world = bpy.data.worlds.new("World")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.3
scene.world = world

# perspective camera
bpy.ops.object.camera_add(location=(0, -2.5, 1.5), rotation=(math.radians(80), 0, 0))
cam = bpy.context.active_object
cam.name = "Cam_Living"
scene.camera = cam

# 360 camera (equirectangular)
bpy.ops.object.camera_add(location=(0, 0, 1.5), rotation=(math.radians(90), 0, 0))
pano = bpy.context.active_object
pano.name = "Pano_Living"
pano.data.type = "PANO"
if hasattr(pano.data, "panorama_type"):
    pano.data.panorama_type = "EQUIRECTANGULAR"
else:
    pano.data.cycles.panorama_type = "EQUIRECTANGULAR"

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "test_room.blend"))
print("saved", os.path.join(out_dir, "test_room.blend"))
