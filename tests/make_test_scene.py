"""Builds the local test scenes in OUT_DIR:

  test_room.blend    tiny apartment-like room: an external texture, a normal camera and a 360 camera
  long_view.blend    Cam_Fast sees only sky (seconds), Cam_Slow a dense volume that renders until Cycles'
                     time limit (170 s on 4 threads): a view longer than the reaper's idle limit
  views_bench.blend  300k instances + a subdivided mesh, 5 cameras, tiny renders: a view's time is mostly
                     the fixed cost of getting the scene into Cycles (what persistent data saves)

blender -b --factory-startup --python tests/make_test_scene.py -- OUT_DIR
"""
import math
import os
import sys

import bpy
from mathutils import Vector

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


def camera(name, loc, look_at=None, rot=None):
    bpy.ops.object.camera_add(location=loc)
    cam = bpy.context.active_object
    cam.name = name
    if look_at is not None:
        cam.rotation_euler = (Vector(look_at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    else:
        cam.rotation_euler = rot
    return cam


def world(scene, color, strength=1.0):
    w = bpy.data.worlds.new("World")
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*color, 1)
    bg.inputs["Strength"].default_value = strength
    scene.world = w


def long_view():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    c = scene.cycles
    c.device = "CPU"
    c.samples = 4096
    c.use_adaptive_sampling = True  # the sky converges at once, the volume never does
    c.adaptive_threshold = 0.002
    c.time_limit = 170
    c.use_denoising = False
    c.max_bounces = 16
    c.volume_bounces = 8
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4  # leave the rest of the CPU alone
    scene.render.resolution_x, scene.render.resolution_y = 320, 180
    world(scene, (0.45, 0.6, 0.9))
    bpy.ops.mesh.primitive_cube_add(size=2)
    mat = bpy.data.materials.new("Fog")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3
    scale = nt.nodes.new("ShaderNodeMath")
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = 12
    nt.links.new(noise.outputs["Fac"], scale.inputs[0])
    nt.links.new(scale.outputs[0], vol.inputs["Density"])
    nt.links.new(vol.outputs["Volume"], nt.nodes["Material Output"].inputs["Volume"])
    bpy.context.active_object.data.materials.append(mat)
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 5))
    camera("Cam_Fast", (0, 0, 10), rot=(math.pi, 0, 0))  # looks straight up: sky only
    scene.camera = camera("Cam_Slow", (0, -4, 0), look_at=(0, 0, 0))
    path = os.path.join(out_dir, "long_view.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    print("saved", path)


def views_bench(instances=300_000, cameras=5):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    c = scene.cycles
    c.device = "CPU"
    c.samples = 1
    c.use_adaptive_sampling = False
    c.use_denoising = False
    scene.render.resolution_x, scene.render.resolution_y = 160, 90
    world(scene, (0.5, 0.55, 0.6))
    bpy.ops.mesh.primitive_plane_add(size=40)
    ground = bpy.context.active_object
    tree = bpy.data.node_groups.new("Scatter", "GeometryNodeTree")
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n = tree.nodes
    gin, gout = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    dist = n.new("GeometryNodeDistributePointsOnFaces")
    dist.inputs["Density"].default_value = instances / (40 * 40)
    pebble = n.new("GeometryNodeMeshIcoSphere")
    pebble.inputs["Radius"].default_value = 0.04
    pebble.inputs["Subdivisions"].default_value = 1
    inst = n.new("GeometryNodeInstanceOnPoints")
    rnd = n.new("FunctionNodeRandomValue")
    rnd.data_type = "FLOAT_VECTOR"
    rnd.inputs["Max"].default_value = (3.1, 3.1, 3.1)
    join = n.new("GeometryNodeJoinGeometry")
    tree.links.new(gin.outputs[0], dist.inputs["Mesh"])
    tree.links.new(dist.outputs["Points"], inst.inputs["Points"])
    tree.links.new(pebble.outputs["Mesh"], inst.inputs["Instance"])
    tree.links.new(rnd.outputs["Value"], inst.inputs["Rotation"])
    tree.links.new(inst.outputs["Instances"], join.inputs[0])
    tree.links.new(gin.outputs[0], join.inputs[0])
    tree.links.new(join.outputs[0], gout.inputs[0])
    ground.modifiers.new("Scatter", "NODES").node_group = tree
    bpy.ops.mesh.primitive_monkey_add(location=(0, 0, 1.5), size=2)
    sub = bpy.context.active_object.modifiers.new("Subdivision", "SUBSURF")
    sub.levels, sub.render_levels = 1, 5  # ~500k quads at render time
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 10))
    for i in range(cameras):
        a = 2 * math.pi * i / cameras
        cam = camera(f"Cam_{i}", (10 * math.cos(a), 10 * math.sin(a), 3), look_at=(0, 0, 1))
    scene.camera = cam
    path = os.path.join(out_dir, "views_bench.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    print("saved", path)


long_view()
views_bench()
