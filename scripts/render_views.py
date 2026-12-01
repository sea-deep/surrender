"""
Render a GLB from Front, Side, Back, and 3/4 views using headless Blender.

Run (headless): blender --background --python scripts/render_views.py -- <input.glb> <output.png>
"""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv
if "--" not in argv:
    raise SystemExit("Usage: blender -b -P scripts/render_views.py -- <input.glb> <output.png>")
glb_path, out_png = argv[argv.index("--") + 1 : argv.index("--") + 3]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb_path)

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit("No mesh in GLB")

# Compute combined bounding box & centre at origin
coords = []
for obj in meshes:
    for v in obj.bound_box:
        coords.append(obj.matrix_world @ Vector(v))
min_v = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
max_v = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
center = (min_v + max_v) * 0.5
scale = 1.6 / max((max_v - min_v).length, 1e-5)

for obj in meshes:
    obj.location = (obj.location - center) * scale
    obj.scale = obj.scale * scale
    # Ensure vertex-colour meshes without materials still render their Color attribute
    if len(obj.data.materials) == 0 and len(obj.data.color_attributes) > 0:
        mat = bpy.data.materials.new("VertexColorMat")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        attr = mat.node_tree.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = obj.data.color_attributes[0].name
        mat.node_tree.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
        obj.data.materials.append(mat)

# Lighting (even studio 3-point + world)
world = bpy.data.worlds.new("World")
bpy.context.scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.14, 0.15, 0.17, 1.0)
    bg.inputs[1].default_value = 0.9

for name, loc, energy in [
    ("Key", (2.5, -2.5, 3.0), 180.0),
    ("Fill", (-2.5, -1.5, 1.5), 90.0),
    ("Rim", (0.0, 3.0, 2.5), 110.0),
]:
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.energy = energy
    ldata.size = 2.0
    lobj = bpy.data.objects.new(name, ldata)
    lobj.location = loc
    direction = Vector((0, 0, 0)) - Vector(loc)
    lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(lobj)

cam_data = bpy.data.cameras.new("Cam")
cam_data.lens = 50
cam = bpy.data.objects.new("Cam", cam_data)
bpy.context.scene.collection.objects.link(cam)
bpy.context.scene.camera = cam

scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "BLENDER_EEVEE"
scene.render.resolution_x = 384
scene.render.resolution_y = 384
scene.render.image_settings.file_format = "PNG"

tmp_dir = Path(out_png).parent / "_tmp_views"
tmp_dir.mkdir(parents=True, exist_ok=True)
angles = [("front", 0), ("three_quarter", 45), ("side", 90), ("back", 180)]
tile_paths = []
dist = 2.4
for label, deg in angles:
    rad = math.radians(deg)
    loc = Vector((dist * math.sin(rad), -dist * math.cos(rad), 0.35))
    cam.location = loc
    cam.rotation_euler = (Vector((0, 0, 0)) - loc).to_track_quat("-Z", "Y").to_euler()
    tp = tmp_dir / f"{label}.png"
    scene.render.filepath = str(tp)
    bpy.ops.render.render(write_still=True)
    tile_paths.append(str(tp))

# Stitch 4 tiles horizontally using PIL in a tiny subprocess or write paths
print("TILES:", ",".join(tile_paths))
