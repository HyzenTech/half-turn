"""Build and render one synthetic clip for check 2, inside Blender (5.3, background mode).

Run by halfturn/synthetic.py, never by hand:
    blender.exe -b --factory-startup --python-exit-code 1 -P build_synthetic.py -- --spec <spec.json>

The spec (made by halfturn/synthetic.py) fixes everything random, so a clip rebuilds exactly.
Writes into the spec's out_dir, outside git:
    img1/000001.jpg ...      rendered frames (1920x1080)
    truth.json               exact camera (K, R, t per frame) and, per player and frame, the true
                             body facing, 17 joints in 3D and 2D, box, share in frame, share hidden
    Labels-GameState.json    the same boxes in SoccerNet GSR's format, so the pipeline reads the clip
                             like a GSR clip
Mixamo content: evaluation only, never training; the FBX files and renders never go in git.
"""
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix

argv = sys.argv[sys.argv.index("--") + 1:]
SPEC = json.load(open(argv[argv.index("--spec") + 1]))
sys.path.insert(0, SPEC["repo"])
from halfturn.synth_geometry import (H36M_JOINTS, MIXAMO_BONE, facing_deg, opencv_camera,  # noqa: E402
                                     pixel_to_ground, project)

T0 = time.time()
FPS, N, W, H = SPEC["fps"], SPEC["frames"], SPEC["width"], SPEC["height"]
OUT = SPEC["out_dir"]
os.makedirs(os.path.join(OUT, "img1"), exist_ok=True)
rng = np.random.default_rng(SPEC["seed"])


# ---------- scene ----------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = FPS
scene.frame_start, scene.frame_end = 1, N
scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = W, H, 100
for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
    try:
        scene.render.engine = engine
        break
    except TypeError:
        continue
scene.eevee.taa_render_samples = SPEC["render_samples"]
scene.view_settings.view_transform = "Standard"
scene.render.image_settings.file_format = "JPEG"
scene.render.image_settings.quality = SPEC["jpeg_quality"]

world = bpy.data.worlds.new("sky")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.55, 0.65, 0.85, 1)
bg.inputs["Strength"].default_value = 0.9

sun_data = bpy.data.lights.new("sun", "SUN")
sun_data.energy = SPEC["sun"]["strength"]
sun_data.angle = math.radians(2.0)
sun = bpy.data.objects.new("sun", sun_data)
scene.collection.objects.link(sun)
sun.rotation_euler = (math.radians(90 - SPEC["sun"]["elevation_deg"]), 0, math.radians(SPEC["sun"]["azimuth_deg"]))


def material(name, rgb, roughness=0.85):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = roughness
    return m


def mesh_object(name, verts, faces, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.update()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def grass_material():
    """Two greens in 5.25 m mowing stripes across the length."""
    m = bpy.data.materials.new("grass")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Roughness"].default_value = 0.95
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    div = nt.nodes.new("ShaderNodeMath"); div.operation = "DIVIDE"; div.inputs[1].default_value = 5.25
    flo = nt.nodes.new("ShaderNodeMath"); flo.operation = "FLOOR"
    mod = nt.nodes.new("ShaderNodeMath"); mod.operation = "FLOORED_MODULO"; mod.inputs[1].default_value = 2.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].color = (0.09, 0.30, 0.07, 1)
    ramp.color_ramp.elements[1].position = 0.5
    ramp.color_ramp.elements[1].color = (0.12, 0.37, 0.09, 1)
    nt.links.new(coord.outputs["Object"], sep.inputs[0])
    nt.links.new(sep.outputs["X"], div.inputs[0])
    nt.links.new(div.outputs[0], flo.inputs[0])
    nt.links.new(flo.outputs[0], mod.inputs[0])
    nt.links.new(mod.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    return m


def build_pitch():
    L, Wd = 105.0, 68.0
    mesh_object("ground", [(-80, -60, 0), (80, -60, 0), (80, 60, 0), (-80, 60, 0)], [(0, 1, 2, 3)], grass_material())
    white = material("lines", (0.9, 0.9, 0.9), 0.7)
    verts, faces = [], []

    def strip(a, b, w=0.12):
        a, b = np.array(a, float), np.array(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]]) * w / 2
        k = len(verts)
        for p in (a - n, b - n, b + n, a + n):
            verts.append((p[0], p[1], 0.004))
        faces.append((k, k + 1, k + 2, k + 3))

    hx, hy = L / 2, Wd / 2
    for a, b in [((-hx, -hy), (hx, -hy)), ((-hx, hy), (hx, hy)), ((-hx, -hy), (-hx, hy)), ((hx, -hy), (hx, hy)),
                 ((0, -hy), (0, hy))]:
        strip(a, b)
    for s in (-1, 1):
        for depth, half in ((16.5, 20.16), (5.5, 9.16)):
            x0, x1 = s * hx, s * (hx - depth)
            strip((x1, -half), (x1, half))
            strip((x0, -half), (x1, -half))
            strip((x0, half), (x1, half))
    seg = 72
    for i in range(seg):
        a0, a1 = 2 * math.pi * i / seg, 2 * math.pi * (i + 1) / seg
        strip((9.15 * math.cos(a0), 9.15 * math.sin(a0)), (9.15 * math.cos(a1), 9.15 * math.sin(a1)))
    mesh_object("lines", verts, faces, white)
    # advertising boards behind the far touchline and the goal lines, and a stand behind them
    boards = material("boards", (0.10, 0.18, 0.45), 0.5)
    mesh_object("boards_far", [(-62, 40, 0), (62, 40, 0), (62, 40, 1.0), (-62, 40, 1.0)], [(0, 1, 2, 3)], boards)
    for s in (-1, 1):
        mesh_object(f"boards_end{s}", [(s * 58, -38, 0), (s * 58, 38, 0), (s * 58, 38, 1.0), (s * 58, -38, 1.0)],
                    [(0, 1, 2, 3)], boards)
    stand = material("stand", (0.22, 0.22, 0.25), 0.9)
    mesh_object("stand", [(-80, 43, 0), (80, 43, 0), (80, 75, 22), (-80, 75, 22)], [(0, 1, 2, 3)], stand)


build_pitch()


# ---------- players ----------
def import_fbx(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=path)
    return [o for o in bpy.data.objects if o not in before]


def strip_prefix(armature):
    """Mixamo bones are 'mixamorig:Hips' on most characters but 'mixamorig9:Hips' on some: make them all 'mixamorig:'."""
    for b in armature.data.bones:
        if ":" in b.name and not b.name.startswith("mixamorig:"):
            b.name = "mixamorig:" + b.name.split(":", 1)[1]


ACTIONS = {}


def load_action(name):
    if name not in ACTIONS:
        objs = import_fbx(os.path.join(SPEC["mixamo_dir"], "animations", name + ".fbx"))
        arm = next(o for o in objs if o.type == "ARMATURE")
        act = arm.animation_data.action
        act.name = name
        act.use_fake_user = True
        for o in objs:
            bpy.data.objects.remove(o, do_unlink=True)
        ACTIONS[name] = act
    return ACTIONS[name]


players = []
for i, p in enumerate(SPEC["players"]):
    objs = import_fbx(os.path.join(SPEC["mixamo_dir"], "characters", p["character"] + ".fbx"))
    arm = next(o for o in objs if o.type == "ARMATURE")
    strip_prefix(arm)
    root = bpy.data.objects.new(f"player{i + 1}", None)
    scene.collection.objects.link(root)
    root.location = (p["x"], p["y"], 0.0)
    root.rotation_euler = (0, 0, math.radians(p["rotation_deg"]))
    # Some Mixamo files use another unit (Remy's skeleton is ~2.2x the others): bring any character
    # whose T-pose height is implausible to 1.78 m, and record the factor.
    top = next(b for b in arm.data.bones if b.name.endswith("HeadTop_End"))
    rest_height = float((arm.matrix_world @ top.head_local).z)
    scale = 1.0 if 1.5 <= rest_height <= 2.0 else 1.78 / rest_height
    root.scale = (scale, scale, scale)
    arm.parent = root
    arm.matrix_parent_inverse = Matrix.Identity(4)
    ad = arm.animation_data_create()
    ad.action = None
    act = load_action(p["animation"])
    track = ad.nla_tracks.new()
    st = track.strips.new(p["animation"], 1, act)
    if hasattr(st, "action_slot") and getattr(st, "action_slot", None) is None and len(getattr(act, "slots", [])):
        st.action_slot = act.slots[0]
    st.scale = FPS / 30.0
    st.extrapolation = "HOLD"
    if p["cyclic"]:
        st.repeat = math.ceil((p["offset_frames"] + N * 30.0 / FPS) / p["action_frames"]) + 1
    st.frame_start_ui = 1 - p["offset_frames"] * FPS / 30.0
    meshes = [o for o in objs if o.type == "MESH"]
    players.append({"spec": p, "arm": arm, "root": root, "meshes": meshes, "track_id": i + 1,
                    "rest_height_m": rest_height, "scale": scale})

cam_data = bpy.data.cameras.new("broadcast")
cam_data.sensor_fit = "HORIZONTAL"
cam_data.sensor_width = SPEC["camera"]["sensor_width_mm"]
cam_data.lens = SPEC["camera"]["lens_mm"]
cam_data.clip_start, cam_data.clip_end = 1.0, 400.0
cam = bpy.data.objects.new("broadcast", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
CAM_POS = np.array(SPEC["camera"]["position"], float)


def look_at(target, pan_deg=0.0, tilt_deg=0.0):
    f = target - CAM_POS
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, f)
    R = np.column_stack([right, up, -f])
    a, b = math.radians(pan_deg), math.radians(tilt_deg)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    R = Rz @ R @ Rx
    M = np.eye(4); M[:3, :3], M[:3, 3] = R, CAM_POS
    cam.matrix_world = Matrix(M.tolist())


def joints_world(arm, dg):
    ev = arm.evaluated_get(dg)
    Mw = np.array(ev.matrix_world)
    out = []
    for name in H36M_JOINTS:
        pb = ev.pose.bones.get("mixamorig:" + MIXAMO_BONE[name])
        if pb is None and name == "head":
            pb_head = ev.pose.bones["mixamorig:Head"]
            v = np.array(pb_head.tail)
        else:
            v = np.array(pb.head)
        out.append(Mw[:3, :3] @ v + Mw[:3, 3])
    return np.array(out)


def mesh_points(meshes, dg, step=3):
    pts = []
    for ob in meshes:
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        Mw = np.array(ev.matrix_world)
        pts.append(co.reshape(-1, 3)[::step] @ Mw[:3, :3].T + Mw[:3, 3])
    return np.concatenate(pts)


# where each locomoting player heads: measured from the pose at frame 1
scene.frame_set(1)
dg = bpy.context.evaluated_depsgraph_get()
for pl in players:
    p = pl["spec"]
    f0 = math.radians(float(facing_deg(joints_world(pl["arm"], dg))[0]))
    heading = f0 + (math.pi / 2 if p.get("move") == "left" else 0.0)
    v = p.get("speed_mps", 0.0) if p.get("move") else 0.0
    pl["velocity"] = np.array([math.cos(heading), math.sin(heading)]) * v

# ---------- frames ----------
shake = np.cumsum(rng.normal(0, SPEC["camera"]["shake_deg"], size=(N, 2)), axis=0)
target = None
frames_cam, per_player = [], {pl["track_id"]: [] for pl in players}
for f in range(1, N + 1):
    t = (f - 1) / FPS
    for pl in players:
        pos = np.array([pl["spec"]["x"], pl["spec"]["y"]]) + pl["velocity"] * t
        pl["root"].location = (float(pos[0]), float(pos[1]), 0.0)
    scene.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    joints = {pl["track_id"]: joints_world(pl["arm"], dg) for pl in players}
    centre = np.mean([j[0] for j in joints.values()], axis=0) * [1, 1, 0] + [0, 0, 1.0]
    target = centre if target is None else target + SPEC["camera"]["follow_lag"] * (centre - target)
    look_at(target, *shake[f - 1])
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    K, R, tvec = opencv_camera(np.array(cam.matrix_world), cam_data.lens, cam_data.sensor_width, W, H)
    frames_cam.append({"frame": f, "K": K.tolist(), "R": R.tolist(), "t": tvec.tolist(),
                       "position": CAM_POS.tolist(), "lens_mm": cam_data.lens})
    for pl in players:
        j3 = joints[pl["track_id"]]
        j2 = project(K, R, tvec, j3)
        uv = project(K, R, tvec, mesh_points(pl["meshes"], dg))
        x0, y0 = np.nanmin(uv, axis=0)
        x1, y1 = np.nanmax(uv, axis=0)
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        full = max((x1 - x0) * (y1 - y0), 1e-9)
        inside = max(cx1 - cx0, 0) * max(cy1 - cy0, 0) / full
        fac, fac_h, fac_s = facing_deg(j3)
        per_player[pl["track_id"]].append({
            "frame": f, "facing_deg": float(fac), "facing_hips_deg": float(fac_h),
            "facing_shoulders_deg": float(fac_s), "pelvis_xy": j3[0, :2].tolist(),
            "depth_m": float((R @ j3[0] + tvec)[2]),
            "joints3d": np.round(j3, 4).tolist(), "joints2d": np.round(j2, 2).tolist(),
            "bbox_full": [float(x0), float(y0), float(x1), float(y1)],
            "bbox": [float(cx0), float(cy0), float(cx1), float(cy1)], "in_frame": float(inside)})
    scene.render.filepath = os.path.join(OUT, "img1", f"{f:06d}.jpg")
    bpy.ops.render.render(write_still=True)
    if f == 1:
        print(f"SYN first frame rendered after {time.time() - T0:.0f} s", flush=True)

# share of each box covered by nearer players' boxes (an upper bound on how hidden the player is)
for f in range(N):
    rows = [(tid, per_player[tid][f]) for tid in per_player]
    for tid, r in rows:
        x0, y0, x1, y1 = r["bbox"]
        area = max((x1 - x0) * (y1 - y0), 1e-9)
        hidden = 0.0
        for tid2, r2 in rows:
            if tid2 != tid and r2["depth_m"] < r["depth_m"]:
                a0, b0, a1, b1 = r2["bbox"]
                inter = max(min(x1, a1) - max(x0, a0), 0) * max(min(y1, b1) - max(y0, b0), 0)
                hidden = max(hidden, inter / area)
        r["hidden_by_box"] = round(hidden, 4)

truth = {"clip": SPEC["name"], "fps": FPS, "frames": N, "width": W, "height": H,
         "pitch_frame": "metres; origin centre spot; x along the length; y toward the far touchline; z up; "
                        "angles in degrees counter-clockwise from +x",
         "facing_definition": "perpendicular to the hip line and to the shoulder line (left minus right, crossed "
                              "with z up), the two unit vectors averaged, in the ground plane",
         "joints": H36M_JOINTS, "camera": frames_cam, "seconds_to_build": round(time.time() - T0, 1),
         "blender": bpy.app.version_string,
         "players": [{"track_id": pl["track_id"], "character": pl["spec"]["character"],
                      "animation": pl["spec"]["animation"], "velocity_mps": pl["velocity"].tolist(),
                      "rest_height_m": round(pl["rest_height_m"], 3), "scale": round(pl["scale"], 4),
                      "frames": per_player[pl["track_id"]]} for pl in players]}
with open(os.path.join(OUT, "truth.json"), "w") as fh:
    json.dump(truth, fh)

# the same boxes in GSR's Labels-GameState.json layout
images, annotations = [], []
clip_no = int(SPEC["name"].split("-")[1])
for f in range(1, N + 1):
    image_id = f"9{clip_no:03d}{f:06d}"
    images.append({"image_id": image_id, "file_name": f"{f:06d}.jpg", "height": H, "width": W,
                   "is_labeled": True, "has_labeled_person": True, "has_labeled_pitch": False,
                   "has_labeled_camera": True})
    K, R, tvec = (np.array(frames_cam[f - 1][k]) for k in ("K", "R", "t"))
    for pl in players:
        r = per_player[pl["track_id"]][f - 1]
        x0, y0, x1, y1 = r["bbox"]
        if r["in_frame"] <= 0:
            continue
        bx, by = (x0 + x1) / 2, y1
        gx, gy = pixel_to_ground(K, R, tvec, [bx, by])
        annotations.append({
            "id": f"{image_id}{pl['track_id']:02d}", "image_id": image_id, "track_id": pl["track_id"],
            "supercategory": "object", "category_id": 1,
            "attributes": {"role": "player", "jersey": None, "team": None},
            "bbox_image": {"x": x0, "y": y0, "x_center": bx, "y_center": (y0 + y1) / 2, "w": x1 - x0, "h": y1 - y0},
            "bbox_pitch_raw": {"x_bottom_middle": float(gx), "y_bottom_middle": float(gy)}})
gsr = {"info": {"name": SPEC["name"], "version": "synthetic-1", "frame_rate": FPS, "seq_length": N,
                "im_dir": "img1", "im_ext": ".jpg", "source": "Half-Turn synthetic set (Blender + Mixamo)"},
       "images": images, "annotations": annotations,
       "categories": [{"id": 1, "name": "player", "supercategory": "person"}]}
with open(os.path.join(OUT, "Labels-GameState.json"), "w") as fh:
    json.dump(gsr, fh)
print(f"SYN done {SPEC['name']} in {time.time() - T0:.0f} s", flush=True)
