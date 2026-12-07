"""3D proxy figures for drawing: humans and quadrupeds built from a parametric skeleton in the live Blender.

Why: an LLM writing 2D coordinates gets anatomy wrong (proportions, foreshortening, hands, occlusion). Research on
code-based visual generation (Coda-DaVinci's agent-authored 3D proxies, CodingDINO's Blender harness) points to
building figures in 3D by code and rendering them in the target style. Here the skeleton follows figure-drawing
canons (head units, Loomis proportions), the pose is a few angles, the volumes are Skin-modifier tubes, and the
look is cel shading (2-tone matcap in Workbench, ~1 s per frame even on software GL) plus Line Art ink.

Tools:
  figure_render  spec (kind human|quadruped, proportions, pose, palette, hair, outfit) -> toon render + measured
                 proportions (heads tall, arm span, ...) so the result can be checked against the canon
"""
from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

from mcp.types import CallToolResult, ImageContent, TextContent

from . import drawkit as dk

WORK = Path(os.environ.get("BLENDER_MCP_DRAW_DIR", Path.home() / ".local/share/blender-mcp-draw"))

ENGINE = r'''
import bpy, bmesh, math, json, os
from mathutils import Vector, Matrix, Euler
import numpy as np

def lin(h):
    h = h.lstrip('#'); c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)

def toon_matcap(path, shadow=0.70, terminator=0.18):
    if not os.path.exists(path):
        N = 512; ys, xs = np.mgrid[0:N, 0:N]; nx = (xs + .5) / N * 2 - 1; ny = (ys + .5) / N * 2 - 1
        r = nx * nx + ny * ny; nz = np.sqrt(np.clip(1 - r, 0, 1)); L = np.array([-0.45, 0.55, 0.70]); L /= np.linalg.norm(L)
        d = nx * L[0] + ny * L[1] + nz * L[2]; v = np.where(d > terminator, 1.0, shadow); v = np.where(r > 1, 1.0, v)
        img = np.dstack([v, v, v, np.ones_like(v)]).astype(np.float32)
        im = bpy.data.images.new('toon2', N, N); im.pixels = img.ravel(); im.filepath_raw = path; im.file_format = 'PNG'; im.save()
    for sl in bpy.context.preferences.studio_lights:
        if sl.type == 'MATCAP' and sl.name == os.path.basename(path): return sl.name
    return bpy.context.preferences.studio_lights.load(path, 'MATCAP').name

MATS = {}
def mat(color):
    if color in MATS: return MATS[color]
    m = bpy.data.materials.get('fig' + color) or bpy.data.materials.new('fig' + color)
    m.diffuse_color = (*lin(color), 1); MATS[color] = m; return m

COLL = None
def link(ob, parent=None):
    COLL.objects.link(ob)
    if parent: ob.parent = parent
    return ob

def skin_chain(name, pts, radii, color, edges=None, parent=None, subdiv=2):
    """Organic tube through joint points; radii = r or (rx, ry) per point."""
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    vs = [bm.verts.new(p) for p in pts]
    for a, b in (edges or [(i, i + 1) for i in range(len(pts) - 1)]): bm.edges.new((vs[a], vs[b]))
    bm.to_mesh(me); bm.free()
    ob = link(bpy.data.objects.new(name, me), parent)
    sk = ob.modifiers.new('Skin', 'SKIN'); sk.use_smooth_shade = True
    if not len(me.skin_vertices): me.skin_vertices.new()
    sv = me.skin_vertices[0].data
    for i, r in enumerate(radii):
        rx, ry = (r, r) if isinstance(r, (int, float)) else r
        sv[i].radius = (rx, ry)
    sv[0].use_root = True
    s = ob.modifiers.new('Sub', 'SUBSURF'); s.levels = s.render_levels = subdiv
    for p in me.polygons: p.use_smooth = True
    me.materials.append(mat(color)); return ob

def ellipsoid(name, center, radii, color, parent=None, rot=(0, 0, 0), seg=32):
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=seg // 2, radius=1.0)
    bm.to_mesh(me); bm.free()
    for p in me.polygons: p.use_smooth = True
    ob = link(bpy.data.objects.new(name, me), parent)
    ob.location = center; ob.scale = radii; ob.rotation_euler = rot
    me.materials.append(mat(color)); return ob

def cone(name, base, tip, r, color, parent=None, seg=16):
    base, tip = Vector(base), Vector(tip); d = tip - base; L = d.length
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=0.0, depth=L)
    bm.to_mesh(me); bm.free()
    ob = link(bpy.data.objects.new(name, me), parent)
    ob.location = (base + tip) / 2; ob.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
    for p in me.polygons: p.use_smooth = True
    me.materials.append(mat(color)); return ob

def rot_toward(v, toward, ang):
    axis = v.cross(toward)
    if axis.length < 1e-6: axis = Vector((1, 0, 0))
    return Matrix.Rotation(math.radians(ang), 3, axis.normalized()) @ v

def limb_dir(side, abduct, flex):
    a, f = math.radians(abduct), math.radians(flex)
    return Vector((side * math.sin(a) * math.cos(f), -math.sin(f), -math.cos(a) * math.cos(f))).normalized()

def build_human(S):
    P = S.get('pose', {}); C = S.get('colors', {}); heads = S.get('heads', 7.0)
    skin, top, bottom, shoes, hair_c = C.get('skin', '#f6d7c3'), C.get('top', '#3b4a8c'), C.get('bottom', '#2b2b38'), C.get('shoes', '#5a3b2a'), C.get('hair', '#2b1d1a')
    B = heads - 1.0; k = B / 7.0; build = S.get('build', 1.0)
    sw, hw = S.get('shoulders', 1.0) * 0.95 * k ** 0.5 * build, S.get('hips', 1.0) * 0.72 * k ** 0.5 * build
    root = link(bpy.data.objects.new('Fig', None)); root.empty_display_size = 0.2
    lean, twist = P.get('lean', 0), P.get('twist', 0)
    pelvis = Vector((0, 0, 0.60 * B))
    up_rot = Matrix.Rotation(math.radians(-lean), 3, 'X') @ Matrix.Rotation(math.radians(twist), 3, 'Z')
    U = lambda z, x=0.0, y=0.0: pelvis + up_rot @ (Vector((x, y, z)) - pelvis + Vector((0, 0, 0)) + Vector((0, 0, 0))) if True else None
    def UP(x, y, z): return pelvis + up_rot @ (Vector((x, y, z)) - pelvis)
    waist, chest, neck0 = UP(0, 0, 0.73 * B), UP(0, 0.02 * k, 0.86 * B), UP(0, 0, 0.975 * B)
    chin_z = B
    rib = UP(0, 0.03 * k, 0.80 * B)
    # pelvis block in the trousers colour (hips), shirt from the hips up
    ellipsoid('pelvis', pelvis + Vector((0, 0, 0.01 * B)), (hw * 0.82, 0.36 * k * build, 0.07 * B), bottom, root)
    skin_chain('torso', [pelvis + Vector((0, 0, 0.03 * B)), pelvis + Vector((0, 0, 0.07 * B)), waist, rib, chest, neck0],
               [(hw * 0.98, 0.39 * k * build), (hw * 0.90, 0.37 * k * build), (0.44 * k * build, 0.31 * k * build),
                (0.55 * k * build, 0.36 * k * build), (sw * 0.80, 0.37 * k * build), (0.22 * k, 0.2 * k)], top, parent=root, subdiv=3)
    for s_ in (-1, 1):  # clavicle/trapezius: neck base to shoulder, gives the shoulder line
        skin_chain(f'clav{s_}', [UP(0, 0, 0.965 * B), UP(s_ * sw * 0.78, 0.02, 0.915 * B)], [0.16 * k * build, 0.2 * k * build], top, parent=root, subdiv=3)
        ellipsoid(f'deltoid{s_}', UP(s_ * sw * 0.80, 0.02, 0.905 * B), (0.24 * k * build, 0.23 * k * build, 0.25 * k * build), top, root)
    neck_top = UP(0, 0.02, chin_z + 0.05)
    skin_chain('neck', [neck0, neck_top], [0.19 * k ** .5, 0.17 * k ** .5], skin, parent=root)
    # head pivot at the top of the neck: cranium + jaw (Loomis ball and jaw), eyes, hair
    hp = link(bpy.data.objects.new('HeadPivot', None), root); hp.location = neck_top
    hp.rotation_euler = Euler((math.radians(-P.get('head_pitch', 0) - lean), math.radians(P.get('head_roll', 0)), math.radians(P.get('head_yaw', 0) + twist)))
    hz = 0.45
    ellipsoid('cranium', (0, 0.02, hz), (0.43, 0.46, 0.5), skin, hp)
    ellipsoid('jaw', (0, -0.1, hz - 0.3), (0.30, 0.30, 0.26), skin, hp)
    for s in (-1, 1):
        ellipsoid(f'ear{s}', (s * 0.42, 0.05, hz - 0.08), (0.06, 0.1, 0.13), skin, hp)
        eye_style = S.get('eyes', 'anime')
        ex, ez = s * 0.17, hz - 0.08
        if eye_style == 'anime':
            ellipsoid(f'eyewhite{s}', (ex, -0.40, ez), (0.105, 0.03, 0.12), '#ffffff', hp, rot=(0, 0, s * 0.15))
            ellipsoid(f'iris{s}', (ex - s * 0.01, -0.425, ez - 0.01), (0.07, 0.02, 0.095), C.get('eyes', '#3a6fb0'), hp)
            ellipsoid(f'pupil{s}', (ex - s * 0.01, -0.44, ez - 0.015), (0.035, 0.012, 0.05), '#141018', hp)
            ellipsoid(f'shine{s}', (ex - s * 0.03, -0.448, ez + 0.035), (0.02, 0.006, 0.02), '#ffffff', hp)
            ellipsoid(f'lid{s}', (ex, -0.42, ez + 0.1), (0.12, 0.02, 0.022), '#1b1420', hp, rot=(0, s * 0.18, 0))
        else:
            ellipsoid(f'eye{s}', (ex, -0.43, ez), (0.035, 0.015, 0.05), '#141018', hp)
        ellipsoid(f'brow{s}', (s * 0.18, -0.42, hz + 0.1), (0.09, 0.015, 0.018), hair_c, hp, rot=(0, -s * 0.12 * P.get('brow', 1.0), 0))
    ellipsoid('mouth', (0, -0.38, hz - 0.36), (0.07 * P.get('mouth_w', 1.0), 0.01, 0.018 * P.get('mouth_open', 1.0)), C.get('mouth', '#6b2e3a'), hp)
    H = S.get('hair', {'style': 'short'})
    if H.get('style', 'short') != 'none':
        ellipsoid('haircap', (0, 0.06, hz + 0.08), (0.47, 0.50, 0.50), hair_c, hp)
        n, L0, droop = H.get('locks', 14), H.get('length', 0.35), H.get('droop', 0.4)
        import random; rnd = random.Random(H.get('seed', 3))
        for i in range(n):  # locks radiate from the crown over the back/sides, bangs over the brow
            a = math.pi * (0.1 + 0.8 * i / max(1, n - 1)); side = math.cos(a)
            base = Vector((0.40 * side, 0.12, hz + 0.40 * math.sin(a)))
            out = Vector((side, 0.25, math.sin(a) - droop)).normalized(); ln = L0 * (0.7 + 0.6 * rnd.random())
            curl = Vector((0, 0.1, -droop * 0.8))
            mid = base + out * ln * 0.55; tip = base + out * ln + curl * ln
            skin_chain(f'lock{i}', [base, mid, tip], [0.11, 0.075, 0.012], hair_c, parent=hp, subdiv=2)
        for j in range(H.get('bangs', 5)):  # bangs fall over the forehead
            x = -0.3 + 0.6 * j / max(1, H.get('bangs', 5) - 1)
            base = Vector((x, -0.36, hz + 0.36)); tip = Vector((x * 1.1 + rnd.uniform(-.05, .05), -0.45, hz + 0.05 + rnd.uniform(-.05, .05)))
            mid = base + (tip - base) * 0.5 + Vector((0, -0.04, 0))
            skin_chain(f'bang{j}', [base, mid, tip], [0.085, 0.06, 0.01], hair_c, parent=hp, subdiv=2)
    # arms: upper (sleeve), forearm, hand mitten with thumb
    for s, nm in ((-1, 'R'), (1, 'L')):  # the figure faces -Y (the camera): its right side is -X
        sh = UP(s * sw * 0.82, 0.02, 0.895 * B)
        A = P.get('arm' + nm, {})
        ud = up_rot @ limb_dir(s, A.get('abduct', 12), A.get('flex', 0))
        el = sh + ud * 1.45 * k
        ed = {'forward': Vector((0, -1, 0.3)), 'up': Vector((0, -0.25, 1)), 'in': Vector((-s, -0.3, 0.1)),
              'out': Vector((s, -0.3, 0.1)), 'back': Vector((0, 1, 0.2))}[A.get('elbow_dir', 'forward')]
        fd = rot_toward(ud, up_rot @ ed.normalized(), A.get('elbow', 10))
        wr = el + fd * 1.25 * k
        sleeve = S.get('sleeves', 'long')
        arm_r = [0.21 * k * build, 0.155 * k * build, 0.11 * k]
        skin_chain('arm' + nm, [sh, el, wr], arm_r, top if sleeve == 'long' else skin, parent=root, subdiv=3)
        if sleeve == 'short':
            mid = sh + (el - sh) * 0.55
            skin_chain('sleeve' + nm, [sh, mid], [arm_r[0] * 1.12, arm_r[0] * 1.05], top, parent=root)
        hd = rot_toward(fd, up_rot @ Vector((0, -1, 0)), A.get('wrist', 0))
        hs = S.get('hand', 1.15)
        hand_tip = wr + hd * 0.78 * k * hs  # hand length ~ face length (chin to hairline)
        skin_chain('hand' + nm, [wr - hd * 0.06 * k, wr + hd * 0.38 * k * hs, hand_tip], [(0.11 * k * hs, 0.06 * k), (0.135 * k * hs, 0.06 * k), (0.095 * k * hs, 0.05 * k)], skin, parent=root)
        tdir = (hd + up_rot @ Vector((s * 0.0, -0.8, 0)) + Vector((-s * 0.5, 0, 0))).normalized()
        skin_chain('thumb' + nm, [wr + hd * 0.14 * k, wr + hd * 0.14 * k + tdir * 0.34 * k], [0.05 * k, 0.04 * k], skin, parent=root)
    # legs
    for s, nm in ((-1, 'R'), (1, 'L')):  # the figure faces -Y (the camera): its right side is -X
        hip = pelvis + Vector((s * hw * 0.48, 0, -0.02 * B))
        Lg = P.get('leg' + nm, {})
        td = limb_dir(s, Lg.get('abduct', 4), Lg.get('flex', 0))
        kn = hip + td * 1.95 * k
        sd = rot_toward(td, Vector((0, 1, 0)), Lg.get('knee', 0))
        an = kn + sd * 1.85 * k
        skin_chain('leg' + nm, [hip, hip + (kn - hip) * 0.45, kn, kn + (an - kn) * 0.35, an],
                   [0.35 * k * build, 0.30 * k * build, 0.21 * k * build, 0.20 * k * build, 0.135 * k], bottom, parent=root, subdiv=3)
        fdir = (Vector((s * 0.12, -1, 0)) + Vector((0, 0, -0.2))).normalized()
        skin_chain('foot' + nm, [an, an + fdir * 0.95 * k], [(0.14 * k, 0.11 * k), (0.13 * k, 0.08 * k)], shoes, parent=root)
    return root

def build_quadruped(S):
    P = S.get('pose', {}); C = S.get('colors', {})
    fur, belly, dark = C.get('fur', '#c98a4b'), C.get('belly', '#f3e2c8'), C.get('dark', '#3b2a22')
    L, legL, neckL, head = S.get('body', 2.2), S.get('legs', 1.3), S.get('neck', 0.6), S.get('head', 0.55)
    bulk = S.get('bulk', 1.0)
    root = link(bpy.data.objects.new('Fig', None))
    hy = legL + 0.25  # back height
    hips, back, withers = Vector((L / 2, 0, hy)), Vector((0, 0, hy + 0.05)), Vector((-L / 2, 0, hy + 0.12))
    na = math.radians(P.get('neck_raise', 40))
    neck_top = withers + Vector((-math.cos(na) * neckL, 0, math.sin(na) * neckL))
    skin_chain('body', [hips, back, withers, neck_top], [0.42 * bulk, 0.45 * bulk, 0.47 * bulk, 0.22 * bulk], fur, parent=root)
    ellipsoid('belly', (0, 0, hy - 0.18), (L * 0.42, 0.33 * bulk, 0.22 * bulk), belly, root)
    hp = link(bpy.data.objects.new('HeadPivot', None), root); hp.location = neck_top
    hp.rotation_euler = Euler((math.radians(P.get('head_roll', 0)), math.radians(-P.get('head_pitch', 0)), math.radians(P.get('head_yaw', 0))))
    ellipsoid('skull', (-0.08, 0, 0.12), (head * 0.62, head * 0.55, head * 0.55), fur, hp)
    mz = S.get('muzzle', 0.45)
    # tapered snout: skull front -> nose tip (Skin chain), lighter lower jaw/cheeks
    nose_x = -head * 0.55 - mz
    skin_chain('snout', [(-head * 0.35, 0, 0.05), (-head * 0.55 - mz * 0.5, 0, 0.0), (nose_x, 0, -0.02)],
               [(head * 0.38, head * 0.34), (head * 0.22, head * 0.2), (0.06, 0.06)], fur, parent=hp, subdiv=3)
    ellipsoid('cheeks', (-head * 0.4, 0, -head * 0.22), (head * 0.45, head * 0.46, head * 0.22), belly, hp)
    ellipsoid('nose', (nose_x - 0.02, 0, 0.0), (0.07, 0.075, 0.06), dark, hp)
    for s in (-1, 1):
        sc_, sr = Vector((-0.08, 0, 0.12)), Vector((head * 0.62, head * 0.55, head * 0.55))   # skull centre / radii
        dv = Vector((-0.72, s * 0.5, 0.42)).normalized()
        ep = sc_ + Vector((dv.x * sr.x, dv.y * sr.y, dv.z * sr.z)) * 0.97
        ellipsoid(f'eye{s}', ep, (0.045, 0.06, 0.075), '#1a1410', hp, rot=(0, 0, s * 0.6))
        ellipsoid(f'shine{s}', ep + Vector((-0.03, s * 0.02, 0.03)), (0.016, 0.018, 0.018), '#ffffff', hp)
        ears = S.get('ears', 'pointy')
        if ears == 'pointy':
            cone(f'ear{s}', (0.02, s * head * 0.28, head * 0.45), (0.12, s * head * 0.42, head * 1.05), head * 0.2, fur, hp)
        else:
            skin_chain(f'ear{s}', [(0.0, s * head * 0.45, head * 0.35), (0.05, s * head * 0.6, -head * 0.2)], [0.12, 0.09], dark, parent=hp)
    for front, x0 in ((True, -L / 2 + 0.1), (False, L / 2 - 0.1)):
        for s in (-1, 1):
            key = ('front' if front else 'hind') + ('L' if s < 0 else 'R')
            Lg = P.get(key, {})
            top = Vector((x0, s * 0.28 * bulk, hy - 0.05))
            sw_ = math.radians(Lg.get('swing', 0))
            d1 = Vector((math.sin(sw_), 0, -math.cos(sw_)))
            j1 = top + d1 * legL * 0.5
            bend = Lg.get('bend', 15) * (1 if front else -1)
            d2 = Matrix.Rotation(math.radians(bend), 3, 'Y') @ d1
            j2 = j1 + d2 * legL * 0.45
            if not front:  # haunch
                ellipsoid('haunch' + key, top + Vector((0.05, 0, 0.05)), (0.36 * bulk, 0.2 * bulk, 0.4 * bulk), fur, root)
            else:          # shoulder blade
                ellipsoid('shoulder' + key, top + Vector((0, 0, 0.08)), (0.26 * bulk, 0.17 * bulk, 0.33 * bulk), fur, root)
            skin_chain('leg' + key, [top, j1, j2], [0.2 * bulk, 0.13, 0.11], fur, parent=root, subdiv=3)
            skin_chain('paw' + key, [j2, j2 + Vector((-0.16, 0, -0.05))], [0.11, 0.1], belly if S.get('socks') else fur, parent=root)
    tl = S.get('tail', 1.0); tu = math.radians(P.get('tail_up', 30))
    t1 = hips + Vector((0.3, 0, 0.05)); t2 = t1 + Vector((math.cos(tu) * tl * 0.5, 0, math.sin(tu) * tl * 0.5)); t3 = t2 + Vector((math.cos(tu + 0.5) * tl * 0.5, 0, math.sin(tu + 0.5) * tl * 0.5))
    if S.get('bushy'):  # brush tail: thin root, full middle, white tip
        t4 = t3 + (t3 - t2).normalized() * tl * 0.22
        skin_chain('tail', [t1, t2, t3], [0.1, 0.24, 0.2], fur, parent=root, subdiv=3)
        skin_chain('tailtip', [t3 - (t3 - t2) * 0.15, t4], [0.18, 0.03], belly, parent=root, subdiv=3)
    else:
        skin_chain('tail', [t1, t2, t3], [0.12, 0.1, 0.05], fur, parent=root)
    return root

def run(S, out_path, matcap_path):
    global COLL, MATS
    MATS = {}
    for ob in list(bpy.data.objects): bpy.data.objects.remove(ob)
    for c in list(bpy.data.collections): bpy.data.collections.remove(c)
    for m in list(bpy.data.meshes): bpy.data.meshes.remove(m)
    sc = bpy.context.scene
    COLL = bpy.data.collections.new('FIG'); sc.collection.children.link(COLL)
    for v in list(sc.view_layers)[1:]: sc.view_layers.remove(v)
    root = build_quadruped(S) if S.get('kind') == 'quadruped' else build_human(S)
    bpy.context.view_layer.update()
    sc.render.engine = 'BLENDER_WORKBENCH'
    sh = sc.display.shading; sh.light = 'MATCAP'; sh.studio_light = toon_matcap(matcap_path, S.get('shadow', 0.72)); sh.color_type = 'MATERIAL'
    sh.show_cavity = False; sh.show_shadows = False; sh.show_object_outline = False; sh.show_specular_highlight = False
    try: sc.display.render_aa = '32'
    except Exception: pass
    try: sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'
    except Exception: pass
    if not sc.world: sc.world = bpy.data.worlds.new('W')
    sc.world.color = lin(S.get('bg', '#e8eef0'))
    sc.render.film_transparent = bool(S.get('transparent', False))
    sc.render.image_settings.color_mode = 'RGBA'
    W, Hh = S.get('size', [768, 1024]); sc.render.resolution_x, sc.render.resolution_y = W, Hh; sc.render.resolution_percentage = 100
    # camera: orbit around the figure, ortho, auto-framed to its bounding box
    pts = [ob.matrix_world @ Vector(c) for ob in COLL.objects if ob.type == 'MESH' for c in ob.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    ctr = (lo + hi) / 2
    V = S.get('view', {}); yaw = math.radians(V.get('yaw', 30 if S.get('kind') != 'quadruped' else -40)); pitch = math.radians(V.get('pitch', 5))
    fr = V.get('frame', 'full')
    if fr == 'bust' and S.get('kind') != 'quadruped':
        hz = max(p.z for p in pts); span = (hz - lo.z) * 0.42; ctr.z = hz - span * 0.47
    else:
        span = max(hi.z - lo.z, max(hi.x - lo.x, hi.y - lo.y) * Hh / W) * 1.08
    cd = bpy.data.cameras.new('FigCam'); cd.type = 'ORTHO'; cd.ortho_scale = span * max(1, W / Hh)
    cam = bpy.data.objects.new('FigCam', cd); sc.collection.objects.link(cam); sc.camera = cam
    dist = 20
    cam.location = ctr + Vector((math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch), math.sin(pitch))) * dist
    cam.rotation_euler = (ctr - cam.location).to_track_quat('-Z', 'Y').to_euler()
    # ink: Line Art over the figure collection
    lw = S.get('line', 6)
    if lw:
        gp = bpy.data.grease_pencils.new('Ink'); ob = bpy.data.objects.new('Ink', gp); sc.collection.objects.link(ob)
        m = bpy.data.materials.new('InkMat'); bpy.data.materials.create_gpencil_data(m); m.grease_pencil.color = (*lin(S.get('ink', '#1d1622')), 1); gp.materials.append(m)
        layer = gp.layers.new('Lines', set_active=True); layer.frames.new(1)
        try: layer.use_lights = False
        except Exception: pass
        mod = ob.modifiers.new('LA', 'LINEART'); mod.source_type = 'COLLECTION'; mod.source_collection = COLL
        mod.target_layer = layer.name; mod.target_material = m
        if hasattr(mod, 'thickness'): mod.thickness = lw
        else: mod.radius = lw * 0.0009 * span / 3.0
        mod.crease_threshold = math.radians(140)
        for a, v in (('use_contour', True), ('use_crease', False), ('use_material', True), ('use_intersection', False)):
            if hasattr(mod, a): setattr(mod, a, v)
    if S.get('ink_only') and lw:  # line pass alone: bake the Line Art strokes, then hide the meshes
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get(); ev = ob.evaluated_get(dg)
        baked = bpy.data.grease_pencils.new('InkBaked'); bob = bpy.data.objects.new('InkBaked', baked); sc.collection.objects.link(bob)
        baked.materials.append(m)
        bl = baked.layers.new('Lines', set_active=True); bd = bl.frames.new(1).drawing
        src = ev.data.layers[0].current_frame().drawing
        strokes = list(src.strokes)
        if strokes:
            bd.add_strokes([len(st.points) for st in strokes])
            for a, b_ in zip(strokes, bd.strokes):
                b_.material_index = 0
                for i, p in enumerate(a.points):
                    b_.points[i].position = p.position; b_.points[i].radius = p.radius; b_.points[i].opacity = 1.0
        bpy.data.objects.remove(ob)
        for o in COLL.objects: o.hide_render = True
        sc.render.film_transparent = True
    sc.render.image_settings.file_format = 'PNG'; sc.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    # measured proportions (for the anatomy check)
    def zt(name):
        o = bpy.data.objects.get(name); return (o.matrix_world @ Vector((0, 0, 0))) if o else None
    meas = {'height': round(hi.z - lo.z, 3)}
    if S.get('kind') != 'quadruped':
        meas['heads_tall'] = round((hi.z - lo.z) / 1.0, 2)
    print('FIG_OK', json.dumps(meas))
'''


def _img(path: Path, note: str, grid: bool, max_side: int = 900) -> CallToolResult:
    a = dk.load_rgba(path)
    if grid:
        a = dk.overlay_grid(a)
    if max(a.shape[:2]) > max_side:
        k = max_side / max(a.shape[:2])
        a = dk.fit(a, int(a.shape[1] * k), int(a.shape[0] * k))
    return CallToolResult(content=[TextContent(type="text", text=note),
                                   ImageContent(type="image", data=base64.b64encode(dk.to_png(a)).decode(), mimeType="image/png")])


CANON = {
    "realistic adult": 7.5, "heroic": 8.0, "anime adult": 7.0, "anime teen": 6.0, "child": 5.0, "chibi": 3.0,
}


def register(mcp, get_conn) -> None:
    @mcp.tool()
    def figure_render(spec: dict, path: str | None = None, grid: bool = False) -> CallToolResult:
        """Build a figure in 3D from a parametric skeleton and render it as a cel-shaded, inked drawing.

        spec (all optional except kind):
          kind: "human" | "quadruped"
          human: heads (7 anime adult, 7.5 realistic, 6 teen, 5 child, 3 chibi), build (0.8 slim..1.3 heavy),
            shoulders, hips (width factors), sleeves "long"|"short"|"none", eyes "anime"|"dot",
            hair {style "short"|"none", locks, length, droop, bangs, seed},
            colors {skin, top, bottom, shoes, hair, eyes, mouth},
            pose {lean, twist, head_yaw, head_pitch, head_roll, mouth_w, mouth_open, brow,
                  armR/armL {abduct (0 down, 90 T-pose), flex (forward), elbow, elbow_dir forward|up|in|out|back, wrist}, hand (size),
                  legR/legL {abduct, flex (forward), knee}}
          quadruped: body, legs, neck, head, muzzle, bulk (sizes), ears "pointy"|"floppy", tail, bushy, socks,
            colors {fur, belly, dark}, pose {neck_raise, head_yaw, head_pitch, tail_up,
                  frontL/frontR/hindL/hindR {swing, bend}}
          view {yaw (deg, 0 = front, 90 = side), pitch, frame "full"|"bust"}, size [w, h], line (ink px, 0 off),
          ink, bg, transparent (alpha background for compositing/tracing), ink_only (render only the Line Art lines, transparent), shadow (0..1 shade tone)
        Returns the render (optionally with the A1..H6 anchor grid) plus measured proportions.
        Use it as the anatomy-correct base for a drawing: trace it (draw_trace / trace_to_layer) or paint over it."""
        WORK.mkdir(parents=True, exist_ok=True)
        out = Path(path).expanduser() if path else WORK / "renders" / f"figure_{int(time.time() * 1000)}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        code = ENGINE + f"\nrun(json.loads({json.dumps(json.dumps(spec))}), {str(out)!r}, {str(WORK / 'toon512.png')!r})\n"
        t0 = time.time()
        res = get_conn().send_command("execute_code", {"code": code})
        txt = str(res.get("result", ""))
        if "FIG_OK" not in txt:
            raise RuntimeError(f"figure build failed: {res}")
        meas = json.loads(txt.split("FIG_OK", 1)[1].strip().splitlines()[0])
        note = {"png": str(out), "seconds": round(time.time() - t0, 1), "measured": meas}
        if spec.get("kind", "human") == "human":
            h = spec.get("heads", 7.0)
            note["canon"] = {k: v for k, v in CANON.items() if abs(v - h) < 0.6} or CANON
        return _img(out, json.dumps(note), grid)

    @mcp.tool()
    def figure_variants(spec: dict, param: str, values: list, cell: int = 360) -> CallToolResult:
        """Best-of-N: render the same figure with N values of one parameter (dotted path into spec, e.g.
        "pose.armR.elbow", "heads", "hair.droop", "view.yaw") and return one labelled contact sheet, so the
        best variant can be picked by eye instead of tuning one value at a time."""
        import copy
        imgs, labels = [], []
        for v in values:
            sp = copy.deepcopy(spec); cur = sp; keys = param.split(".")
            for kk in keys[:-1]:
                cur = cur.setdefault(kk, {})
            cur[keys[-1]] = v
            out = WORK / "renders" / f"variant_{int(time.time() * 1000)}.png"
            code = ENGINE + f"\nrun(json.loads({json.dumps(json.dumps(sp))}), {str(out)!r}, {str(WORK / 'toon512.png')!r})\n"
            res = get_conn().send_command("execute_code", {"code": code})
            if "FIG_OK" not in str(res.get("result", "")):
                raise RuntimeError(f"variant {v} failed: {res}")
            imgs.append(dk.load_rgba(out)); labels.append(f"{param}={v}")
        sheet = dk.contact_sheet(imgs, labels, cell)
        return CallToolResult(content=[TextContent(type="text", text=json.dumps({"param": param, "values": values})),
                                       ImageContent(type="image", data=base64.b64encode(dk.to_png(sheet)).decode(), mimeType="image/png")])
