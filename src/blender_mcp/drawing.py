"""2D drawing tools for the live Blender: named vector shapes on composite layers, with eyes.

Why: driving Blender with raw `execute_blender_code` means re-sending a whole drawing in absolute coordinates
and rendering it blind. These tools keep a drawing document server-side and give every call a picture back:

  draw_new / draw_reference      canvas + a tracing reference that is shown in views but never rendered
  draw_layer                     composite layer: blend normal|multiply|add|screen|overlay, opacity, clip_to
  draw_shapes                    add named shapes to a layer -> returns the render zoomed on what changed
  draw_edit / draw_delete        relative edits by id (move, scale, rotate, bend a region, recolour)
  draw_view                      full | onion (reference over) | split | diff (heat-map + worst cells) | zoom
  draw_trace                     sketch / reference image -> editable fill shapes + ink strokes (OpenCV)
  draw_list / draw_export        what is on the canvas / final PNG + .blend

Rendering: each layer is its own view layer (fills = flat emission meshes, ink = Grease Pencil v3 strokes with
pen-lift taper; GPv3 fills are not used because they do not render when built from Python), stacked in the
compositor with Mix nodes (factor = layer alpha x opacity x clip-layer alpha), Standard view transform so flat
cel colours stay exact (AgX greys whites).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from pathlib import Path

from mcp.types import CallToolResult, ImageContent, TextContent

from . import drawkit as dk

WORK = Path(os.environ.get("BLENDER_MCP_DRAW_DIR", Path.home() / ".local/share/blender-mcp-draw"))

ENGINE = r'''
import bpy, bmesh, math, re, json
S = 0.01
def lin(h):
    h = h.lstrip('#'); c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)
def sample_path(d, steps=14):
    toks = re.findall(r'[MLCQZ]|-?\d+(?:\.\d+)?', d); out, cur, i, pos, start = [], [], 0, (0, 0), (0, 0); cmd = None
    def num():
        nonlocal i; v = float(toks[i]); i += 1; return v
    while i < len(toks):
        if toks[i] in 'MLCQZ': cmd = toks[i]; i += 1
        if cmd == 'M':
            if cur: out.append((cur, False))
            pos = (num(), num()); start = pos; cur = [pos]; cmd = 'L'
        elif cmd == 'L': pos = (num(), num()); cur.append(pos)
        elif cmd == 'Q':
            c, p = (num(), num()), (num(), num())
            for k in range(1, steps + 1):
                t = k / steps; cur.append(((1-t)**2*pos[0]+2*(1-t)*t*c[0]+t*t*p[0], (1-t)**2*pos[1]+2*(1-t)*t*c[1]+t*t*p[1]))
            pos = p
        elif cmd == 'C':
            c1, c2, p = (num(), num()), (num(), num()), (num(), num())
            for k in range(1, steps + 1):
                t = k / steps; a, b, c, e = (1-t)**3, 3*(1-t)**2*t, 3*(1-t)*t*t, t**3
                cur.append((a*pos[0]+b*c1[0]+c*c2[0]+e*p[0], a*pos[1]+b*c1[1]+c*c2[1]+e*p[1]))
            pos = p
        elif cmd == 'Z':
            if cur: out.append((cur, True))
            cur = []; pos = start; cmd = None
        else: i += 1
    if cur: out.append((cur, False))
    return out
def geo(s):
    if s.get('type') == 'ellipse':
        r = math.radians(s.get('rotation', 0)); n = 56
        return [([(s['x'] + math.cos(t)*s['rx']*math.cos(r) - math.sin(t)*s['ry']*math.sin(r),
                   s['y'] + math.cos(t)*s['rx']*math.sin(r) + math.sin(t)*s['ry']*math.cos(r))
                  for t in [2*math.pi*k/n for k in range(n)]], True)]
    return sample_path(s['d'])
def run(doc, out_path):
    W, H = doc['width'], doc['height']
    for ob in list(bpy.data.objects): bpy.data.objects.remove(ob)
    for c in list(bpy.data.collections): bpy.data.collections.remove(c)
    for m in list(bpy.data.materials):
        if m.users == 0: bpy.data.materials.remove(m)
    sc = bpy.context.scene
    # Workbench + flat lighting + material colour: exact flat fills, no shader compilation (fast even on
    # software GL under Xvfb, where EEVEE takes minutes per frame).
    sc.render.engine = 'BLENDER_WORKBENCH'; sc.render.resolution_x, sc.render.resolution_y = W, H
    sh = sc.display.shading; sh.light = 'FLAT'; sh.color_type = 'MATERIAL'
    sh.show_shadows = False; sh.show_cavity = False; sh.show_object_outline = False; sh.show_specular_highlight = False
    try: sc.display.render_aa = '16'
    except Exception: pass
    sc.render.resolution_percentage = 100; sc.render.film_transparent = True
    try: sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'
    except Exception: pass
    for v in list(sc.view_layers)[1:]: sc.view_layers.remove(v)
    cd = bpy.data.cameras.new('DrawCam'); cd.type = 'ORTHO'; cd.ortho_scale = max(W, H) * S
    cam = bpy.data.objects.new('DrawCam', cd); sc.collection.objects.link(cam); sc.camera = cam
    cam.location = (W*S/2, -10, -H*S/2); cam.rotation_euler = (math.radians(90), 0, 0)
    mats = {}
    def emission(col):
        if col in mats: return mats[col]
        m = bpy.data.materials.get('fill' + col) or bpy.data.materials.new('fill' + col)
        m.diffuse_color = (*lin(col), 1); mats[col] = m
        return m
    layers = [L for L in doc['layers'] if L.get('visible', True)]
    bgL = {'name': '__bg', 'blend': 'normal', 'opacity': 1, 'clip': None,
           'shapes': [{'id': '__bg', 'type': 'svgpath', 'd': f'M 0 0 L {W} 0 L {W} {H} L 0 {H} Z', 'fill': doc.get('background', '#ffffff')}]}
    layers = [bgL] + layers
    for L in layers:
        coll = bpy.data.collections.new('L_' + L['name']); sc.collection.children.link(coll)
        for si, s in enumerate(L['shapes']):
            depth = -si * 0.002; g = [p for p in geo(s) if len(p[0]) >= 2]
            if s.get('fill'):
                for k, (pts, closed) in enumerate(g):
                    if len(pts) < 3: continue
                    me = bpy.data.meshes.new(f"{s['id']}_{k}"); bm = bmesh.new()
                    vs = [bm.verts.new((x*S, depth, -y*S)) for x, y in pts]
                    try:
                        f = bm.faces.new(vs); bmesh.ops.triangulate(bm, faces=[f], quad_method='BEAUTY', ngon_method='EAR_CLIP')
                    except ValueError:
                        bm.free(); continue
                    bm.to_mesh(me); bm.free(); ob = bpy.data.objects.new(me.name, me); coll.objects.link(ob)
                    me.materials.append(emission(s['fill']))
            if s.get('stroke') and s.get('stroke_width', 0) > 0 and g:
                # ink = tapered ribbon mesh just in front of its own fill (depth-tested like the fills, so later
                # shapes hide earlier lines; Grease Pencil ignores mesh depth in Workbench)
                taper = s.get('taper', 0.6); verts = []; faces = []
                for pts, closed in g:
                    closed = closed or bool(s.get('fill'))
                    if closed and pts[0] != pts[-1]: pts = pts + [pts[0]]
                    n = len(pts)
                    if n < 2: continue
                    base = len(verts)
                    for k, (x, y) in enumerate(pts):
                        px, py = pts[max(k - 1, 0)]; nx_, ny_ = pts[min(k + 1, n - 1)]
                        tx, ty = nx_ - px, ny_ - py; L = math.hypot(tx, ty) or 1.0
                        t = 1.0 if (closed or not taper) else max(0.15, math.sin(math.pi * (k + 0.5) / n) ** taper)
                        r = s['stroke_width'] / 2 * t; ox, oy = -ty / L * r, tx / L * r
                        yd = depth - 0.0004
                        verts += [((x + ox) * S, yd, -(y + oy) * S), ((x - ox) * S, yd, -(y - oy) * S)]
                    for k in range(n - 1):
                        i0 = base + 2 * k; faces.append((i0, i0 + 1, i0 + 3, i0 + 2))
                    # round caps / joints: small discs at the ends of open lines
                    if not closed:
                        for (x, y), kk in ((pts[0], 0), (pts[-1], n - 1)):
                            r = s['stroke_width'] / 2 * (1.0 if not taper else 0.15); c0 = len(verts)
                            verts.append((x * S, depth - 0.0004, -y * S))
                            for j in range(8):
                                a_ = 2 * math.pi * j / 8; verts.append(((x + math.cos(a_) * r) * S, depth - 0.0004, -(y + math.sin(a_) * r) * S))
                            for j in range(8): faces.append((c0, c0 + 1 + j, c0 + 1 + (j + 1) % 8))
                if faces:
                    me = bpy.data.meshes.new(s['id'] + '_ink'); me.from_pydata(verts, [], faces)
                    ob = bpy.data.objects.new(me.name, me); coll.objects.link(ob); me.materials.append(emission(s['stroke']))
    vls = []
    for i, L in enumerate(layers):
        vl = sc.view_layers[0] if i == 0 else sc.view_layers.new('L_' + L['name'])
        vl.name = 'L_' + L['name']
        for lc in vl.layer_collection.children: lc.exclude = (lc.name != vl.name)
        vls.append(vl)
    tree = bpy.data.node_groups.new('DrawComposite', 'CompositorNodeTree'); sc.compositing_node_group = tree
    tree.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    out = tree.nodes.new('NodeGroupOutput'); acc = None; alpha_of = {}
    BM = {'normal': 'MIX', 'multiply': 'MULTIPLY', 'add': 'ADD', 'screen': 'SCREEN', 'overlay': 'OVERLAY'}
    for L, vl in zip(layers, vls):
        rl = tree.nodes.new('CompositorNodeRLayers'); rl.layer = vl.name; alpha_of[L['name']] = rl.outputs['Alpha']
        if acc is None: acc = rl.outputs['Image']; continue
        col = rl.outputs['Image']
        try:
            un = tree.nodes.new('CompositorNodePremulKey'); un.mapping = 'PREMUL_TO_STRAIGHT'
            tree.links.new(col, un.inputs[0]); col = un.outputs[0]
        except Exception:
            pass
        fac = tree.nodes.new('ShaderNodeMath'); fac.operation = 'MULTIPLY'
        tree.links.new(rl.outputs['Alpha'], fac.inputs[0]); fac.inputs[1].default_value = L.get('opacity', 1.0)
        f = fac.outputs[0]
        if L.get('clip') and L['clip'] in alpha_of:
            cm = tree.nodes.new('ShaderNodeMath'); cm.operation = 'MULTIPLY'
            tree.links.new(f, cm.inputs[0]); tree.links.new(alpha_of[L['clip']], cm.inputs[1]); f = cm.outputs[0]
        mix = tree.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.blend_type = BM.get(L.get('blend', 'normal'), 'MIX')
        mix.clamp_result = True
        tree.links.new(f, mix.inputs[0]); tree.links.new(acc, mix.inputs[6]); tree.links.new(col, mix.inputs[7])
        acc = mix.outputs[2]
    tree.links.new(acc, out.inputs[0])
    sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'
    sc.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print('DRAW_OK', out_path)
'''


def _doc_path(doc: str) -> Path:
    return WORK / f"{''.join(c for c in doc if c.isalnum() or c in '-_')}.json"


def _load(doc: str) -> dict:
    global _CANVAS
    p = _doc_path(doc)
    if not p.exists():
        raise ValueError(f"no drawing '{doc}': call draw_new first")
    d = json.loads(p.read_text())
    _CANVAS = (d["width"], d["height"])
    return d


def _save(d: dict) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    d["version"] = d.get("version", 0) + 1
    _doc_path(d["name"]).write_text(json.dumps(d, indent=1))


def _layer(d: dict, name: str) -> dict:
    for L in d["layers"]:
        if L["name"] == name:
            return L
    raise ValueError(f"no layer '{name}' (layers: {[L['name'] for L in d['layers']]})")


def _find(d: dict, sid: str) -> tuple[dict, int]:
    for L in d["layers"]:
        for i, s in enumerate(L["shapes"]):
            if s["id"] == sid:
                return L, i
    raise ValueError(f"no shape '{sid}'")


_CANVAS = (960, 1280)


def _norm_shape(s: dict, L: dict) -> dict:
    s = dict(s)
    if "kind" in s and "type" not in s:
        s["type"] = "ellipse" if s.pop("kind") == "ellipse" else "svgpath"
    s.setdefault("type", "svgpath")
    if s["type"] == "path":
        s["type"] = "svgpath"
    if s.get("fill") in ("none", ""):
        s["fill"] = None
    if s.get("anchor"):  # shape authored in unit space (0..1) inside a grid cell / cell range
        x0, y0, x1, y1 = dk.anchor_cell(s.pop("anchor"), *_CANVAS)
        f = lambda x, y: (x0 + x * (x1 - x0), y0 + y * (y1 - y0))
        if s["type"] == "ellipse":
            s["x"], s["y"] = f(s["x"], s["y"]); s["rx"] *= (x1 - x0); s["ry"] *= (y1 - y0)
        else:
            s["d"] = dk.map_path(s["d"], f)
    if not s.get("id"):
        L["seq"] = L.get("seq", 0) + 1
        s["id"] = f"{L['name']}.{L['seq']}"
    return s


def _render(d: dict, get_conn) -> Path:
    """Render the document in Blender unless the cached render is current."""
    out = WORK / "renders" / f"{d['name']}.png"
    key = hashlib.sha1(json.dumps({k: d[k] for k in ("width", "height", "background", "layers")},
                                  sort_keys=True).encode() + ENGINE.encode()).hexdigest()
    stamp = out.with_suffix(".key")
    if out.exists() and stamp.exists() and stamp.read_text() == key:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    code = ENGINE + f"\nrun(json.loads({json.dumps(json.dumps(d))}), {str(out)!r})\n"
    res = get_conn().send_command("execute_code", {"code": code})
    if "DRAW_OK" not in str(res.get("result", "")):
        raise RuntimeError(f"Blender render failed: {res}")
    stamp.write_text(key)
    return out


def _img(a, note: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=note),
                                   ImageContent(type="image", data=base64.b64encode(dk.to_png(a)).decode(),
                                                mimeType="image/png")])


def _view(d: dict, get_conn, mode: str, box=None, note: str = "", max_side: int = 900, grid: bool = False,
          ids: bool = False) -> CallToolResult:
    t0 = time.time()
    img = dk.load_rgba(_render(d, get_conn))
    ref = d.get("reference")
    info = {"render_s": round(time.time() - t0, 1)}
    if mode == "diff":
        if not ref:
            raise ValueError("diff needs a reference: call draw_reference")
        img, rep = dk.diff_report(img, ref["path"])
        info.update(rep)
    elif mode == "onion" and ref:
        img = dk.overlay_reference(img, ref["path"], ref.get("opacity", 0.4))
    elif mode == "split" and ref:
        img = dk.overlay_reference(img, ref["path"], mode="split")
    if ids:
        img = dk.overlay_ids(img, [(sh["id"], dk.shape_bbox(sh)) for L in d["layers"] if L.get("visible", True)
                                   for sh in L["shapes"]])
    if grid:
        img = dk.overlay_grid(img)
    if box:
        if isinstance(box, str):
            box = dk.anchor_cell(box, d["width"], d["height"])
        img, used = dk.crop_zoom(img, box, max_side=max_side)
        info["crop"] = used
    elif max(img.shape[:2]) > max_side:
        k = max_side / max(img.shape[:2])
        img = dk.fit(img, int(img.shape[1] * k), int(img.shape[0] * k))
    return _img(img, (note + "\n" if note else "") + json.dumps(info))


def register(mcp, get_conn) -> None:
    @mcp.tool()
    def draw_new(doc: str, width: int = 960, height: int = 1280, background: str = "#ffffff") -> str:
        """Start a 2D drawing document (pixels, +y down) rendered by the live Blender. Then add layers
        bottom→top with draw_layer and shapes with draw_shapes; every edit returns a picture."""
        _save({"name": doc, "width": width, "height": height, "background": background, "layers": []})
        return json.dumps({"doc": doc, "next": "draw_reference (optional) → draw_layer → draw_shapes"})

    @mcp.tool()
    def draw_reference(doc: str, path: str, opacity: float = 0.4) -> CallToolResult:
        """Set a tracing reference / sketch for the canvas. It is never rendered: it only shows in
        draw_view onion/split and drives the diff. Returns the reference fitted to the canvas."""
        d = _load(doc)
        d["reference"] = {"path": str(Path(path).expanduser()), "opacity": opacity}
        _save(d)
        a = dk.fit(dk.load_rgba(d["reference"]["path"]), d["width"], d["height"])
        return _img(dk.fit(a, d["width"] * 600 // d["height"], 600), "reference set")

    @mcp.tool()
    def draw_layer(doc: str, layer: str, blend: str = "normal", opacity: float = 1.0, clip_to: str | None = None,
                   visible: bool = True, below: str | None = None) -> str:
        """Create or update a composite layer. blend: normal|multiply|add|screen|overlay. clip_to=<layer> makes
        a clipping mask (this layer only shows where that layer has paint): put cel shadows as multiply
        clipped to the base colour layer, lights as add/screen. below=<layer> inserts under that layer."""
        if blend not in dk.BLENDS:
            raise ValueError(f"blend must be one of {dk.BLENDS}")
        d = _load(doc)
        names = [L["name"] for L in d["layers"]]
        if clip_to and clip_to not in names:
            raise ValueError(f"clip_to '{clip_to}' must be an existing layer below")
        if layer in names:
            L = _layer(d, layer)
            L.update(blend=blend, opacity=opacity, clip=clip_to, visible=visible)
        else:
            L = {"name": layer, "blend": blend, "opacity": opacity, "clip": clip_to, "visible": visible, "shapes": []}
            if below and below in names:
                d["layers"].insert(names.index(below), L)
            else:
                d["layers"].append(L)
        _save(d)
        return json.dumps({"layers": [(L["name"], L["blend"], L.get("clip")) for L in d["layers"]]})

    @mcp.tool()
    def draw_shapes(doc: str, layer: str, shapes: list[dict], replace: bool = False, view: str = "zoom") -> CallToolResult:
        """Add shapes to a layer (painter's order inside the layer) and SEE the result.
        Shape: {"id"?, "type":"svgpath","d":"M x y L .. C .. Q .. Z", "fill"?, "stroke"?, "stroke_width"?, "taper"?,
        "anchor"?: "B3" | "B3:C4"} - with anchor, coordinates are 0..1 inside that grid cell/range.
        or {"type":"ellipse","x","y","rx","ry","rotation"?, ...}. Each shape's ink is drawn right after its own
        fill, so later shapes hide earlier lines. view: zoom (crop on the new shapes, reference onion if set) |
        full | onion | diff | none."""
        d = _load(doc)
        L = _layer(d, layer)
        if replace:
            L["shapes"] = []
        new = [_norm_shape(s, L) for s in shapes]
        L["shapes"].extend(new)
        _save(d)
        if view == "none":
            return CallToolResult(content=[TextContent(type="text", text=json.dumps([s["id"] for s in new]))])
        box = dk.union_bbox(dk.shape_bbox(s) for s in new) if view == "zoom" else None
        mode = "onion" if view == "zoom" and d.get("reference") else ("full" if view == "zoom" else view)
        return _view(d, get_conn, mode, box, note="ids: " + ", ".join(s["id"] for s in new))

    @mcp.tool()
    def draw_edit(doc: str, ids: list[str], move: list[float] | None = None, scale: float | list[float] = 1.0,
                  rotate: float = 0.0, pivot: list[float] | None = None, bend: dict | None = None,
                  set: dict | None = None, view: str = "zoom") -> CallToolResult:
        """Relative edit of existing shapes by id, without redrawing: move [dx,dy], scale k or [sx,sy], rotate
        degrees (around pivot or each shape's centre), bend {"at":[x,y],"by":[dx,dy],"radius":r} to pull part of
        an outline, set {"fill":..,"stroke":..,"stroke_width":..}. Returns a zoom on the edited area."""
        d = _load(doc)
        boxes = []
        for sid in ids:
            L, i = _find(d, sid)
            boxes.append(dk.shape_bbox(L["shapes"][i]))
            sxy = scale if isinstance(scale, list) else None
            L["shapes"][i] = dk.edit_shape(L["shapes"][i], move=move or (0, 0), scale=scale if not sxy else 1.0,
                                           scale_xy=sxy, rotate=rotate, pivot=pivot, bend=bend, set_props=set)
            boxes.append(dk.shape_bbox(L["shapes"][i]))
        _save(d)
        if view == "none":
            return CallToolResult(content=[TextContent(type="text", text="ok")])
        return _view(d, get_conn, "onion" if d.get("reference") else "full",
                     dk.union_bbox(boxes) if view == "zoom" else None, note=f"edited {ids}")

    @mcp.tool()
    def draw_delete(doc: str, ids: list[str]) -> str:
        """Remove shapes by id."""
        d = _load(doc)
        for sid in ids:
            L, i = _find(d, sid)
            L["shapes"].pop(i)
        _save(d)
        return "deleted " + ", ".join(ids)

    @mcp.tool()
    def draw_view(doc: str, mode: str = "full", box: list[float] | str | None = None, max_side: int = 900,
                  grid: bool = False, ids: bool = False) -> CallToolResult:
        """Look at the drawing. mode: full | onion (reference blended over) | split (left drawing, right
        reference) | diff (heat-map vs reference + similarity score + the 5 worst grid cells to fix next).
        box=[x0,y0,x1,y1] or an anchor cell/range like "B2:C4" crops and zooms. grid=true overlays the 6x8 anchor
        grid (A1..H6) so placement and critique can be said by cell; ids=true tags every shape with its id and box
        (review image and program together)."""
        return _view(_load(doc), get_conn, mode, box, max_side=max_side, grid=grid, ids=ids)

    @mcp.tool()
    def draw_list(doc: str) -> str:
        """Layers (blend, clip) and their shapes with ids, colours and bounding boxes."""
        d = _load(doc)
        return json.dumps({"size": [d["width"], d["height"]], "reference": d.get("reference"),
                           "layers": [{"name": L["name"], "blend": L["blend"], "opacity": L["opacity"],
                                       "clip": L.get("clip"), "visible": L.get("visible", True),
                                       "shapes": [{"id": s["id"], "fill": s.get("fill"), "stroke": s.get("stroke"),
                                                   "bbox": [round(v) for v in dk.shape_bbox(s)]} for s in L["shapes"]]}
                                      for L in d["layers"]]}, indent=1)

    @mcp.tool()
    def draw_trace(doc: str, layer: str, image: str, box: list[float] | None = None, colors: int = 8,
                   ink: bool = True, ink_layer: str | None = None, min_area: float = 60.0,
                   simplify: float = 1.5, ink_width: float = 3.0) -> CallToolResult:
        """Vectorise a sketch or reference image into editable shapes: k-means colour regions → filled
        polygons on `layer` (largest first), dark edges → ink strokes on `ink_layer` (default same layer).
        box=[x,y,w,h] places it (default whole canvas). Edit the result with draw_edit afterwards."""
        d = _load(doc)
        box = box or [0, 0, d["width"], d["height"]]
        t = dk.trace_image(str(Path(image).expanduser()), box, colors=colors, min_area=min_area,
                           simplify=simplify, ink=ink, ink_width=ink_width)
        L = _layer(d, layer)
        L["shapes"].extend(_norm_shape(s, L) for s in t["fills"])
        if t["ink"]:
            IL = _layer(d, ink_layer) if ink_layer else L
            IL["shapes"].extend(_norm_shape(s, IL) for s in t["ink"])
        _save(d)
        return _view(d, get_conn, "split" if d.get("reference") else "full",
                     note=f"{len(t['fills'])} fills, {len(t['ink'])} ink lines, palette {t['palette']}")

    @mcp.tool()
    def draw_export(doc: str, path: str, blend_file: str | None = None) -> str:
        """Write the final composite PNG (reference excluded) and optionally save the .blend."""
        d = _load(doc)
        src = _render(d, get_conn)
        Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        Path(path).expanduser().write_bytes(src.read_bytes())
        if blend_file:
            get_conn().send_command("execute_code", {"code": f"import bpy; bpy.ops.wm.save_as_mainfile(filepath={str(Path(blend_file).expanduser())!r})"})
        return json.dumps({"png": str(Path(path).expanduser()), "blend": blend_file})
